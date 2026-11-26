"""Dual-intent Draft Pick & Enhance runner (Strict Faithful Restore vs Creative Re-Imagine).

Supports:
- Both live DRAFT_BUNDLE input AND post-abort run_id_fallback manifest loading
  from temp/blindbox/<run_id>/manifest.json (Gate 1 B1 fix).
- Strict Faithful Restore (Turbo ~1.6s or Quality CFG 4.5 ~6.5s) keeping exact
  pose, face, hair, and layout.
- Creative Re-Imagine (higher denoise, 1..4 full-res variations, optional style
  LoRA swap and Hook-scheduled Character LoRA).
- Optional zero-hard-dep ComfyUI-Steppe latent upscale hook when user connects a
  STEPPE_UPSCALER node.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from ..blindbox_core.schema import DraftCardSpec, MountedLoRA

from .lora_runner import (
    GLOBAL_LORA_CACHE,
    WorkingSetLoRACache,
    _apply_single_lora,
    apply_auraflow_shift,
)
from .preview_stream import RunManifestStore

logger = logging.getLogger("comfyui_blindbox_draft.enhance_runner")


def parse_selected_indices(spec: str, *, max_count: int = 64) -> list[int]:
    """Parse 1-based user tile indices ('17', '4, 17, 29', '1-3') -> 0-based slot list."""
    text = (spec or "").strip()
    if not text:
        raise ValueError("selected_indices is empty; pick at least one 1-based tile number (e.g. '1' or '4,17').")

    out: list[int] = []
    seen: set[int] = set()
    for token in re.split(r"[\s,;]+", text):
        if not token:
            continue
        if "-" in token:
            parts = token.split("-", 1)
            lo = int(parts[0])
            hi = int(parts[1])
            if lo > hi:
                lo, hi = hi, lo
            nums = range(lo, hi + 1)
        else:
            nums = [int(token)]
        for n in nums:
            if n < 1 or n > max_count:
                raise ValueError(f"Tile number #{n} out of range (expected 1..{max_count}).")
            slot = n - 1
            if slot not in seen:
                seen.add(slot)
                out.append(slot)
    if not out:
        raise ValueError(f"Could not parse any valid tile numbers from {spec!r}.")
    return out


def _apply_character_lora_with_optional_hook(
    model: Any,
    positive: Any,
    negative: Any,
    lora_file: str,
    strength: float,
    end_percent: float,
    cache: WorkingSetLoRACache,
) -> tuple[Any, Any, Any, str]:
    """Mount Character LoRA either full-schedule or via ComfyUI 0.46 Hook keyframes."""
    sd = cache.get(lora_file)
    if end_percent >= 0.999:
        return _apply_single_lora(model, sd, strength, mode="patch"), positive, negative, "full"

    try:
        import comfy.hooks  # type: ignore
        import comfy.lora  # type: ignore

        hooks = comfy.hooks.create_hook_lora(lora=sd, strength_model=float(strength), strength_clip=0.0)
        kf_group = comfy.hooks.HookKeyframeGroup()
        kf_group.add(comfy.hooks.HookKeyframe(strength=1.0, start_percent=0.0))
        kf_group.add(comfy.hooks.HookKeyframe(strength=0.0, start_percent=float(end_percent)))
        hooks.set_keyframes_on_hooks(kf_group)

        pos_hooked = comfy.hooks.set_hooks_for_conditioning(positive, hooks, append_hooks=True)
        neg_hooked = comfy.hooks.set_hooks_for_conditioning(negative, hooks, append_hooks=True)
        return model, pos_hooked, neg_hooked, f"hook_0..{end_percent:.2f}"
    except Exception as exc:
        logger.warning(
            "ComfyUI Hook schedule unavailable for character LoRA (%s); falling back to full mount.",
            exc,
        )
        return _apply_single_lora(model, sd, strength, mode="patch"), positive, negative, "full_fallback"


def _resolve_card_source(
    *,
    bundle: dict[str, Any] | None,
    run_id_fallback: str,
    slot_idx: int,
    temp_root: Path | None = None,
) -> tuple[dict[str, Any], Any, Any, str]:
    """Load (card_dna_dict, PIL Image, latent tensor, wall_decoder_used) from bundle or manifest."""
    if isinstance(bundle, dict) and bundle.get("run_id"):
        run_dir = Path(bundle["run_dir"])
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        decoder_used = str((manifest.get("run_params") or {}).get("wall_decoder_used") or "full_vae_batch")
        card_dna, img, lat = RunManifestStore.load_slot_artifacts(run_dir, manifest, slot_idx)
        return card_dna, img, lat, decoder_used

    if run_id_fallback and run_id_fallback.strip():
        run_dir, manifest = RunManifestStore.load_run(run_id_fallback.strip(), root=temp_root)
        decoder_used = str((manifest.get("run_params") or {}).get("wall_decoder_used") or "full_vae_batch")
        card_dna, img, lat = RunManifestStore.load_slot_artifacts(run_dir, manifest, slot_idx)
        return card_dna, img, lat, decoder_used

    raise ValueError(
        "DraftPickAndEnhance requires either a connected 'bundle' OR a valid 'run_id_fallback' "
        "(auto-filled by the 32-tile preview wall when you click a tile, even after Abort)."
    )


def _pil_to_comfy_image_tensor(pil_img: Any) -> Any:
    import numpy as np
    import torch

    arr = np.asarray(pil_img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def _run_steppe_upscaler(steppe_upscaler: Any, latent_cpu: Any, hff: float) -> Any:
    """Invoke optional ComfyUI-Steppe upscaler cleanly without hard dependency."""
    if steppe_upscaler is None:
        raise ValueError(
            "enhance_mode='steppe_instant_2x' requires connecting an optional 'steppe_upscaler' "
            "(from ComfyUI-Steppe). Switch to 'strict_turbo', 'strict_quality', or 'creative_reimagine' "
            "for zero-dependency built-in restoration."
        )
    # Try common ComfyUI-Steppe callable/object shapes defensively
    if callable(steppe_upscaler):
        return steppe_upscaler(latent_cpu, hff=float(hff))
    if hasattr(steppe_upscaler, "upscale"):
        return steppe_upscaler.upscale(latent_cpu, hff=float(hff))
    raise TypeError(f"Unsupported steppe_upscaler object type: {type(steppe_upscaler).__name__}")


def execute_pick_and_enhance(
    *,
    selected_indices: str,
    model_refine: Any,
    clip: Any,
    vae: Any,
    bundle: dict[str, Any] | None = None,
    run_id_fallback: str = "",
    enhance_mode: str = "strict_quality",
    target_width: int = 896,
    target_height: int = 1152,
    denoise: float = 0.0,
    steps: int = 0,
    cfg: float = 0.0,
    variation_count: int = 1,
    sampler_name: str = "er_sde",
    scheduler: str = "simple",
    turbo_lora_for_strict_turbo: str = "none",
    turbo_strength: float = 0.90,
    override_style_lora: str = "keep_draft",
    override_style_strength: float = 0.65,
    char_lora_override: str = "keep_draft",
    char_lora_strength: float = 0.80,
    char_lora_end_percent: float = 0.65,
    extra_prompt_append: str = "",
    steppe_upscaler: Any = None,
    steppe_hff: float = 0.65,
    cache: WorkingSetLoRACache = GLOBAL_LORA_CACHE,
    temp_root: Path | None = None,
) -> tuple[Any, str]:
    """Enhance 1..K selected tiles in Strict Faithful Restore or Creative Re-Imagine mode."""
    import comfy.sample  # type: ignore
    import torch
    from PIL import Image

    slots = parse_selected_indices(selected_indices)

    # Resolve sensible mode defaults when user leaves numeric controls at 0 (auto)
    mode = enhance_mode.strip().lower()
    if mode not in ("strict_turbo", "strict_quality", "creative_reimagine", "steppe_instant_2x"):
        raise ValueError(f"Unknown enhance_mode: {enhance_mode!r}")

    if mode == "strict_turbo":
        eff_denoise = denoise if denoise > 0.0 else 0.45
        eff_steps = steps if steps > 0 else 10
        eff_cfg = cfg if cfg > 0.0 else 1.0
        eff_vars = 1
    elif mode == "strict_quality":
        has_steppe = steppe_upscaler is not None
        eff_denoise = denoise if denoise > 0.0 else (0.30 if has_steppe else 0.48)
        eff_steps = steps if steps > 0 else (12 if has_steppe else 20)
        eff_cfg = cfg if cfg > 0.0 else 4.5
        eff_vars = 1
    elif mode == "creative_reimagine":
        eff_denoise = denoise if denoise > 0.0 else 0.68
        eff_steps = steps if steps > 0 else 22
        eff_cfg = cfg if cfg > 0.0 else 4.5
        eff_vars = max(1, min(4, int(variation_count)))
    else:
        eff_denoise = 0.0
        eff_steps = 1
        eff_cfg = 1.0
        eff_vars = 1

    out_tensors: list[Any] = []
    dna_records: list[dict[str, Any]] = []

    for slot in slots:
        card_dna, draft_pil, draft_latent, wall_decoder_used = _resolve_card_source(
            bundle=bundle,
            run_id_fallback=run_id_fallback,
            slot_idx=slot,
            temp_root=temp_root,
        )

        # Tier 0: pure 1-step Steppe latent 2x upscale (optional third-party node)
        if mode == "steppe_instant_2x":
            up_lat = _run_steppe_upscaler(steppe_upscaler, draft_latent, steppe_hff)
            img_t = vae.decode(up_lat)
            if img_t.ndim == 5:
                img_t = img_t[:, 0]
            out_tensors.append(img_t.detach().cpu())
            rec = dict(card_dna)
            rec["enhance"] = {"mode": mode, "steppe_hff": steppe_hff}
            dna_records.append(rec)
            continue

        # Prepare base latent at target resolution.
        # If the wall PNG was rendered by fast TAE / linear preview, decode the exact
        # lossless saved draft_latent through the real VAE first so Enhance loses 0 fidelity!
        if steppe_upscaler is not None and mode == "strict_quality":
            init_latent = _run_steppe_upscaler(steppe_upscaler, draft_latent, steppe_hff)
        else:
            src_pil = draft_pil
            if wall_decoder_used in ("lighttaew2_1", "wan21_linear"):
                dec = vae.decode(draft_latent.float())
                if dec.ndim == 5:
                    dec = dec[:, 0]
                arr_u8 = dec[0].clamp(0.0, 1.0).mul(255.0).byte().cpu().numpy()
                src_pil = Image.fromarray(arr_u8)
            resized = src_pil.resize((int(target_width), int(target_height)), Image.Resampling.LANCZOS)
            pixels = _pil_to_comfy_image_tensor(resized)
            init_latent = vae.encode(pixels[:, :, :, :3])

        # Build prompt & conditioning
        prompt_text = str(card_dna.get("prompt") or "")
        if extra_prompt_append and extra_prompt_append.strip():
            prompt_text = f"{prompt_text}, {extra_prompt_append.strip()}" if prompt_text else extra_prompt_append.strip()
        neg_text = str(card_dna.get("negative") or "")

        pos_cond = clip.encode_from_tokens_scheduled(clip.tokenize(prompt_text))
        neg_cond = clip.encode_from_tokens_scheduled(clip.tokenize(neg_text))

        # Assemble LoRA stack for this tile
        work_model = model_refine.clone()
        mounted_summary: list[dict[str, Any]] = []

        if mode == "strict_turbo" and turbo_lora_for_strict_turbo and turbo_lora_for_strict_turbo != "none":
            sd = cache.get(turbo_lora_for_strict_turbo)
            work_model = _apply_single_lora(work_model, sd, turbo_strength, mode="patch")
            mounted_summary.append({"role": "turbo", "file": turbo_lora_for_strict_turbo, "strength": turbo_strength})

        draft_loras = card_dna.get("loras") or []

        # 1) Style LoRA(s)
        if override_style_lora == "keep_draft":
            for m in draft_loras:
                if m.get("role") == "style":
                    s = float(m.get("effective_strength", m.get("raw_strength", 0.65)))
                    work_model = _apply_single_lora(work_model, cache.get(m["file"]), s, mode="patch")
                    mounted_summary.append({"role": "style", "file": m["file"], "strength": s})
        elif override_style_lora and override_style_lora != "none":
            work_model = _apply_single_lora(
                work_model, cache.get(override_style_lora), override_style_strength, mode="patch"
            )
            mounted_summary.append(
                {"role": "style", "file": override_style_lora, "strength": override_style_strength}
            )

        # 2) Concept / Outfit LoRAs preserved from draft
        for m in draft_loras:
            if m.get("role") in ("concept_action", "outfit"):
                s = float(m.get("effective_strength", m.get("raw_strength", 0.70)))
                work_model = _apply_single_lora(work_model, cache.get(m["file"]), s, mode="patch")
                mounted_summary.append({"role": m["role"], "file": m["file"], "strength": s})

        # 3) Character LoRA (with optional Hook schedule so final 35% stays crisp in target style)
        char_specs: list[tuple[str, float]] = []
        if char_lora_override == "keep_draft":
            for m in draft_loras:
                if m.get("role") == "character":
                    char_specs.append((m["file"], float(m.get("effective_strength", 0.80))))
        elif char_lora_override and char_lora_override != "none":
            char_specs.append((char_lora_override, float(char_lora_strength)))

        for c_file, c_str in char_specs:
            work_model, pos_cond, neg_cond, sched_mode = _apply_character_lora_with_optional_hook(
                work_model,
                pos_cond,
                neg_cond,
                c_file,
                c_str,
                char_lora_end_percent,
                cache,
            )
            mounted_summary.append(
                {"role": "character", "file": c_file, "strength": c_str, "schedule": sched_mode}
            )

        # Apply draft shift cleanly for AuraFlow/Anima models
        eff_shift = float(card_dna.get("effective_shift") or card_dna.get("shift") or 1.73)
        try:
            work_model = apply_auraflow_shift(work_model, eff_shift)
        except Exception:
            pass

        # Sample ALL variations FIRST while work_model stays 100% GPU-resident,
        # then VAE-decode afterwards so mid-loop VAE residency never forces UNET
        # into lowvram offloading on variation #2..#4.
        base_seed = int(card_dna.get("seed", 42))
        sampled_runs: list[tuple[int, int, Any]] = []
        for var_i in range(eff_vars):
            var_seed = base_seed if var_i == 0 else ((base_seed + 1009 * var_i) & 0x7FFFFFFF)
            noise = comfy.sample.prepare_noise(init_latent, var_seed, None)
            samples = comfy.sample.sample(
                work_model,
                noise,
                int(eff_steps),
                float(eff_cfg),
                sampler_name,
                scheduler,
                pos_cond,
                neg_cond,
                init_latent,
                denoise=float(eff_denoise),
                disable_noise=False,
                start_step=None,
                last_step=None,
                force_full_denoise=True,
                noise_mask=None,
                seed=var_seed,
            )
            sampled_runs.append((var_i, var_seed, samples.detach().cpu()))

        for var_i, var_seed, samples_cpu in sampled_runs:
            img_t = vae.decode(samples_cpu)
            if img_t.ndim == 5:
                img_t = img_t[:, 0]
            out_tensors.append(img_t.detach().cpu())

            rec = dict(card_dna)
            rec["enhance"] = {
                "mode": mode,
                "variation_index": var_i,
                "seed": var_seed,
                "width": target_width,
                "height": target_height,
                "steps": eff_steps,
                "cfg": eff_cfg,
                "denoise": eff_denoise,
                "shift": eff_shift,
                "mounted_loras": mounted_summary,
                "used_steppe": steppe_upscaler is not None and mode == "strict_quality",
            }
            dna_records.append(rec)

    enhanced_batch = torch.cat(out_tensors, dim=0)
    dna_json = json.dumps(
        {"schema": "comfyui.blindbox_draft.enhanced/v1", "items": dna_records},
        indent=2,
        ensure_ascii=False,
    )
    return enhanced_batch, dna_json
