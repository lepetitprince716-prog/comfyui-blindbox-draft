"""Multi-prompt micro-batched Anima draft executor with clean BackendAdapter seam.

Core verified mechanism (ComfyUI 0.46.0):
- Anima.preprocess_text_embeds(c, t5xxl_ids, t5xxl_weights) pads every prompt to
  fixed [1, 512, 1024]. Dropping t5xxl_ids lets CONDRegular pass [B, 512, 1024]
  directly into Anima.forward() so B completely distinct prompts execute in one
  true GPU micro-batch with zero cross-prompt bleed.
- v1 Draft runs exclusively at CFG = 1.0 (Turbo path), evaluating zero uncond
  passes.
- Non-Anima models lacking preprocess_text_embeds automatically use the clean
  sequential fallback adapter so the node never crashes on foreign models.
"""

from __future__ import annotations

import logging
import statistics
import time
from typing import Any, Callable, Protocol

from ..blindbox_core.dealer import validate_deck_preflight
from ..blindbox_core.schema import DraftCardSpec, DraftDeck

from .lora_runner import (
    DEFAULT_MOUNT_MODE,
    GLOBAL_LORA_CACHE,
    WorkingSetLoRACache,
    apply_auraflow_shift,
    mount_dynamic_group_stack,
    prepare_frozen_base,
)
from .preview_stream import (
    BlindBoxEventEmitter,
    RunManifestStore,
    load_optional_wan21_tae,
    project_wan21_batch_to_pils,
)

logger = logging.getLogger("comfyui_blindbox_draft.anima_batch")


class DraftBackendAdapter(Protocol):
    """Seam allowing future Phase 4 backends (e.g. MOSS-Image OPD) cleanly."""

    name: str
    supports_multiprompt_batch: bool

    def encode_deck_prompts(self, model: Any, clip: Any, cards: tuple[DraftCardSpec, ...]) -> dict[int, Any]: ...

    def sample_micro_batch(
        self,
        model: Any,
        cards: list[DraftCardSpec],
        encoded_map: dict[int, Any],
        *,
        width: int,
        height: int,
        steps: int,
        sampler_name: str,
        scheduler: str,
        on_preview_step: Callable[[int, Any], None] | None = None,
    ) -> Any: ...


def _is_anima_model(model: Any) -> bool:
    try:
        dm = model.model.diffusion_model
        return callable(getattr(dm, "preprocess_text_embeds", None))
    except Exception:
        return False


def _encode_single_clip_prompt(clip: Any, text: str) -> list[list[Any]]:
    tokens = clip.tokenize(text)
    return clip.encode_from_tokens_scheduled(tokens)


class AnimaMultiPromptAdapter:
    """Anima 28-block true multi-prompt [B, 512, 1024] micro-batch adapter."""

    name = "anima_multiprompt"
    supports_multiprompt_batch = True

    def encode_deck_prompts(self, model: Any, clip: Any, cards: tuple[DraftCardSpec, ...]) -> dict[int, Any]:
        import comfy.model_management as mm  # type: ignore
        import torch

        raw_conds = {c.card_idx: _encode_single_clip_prompt(clip, c.prompt) for c in cards}

        mm.load_models_gpu([model])
        dm = model.model.diffusion_model
        device = model.load_device
        dtype = model.model.get_dtype()

        encoded: dict[int, Any] = {}
        with torch.no_grad():
            for cid, cond_list in raw_conds.items():
                c_tensor, c_dict = cond_list[0]
                t5_ids = c_dict.get("t5xxl_ids")
                t5_w = c_dict.get("t5xxl_weights")
                c_in = c_tensor.to(device=device, dtype=dtype)
                if t5_ids is not None:
                    t5_ids = t5_ids.to(device=device)
                    if t5_ids.ndim == 1:
                        t5_ids = t5_ids.unsqueeze(0)
                if t5_w is not None:
                    t5_w = t5_w.to(device=device, dtype=dtype)
                    if t5_w.ndim == 1:
                        t5_w = t5_w.unsqueeze(0)
                    if t5_w.ndim == 2:
                        t5_w = t5_w.unsqueeze(-1)
                emb = dm.preprocess_text_embeds(c_in, t5_ids, t5xxl_weights=t5_w)
                encoded[cid] = emb.detach().cpu()
        return encoded

    def sample_micro_batch(
        self,
        model: Any,
        cards: list[DraftCardSpec],
        encoded_map: dict[int, Any],
        *,
        width: int,
        height: int,
        steps: int,
        sampler_name: str,
        scheduler: str,
        on_preview_step: Callable[[int, Any], None] | None = None,
    ) -> Any:
        import comfy.model_management as mm  # type: ignore
        import comfy.sample  # type: ignore
        import torch

        empty_1 = torch.zeros([1, 16, 1, height // 8, width // 8], device="cpu")
        noise = torch.cat([comfy.sample.prepare_noise(empty_1, c.seed, None) for c in cards], dim=0)
        latent_image = torch.zeros_like(noise)

        cond_cat = torch.cat([encoded_map[c.card_idx] for c in cards], dim=0)
        positive = [[cond_cat, {}]]
        negative = [[torch.zeros_like(cond_cat[:1]), {}]]

        def _callback(step: int, denoised: Any, x: Any, total_steps: int) -> None:
            mm.throw_exception_if_processing_interrupted()
            if on_preview_step is not None:
                on_preview_step(step, denoised)

        return comfy.sample.sample(
            model,
            noise,
            steps,
            1.0,  # v1 Draft runs exclusively at CFG 1.0 (Turbo path)
            sampler_name,
            scheduler,
            positive,
            negative,
            latent_image,
            denoise=1.0,
            disable_noise=False,
            start_step=None,
            last_step=None,
            force_full_denoise=True,
            noise_mask=None,
            callback=_callback,
            seed=cards[0].seed,
        )


class FallbackSequentialAdapter:
    """Clean micro_batch=1 fallback when connected to a non-Anima MODEL."""

    name = "generic_sequential"
    supports_multiprompt_batch = False

    def encode_deck_prompts(self, model: Any, clip: Any, cards: tuple[DraftCardSpec, ...]) -> dict[int, Any]:
        return {c.card_idx: _encode_single_clip_prompt(clip, c.prompt) for c in cards}

    def sample_micro_batch(
        self,
        model: Any,
        cards: list[DraftCardSpec],
        encoded_map: dict[int, Any],
        *,
        width: int,
        height: int,
        steps: int,
        sampler_name: str,
        scheduler: str,
        on_preview_step: Callable[[int, Any], None] | None = None,
    ) -> Any:
        import comfy.model_management as mm  # type: ignore
        import comfy.sample  # type: ignore
        import torch

        lat_channels = getattr(model.model.latent_format, "latent_channels", 4)
        downscale = getattr(model.model.latent_format, "spacial_compression_ratio", 8)
        results = []
        for card in cards:
            mm.throw_exception_if_processing_interrupted()
            empty_1 = torch.zeros([1, lat_channels, height // downscale, width // downscale], device="cpu")
            noise = comfy.sample.prepare_noise(empty_1, card.seed, None)
            pos = encoded_map[card.card_idx]
            neg = [[torch.zeros_like(pos[0][0]), {}]]
            out = comfy.sample.sample(
                model,
                noise,
                steps,
                1.0,
                sampler_name,
                scheduler,
                pos,
                neg,
                torch.zeros_like(noise),
                denoise=1.0,
                seed=card.seed,
            )
            results.append(out)
        return torch.cat(results, dim=0)


def _decode_latent_batch_to_pils_and_tensors(
    vae: Any,
    latents: Any,
    *,
    max_vae_batch: int = 2,
) -> list[tuple[Any, Any]]:
    """Decode [B, C, ...] latent batch -> list of (PIL Image, [1, H, W, 3] float tensor).

    Caps VAE sub-batch at max_vae_batch=2 so 3D Wan2.1/Qwen-Image VAE activations
    stay comfortably below 16 GB consumer VRAM (preventing UNET offloading), with
    per-slice fallback on any OOM.
    """
    import comfy.model_management as mm  # type: ignore
    from PIL import Image

    b = int(latents.shape[0])
    step = max(1, int(max_vae_batch))
    out: list[tuple[Any, Any]] = []

    for start in range(0, b, step):
        sub = latents[start : start + step]
        sub_b = int(sub.shape[0])
        try:
            decoded = vae.decode(sub)
            if decoded.ndim == 5:
                decoded = decoded[:, 0]
            if int(decoded.shape[0]) == sub_b:
                decoded_cpu = decoded.detach().cpu()
                arr_u8 = decoded_cpu.clamp(0.0, 1.0).mul(255.0).byte().numpy()
                for i in range(sub_b):
                    out.append((Image.fromarray(arr_u8[i]), decoded_cpu[i : i + 1]))
                continue
        except Exception as exc:
            logger.debug("Sub-batched VAE decode (b=%d) fell back to per-slice: %s", sub_b, exc)
            mm.soft_empty_cache()

        for i in range(sub_b):
            img_tensor = vae.decode(sub[i : i + 1])
            if img_tensor.ndim == 5:
                img_tensor = img_tensor[:, 0]
            t_cpu = img_tensor.detach().cpu()
            arr = t_cpu[0].clamp(0.0, 1.0).mul(255.0).byte().numpy()
            out.append((Image.fromarray(arr), t_cpu))
    return out


def execute_blindbox_draft(
    *,
    model: Any,
    clip: Any,
    vae: Any,
    deck: DraftDeck,
    turbo_lora: str = "none",
    turbo_strength: float = 0.90,
    width: int = 576,
    height: int = 768,
    steps: int = 8,
    sampler_name: str = "er_sde",
    scheduler: str = "simple",
    micro_batch: int = 4,
    preview_every_n_steps: int = 2,
    wall_decode_mode: str = "auto_fast_wall",
    node_id: str | None = None,
    cache: WorkingSetLoRACache = GLOBAL_LORA_CACHE,
    preferred_mount_mode: str = DEFAULT_MOUNT_MODE,
    temp_root: Any = None,
) -> tuple[Any, dict[str, Any], str]:
    """Execute all N cards in co-grouped micro-batches with live UI streaming & manifest persistence.

    wall_decode_mode:
      - "auto_fast_wall": uses lighttaew2_1 tiny decoder (~15ms/img, 0 UNET eviction)
        when present in models/vae_approx/; otherwise keeps UNET 100% resident during
        sampling (streaming instant Wan2.1 previews) and runs one clean full-VAE pass
        at the end (eliminating 8x UNET<->VAE PCIe swaps).
      - "fast_latent_wall": never loads heavy 3D VAE during Draft (uses lighttaew2_1
        if present else crisp Wan2.1 projection); lossless latent_<slot>.pt is saved
        for every card so Node 4 decodes ONLY clicked tiles with full VAE.
      - "full_vae_each_batch": runs full VAE decode after every micro-batch.
    """
    import comfy.model_management as mm  # type: ignore
    import numpy as np
    import torch

    # Gate 1 mandatory preflight assertion BEFORE touching GPU memory
    validate_deck_preflight(deck)
    if wall_decode_mode not in ("auto_fast_wall", "fast_latent_wall", "full_vae_each_batch"):
        raise ValueError(f"Unknown wall_decode_mode: {wall_decode_mode!r}")

    t_run0 = time.perf_counter()
    adapter: DraftBackendAdapter = (
        AnimaMultiPromptAdapter() if _is_anima_model(model) else FallbackSequentialAdapter()
    )
    eff_mb = max(1, int(micro_batch)) if adapter.supports_multiprompt_batch else 1

    fast_tae, fast_tae_path = (
        load_optional_wan21_tae()
        if (adapter.supports_multiprompt_batch and wall_decode_mode in ("auto_fast_wall", "fast_latent_wall"))
        else (None, None)
    )
    if wall_decode_mode == "full_vae_each_batch":
        decoder_strategy = "full_vae_batch"
    elif fast_tae is not None:
        decoder_strategy = "lighttaew2_1"
    elif wall_decode_mode == "fast_latent_wall":
        decoder_strategy = "wan21_linear"
    else:
        decoder_strategy = "full_vae_end"

    store = RunManifestStore(root=temp_root)
    emitter = BlindBoxEventEmitter(node_id=node_id)
    run_params = {
        "backend": adapter.name,
        "turbo_lora": turbo_lora,
        "turbo_strength": turbo_strength,
        "width": width,
        "height": height,
        "steps": steps,
        "sampler_name": sampler_name,
        "scheduler": scheduler,
        "micro_batch": eff_mb,
        "mount_mode_preferred": preferred_mount_mode,
        "wall_decode_mode": wall_decode_mode,
        "wall_decoder_used": decoder_strategy,
        "fast_tae_path": str(fast_tae_path) if fast_tae_path else "",
    }
    manifest_path = store.init_run(deck, run_params=run_params)
    emitter.emit_run_start(run_id=store.run_id, deck=deck, steps=steps)

    # Size host-RAM LoRA cache dynamically for this deck's full working set
    all_needed_files = list(deck.unique_dynamic_lora_files) + [m.file for m in deck.frozen_loras]
    if turbo_lora and turbo_lora != "none":
        all_needed_files.append(turbo_lora)
    cache.prepare_for_working_set(all_needed_files)

    # Mount frozen base (Turbo + locked LoRAs) once
    frozen_base = prepare_frozen_base(
        model,
        turbo_lora=turbo_lora,
        turbo_strength=turbo_strength,
        frozen_loras=deck.frozen_loras,
        cache=cache,
    )

    # Encode all N prompts once before group loop
    t_enc0 = time.perf_counter()
    encoded_map = adapter.encode_deck_prompts(frozen_base, clip, deck.cards)
    encode_s = round(time.perf_counter() - t_enc0, 3)

    card_by_idx = {c.card_idx: c for c in deck.cards}
    slot_tensors: dict[int, Any] = {}
    slot_latents: dict[int, Any] = {}
    deferred_full_vae: list[tuple[DraftCardSpec, Any, float, str]] = []
    completed_slots: list[int] = []
    swap_times_ms: list[float] = []
    mount_modes_used: list[str] = []
    oom_retries = 0
    aborted = False

    def _pils_to_tensors(pils: list[Any]) -> list[tuple[Any, Any]]:
        out_p: list[tuple[Any, Any]] = []
        for im in pils:
            rgb = im.convert("RGB")
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
            out_p.append((rgb, torch.from_numpy(arr).unsqueeze(0)))
        return out_p

    def _run_chunk(group_model: Any, chunk_cards: list[DraftCardSpec], group_label: str) -> None:
        nonlocal oom_retries
        eff_shift = round(float(statistics.fmean(c.shift for c in chunk_cards)), 3)
        batch_model = apply_auraflow_shift(group_model, eff_shift) if adapter.supports_multiprompt_batch else group_model

        def _on_preview(step: int, denoised: Any) -> None:
            if preview_every_n_steps <= 0 or not adapter.supports_multiprompt_batch:
                return
            # Emit at regular cadence (e.g. step 1, 3, 5 for every_n=2) before final VAE decode
            if ((step + 1) % preview_every_n_steps == 0) and (step + 1 < steps):
                try:
                    prev_pils = project_wan21_batch_to_pils(denoised, upscale=4)
                    for idx_in_b, card in enumerate(chunk_cards):
                        emitter.emit_tile(
                            run_id=store.run_id,
                            card=card,
                            group_label=group_label,
                            stage="preview",
                            step=step + 1,
                            total_steps=steps,
                            pil_img=prev_pils[idx_in_b],
                            effective_shift=eff_shift,
                        )
                except Exception as exc:
                    logger.debug("Preview projection skipped on step %s: %s", step, exc)

        try:
            latents = adapter.sample_micro_batch(
                batch_model,
                chunk_cards,
                encoded_map,
                width=width,
                height=height,
                steps=steps,
                sampler_name=sampler_name,
                scheduler=scheduler,
                on_preview_step=_on_preview,
            )
        except Exception as exc:
            is_oom = isinstance(exc, getattr(torch.cuda, "OutOfMemoryError", RuntimeError)) or (
                "out of memory" in str(exc).lower()
            )
            if is_oom and len(chunk_cards) > 1:
                oom_retries += 1
                mm.soft_empty_cache()
                mid = max(1, len(chunk_cards) // 2)
                logger.warning(
                    "CUDA OOM on micro_batch=%d; retrying in sub-chunks (%d + %d).",
                    len(chunk_cards),
                    mid,
                    len(chunk_cards) - mid,
                )
                _run_chunk(group_model, chunk_cards[:mid], group_label)
                _run_chunk(group_model, chunk_cards[mid:], group_label)
                return
            raise

        # Decode according to wall_decode_mode (never bouncing heavy 3D VAE mid-loop in fast modes!)
        if decoder_strategy == "lighttaew2_1" and fast_tae is not None:
            decoded_pairs = _decode_latent_batch_to_pils_and_tensors(fast_tae, latents, max_vae_batch=4)
            stage_label = "final"
        elif decoder_strategy == "full_vae_batch":
            decoded_pairs = _decode_latent_batch_to_pils_and_tensors(vae, latents, max_vae_batch=2)
            stage_label = "final"
        else:
            # Instant <2ms Wan2.1 GPU RGB projection keeps UNET 100% resident across all groups
            fast_pils = project_wan21_batch_to_pils(latents, upscale=8)
            decoded_pairs = _pils_to_tensors(fast_pils)
            stage_label = "final" if decoder_strategy == "wan21_linear" else "preview"

        persist_items: list[tuple[DraftCardSpec, Any, Any, float]] = []
        for idx_in_b, card in enumerate(chunk_cards):
            lat_slice = latents[idx_in_b : idx_in_b + 1]
            pil_img, img_tensor = decoded_pairs[idx_in_b]
            slot_tensors[card.slot_idx] = img_tensor
            lat_fp16 = lat_slice.detach().to(device="cpu", dtype=torch.float16)
            slot_latents[card.slot_idx] = lat_fp16
            persist_items.append((card, pil_img, lat_slice, eff_shift))
            if decoder_strategy == "full_vae_end":
                deferred_full_vae.append((card, lat_fp16, eff_shift, group_label))

        saved = store.save_completed_batch(persist_items)
        completed_slots.extend(saved)
        for card, pil_img, _, eff_s in persist_items:
            emitter.emit_tile(
                run_id=store.run_id,
                card=card,
                group_label=group_label,
                stage=stage_label,
                step=steps,
                total_steps=steps,
                pil_img=pil_img,
                effective_shift=eff_s,
            )

    try:
        for group in deck.groups:
            mm.throw_exception_if_processing_interrupted()
            group_model = None
            try:
                group_model, mode_used, swap_ms = mount_dynamic_group_stack(
                    frozen_base,
                    group.dynamic_loras,
                    cache=cache,
                    preferred_mode=preferred_mount_mode,
                )
                mount_modes_used.append(mode_used)
                swap_times_ms.append(swap_ms)

                group_cards = [card_by_idx[cid] for cid in group.card_indices]
                for offset in range(0, len(group_cards), eff_mb):
                    mm.throw_exception_if_processing_interrupted()
                    chunk = group_cards[offset : offset + eff_mb]
                    _run_chunk(group_model, chunk, group.label)
            finally:
                # Guarantee temporary LoRA clone is released even on /interrupt or exception
                del group_model

        # One clean deferred full-VAE sweep after all groups finish sampling (zero UNET<->VAE ping-pong!)
        if decoder_strategy == "full_vae_end" and deferred_full_vae:
            for offset in range(0, len(deferred_full_vae), 2):
                mm.throw_exception_if_processing_interrupted()
                sub_items = deferred_full_vae[offset : offset + 2]
                lat_batch = torch.cat([it[1].float() for it in sub_items], dim=0)
                decoded_pairs = _decode_latent_batch_to_pils_and_tensors(vae, lat_batch, max_vae_batch=2)
                persist_upgrade: list[tuple[DraftCardSpec, Any, Any, float]] = []
                for idx_s, (card, lat_fp16, eff_s, grp_lbl) in enumerate(sub_items):
                    pil_img, img_tensor = decoded_pairs[idx_s]
                    slot_tensors[card.slot_idx] = img_tensor
                    persist_upgrade.append((card, pil_img, lat_fp16, eff_s))
                    emitter.emit_tile(
                        run_id=store.run_id,
                        card=card,
                        group_label=grp_lbl,
                        stage="final",
                        step=steps,
                        total_steps=steps,
                        pil_img=pil_img,
                        effective_shift=eff_s,
                    )
                store.save_completed_batch(persist_upgrade)
    except mm.InterruptProcessingException:
        aborted = True
        elapsed_s = round(time.perf_counter() - t_run0, 3)
        store.finalize(
            status="aborted",
            metrics={
                "elapsed_s": elapsed_s,
                "encode_s": encode_s,
                "completed_count": len(completed_slots),
                "lora_cache_hits": cache.run_hits,
                "lora_cache_misses": cache.run_misses,
                "oom_retries": oom_retries,
                "mount_modes_used": sorted(set(mount_modes_used)),
            },
        )
        emitter.emit_run_done(
            run_id=store.run_id,
            status="aborted",
            completed_slots=sorted(completed_slots),
            elapsed_s=elapsed_s,
            lora_cache_misses=cache.run_misses,
        )
        raise

    elapsed_s = round(time.perf_counter() - t_run0, 3)
    metrics = {
        "elapsed_s": elapsed_s,
        "encode_s": encode_s,
        "completed_count": len(completed_slots),
        "lora_cache_hits": cache.run_hits,
        "lora_cache_misses": cache.run_misses,
        "swap_ms_total": round(sum(swap_times_ms), 2),
        "oom_retries": oom_retries,
        "mount_modes_used": sorted(set(mount_modes_used)),
    }
    store.finalize(status="completed", metrics=metrics)
    emitter.emit_run_done(
        run_id=store.run_id,
        status="completed",
        completed_slots=sorted(completed_slots),
        elapsed_s=elapsed_s,
        lora_cache_misses=cache.run_misses,
    )

    # Assemble [N, H, W, 3] output batch ordered by visual wall slot_idx 0..N-1
    ordered_tensors = [slot_tensors[s] for s in range(deck.count)]
    images_batch = torch.cat(ordered_tensors, dim=0)

    bundle = {
        "schema": "comfyui.blindbox_draft.bundle/v1",
        "run_id": store.run_id,
        "manifest_path": str(manifest_path),
        "run_dir": str(store.run_dir),
        "deck": deck,
        "latents_by_slot": slot_latents,
        "metrics": metrics,
    }
    return images_batch, bundle, store.run_id
