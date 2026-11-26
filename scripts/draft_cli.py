#!/usr/bin/env python3
"""Headless & Agent CLI for comfyui-blindbox-draft.

Subcommands:
  deal     Dry-run pure-Python blind-box deck planning (no GPU / no ComfyUI needed).
  draft    Submit a Blind-Box Draft workflow to a running ComfyUI server, wait for
           completion, save individual tiles + numbered contact sheet + run_id.
  enhance  Submit DraftPickAndEnhance using run_id_fallback in Strict or Creative
           mode and download the restored HD images + selected DNA JSON.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from blindbox_core.dealer import deal_box  # noqa: E402
from blindbox_core.lora_scanner import load_curated_rack_json  # noqa: E402
from blindbox_core.schema import LoRASlotSpec, SlotLocks  # noqa: E402


def _http_json(base_url: str, path: str, payload: dict | None = None, timeout: float = 120.0) -> dict:
    url = base_url.rstrip("/") + path
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_bytes(base_url: str, path: str, timeout: float = 120.0) -> bytes:
    url = base_url.rstrip("/") + path
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read()


def _wait_prompt(base_url: str, prompt_id: str, timeout_s: float = 300.0) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        hist = _http_json(base_url, f"/history/{prompt_id}", timeout=30.0)
        if prompt_id in hist:
            entry = hist[prompt_id]
            status = (entry.get("status") or {}).get("status_str")
            if status == "error":
                raise RuntimeError(f"ComfyUI execution failed for prompt_id={prompt_id}: {entry.get('status')}")
            return entry
        time.sleep(0.5)
    raise TimeoutError(f"Timed out waiting for ComfyUI prompt_id={prompt_id} after {timeout_s}s")


def _make_numbered_sheet(images: list[tuple[str, bytes]], out_path: Path, cols: int = 8) -> None:
    from PIL import Image, ImageDraw

    if not images:
        return
    rows = (len(images) + cols - 1) // cols
    tw, th, hdr = 256, 320, 26
    canvas = Image.new("RGB", (cols * tw, rows * (th + hdr)), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    for idx, (label, raw_bytes) in enumerate(images):
        r, c = divmod(idx, cols)
        x0, y0 = c * tw, r * (th + hdr)
        draw.rectangle([x0, y0, x0 + tw - 1, y0 + hdr - 1], fill=(30, 34, 44))
        draw.text((x0 + 6, y0 + 6), f"{idx + 1:02d} | {label[:28]}", fill=(242, 245, 250))
        im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        im.thumbnail((tw - 4, th - 4), Image.Resampling.LANCZOS)
        canvas.paste(im, (x0 + (tw - im.width) // 2, y0 + hdr + (th - im.height) // 2))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=90)


def cmd_deal(args: argparse.Namespace) -> int:
    rack = None
    if args.rack_json:
        specs = {
            "style": LoRASlotSpec(mode=args.style_lora_mode),
            "character": LoRASlotSpec(
                mode="locked" if args.locked_char_lora else "off",
                locked_file=args.locked_char_lora or "",
                locked_strength=args.locked_char_strength,
            ),
            "concept_action": LoRASlotSpec(mode=args.concept_lora_mode),
            "outfit": LoRASlotSpec(mode="off"),
        }
        rack = load_curated_rack_json(
            args.rack_json,
            rating_filter="sfw_only",
            expected_blocks=28,
            role_specs=specs,
        )

    locks = SlotLocks(
        lock_style=args.lock_style,
        style_override=args.style_override,
        lock_character=args.lock_character,
        character_override=args.character_override,
        lock_outfit=args.lock_outfit,
        outfit_override=args.outfit_override,
        lock_scene=args.lock_scene,
        scene_override=args.scene_override,
    )
    deck = deal_box(
        subject_prompt=args.prompt,
        chaos=args.chaos,
        count=args.count,
        box_seed=args.seed,
        locks=locks,
        style_source=args.style_source,
        lora_rack=rack,
    )
    print(json.dumps(deck.to_manifest_dict(), indent=2, ensure_ascii=False))
    return 0


def cmd_draft(args: argparse.Namespace) -> int:
    graph: dict = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": args.unet, "weight_dtype": "default"}},
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": args.clip, "type": "stable_diffusion", "device": "default"},
        },
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": args.vae}},
        "5": {
            "class_type": "BlindBoxPromptDeck",
            "inputs": {
                "subject_prompt": args.prompt,
                "chaos": args.chaos,
                "count": args.count,
                "box_seed": args.seed,
                "style_source": args.style_source,
                "lock_style": args.lock_style,
                "lock_character": args.lock_character,
                "lock_outfit": args.lock_outfit,
                "lock_scene": args.lock_scene,
                "style_override": args.style_override,
                "character_override": args.character_override,
                "outfit_override": args.outfit_override,
                "scene_override": args.scene_override,
                "lora_groups_override": args.lora_groups_override,
                "micro_batch_hint": args.micro_batch,
            },
        },
        "6": {
            "class_type": "AnimaMultiPromptBatchDraft",
            "inputs": {
                "model": ["1", 0],
                "clip": ["2", 0],
                "vae": ["3", 0],
                "deck": ["5", 0],
                "turbo_lora": args.turbo_lora,
                "turbo_strength": args.turbo_strength,
                "width": args.width,
                "height": args.height,
                "steps": args.steps,
                "sampler_name": args.sampler,
                "scheduler": args.scheduler,
                "micro_batch": args.micro_batch,
                "preview_every_n_steps": args.preview_every,
            },
        },
        "7": {
            "class_type": "PreviewImage",
            "inputs": {"images": ["6", 0]},
        },
    }

    if args.rack_json or args.style_lora_mode != "off" or args.locked_char_lora:
        graph["4"] = {
            "class_type": "BlindBoxLoRARack",
            "inputs": {
                "rack_source": "curated_json" if args.rack_json else "folder_autoscan",
                "root_folder": args.lora_root,
                "rating_filter": "sfw_only",
                "expected_blocks": 28,
                "style_lora_mode": args.style_lora_mode,
                "locked_style_lora": args.locked_style_lora or "none",
                "locked_style_strength": 0.70,
                "character_lora_mode": "locked" if args.locked_char_lora else "off",
                "locked_char_lora": args.locked_char_lora or "none",
                "locked_char_strength": args.locked_char_strength,
                "concept_lora_mode": args.concept_lora_mode,
                "locked_concept_lora": "none",
                "locked_concept_strength": 0.70,
                "outfit_lora_mode": "off",
                "locked_outfit_lora": "none",
                "locked_outfit_strength": 0.75,
                "custom_rack_json": args.rack_json or "",
            },
        }
        graph["5"]["inputs"]["lora_rack"] = ["4", 0]

    t0 = time.perf_counter()
    resp = _http_json(args.host, "/prompt", {"prompt": graph})
    prompt_id = resp["prompt_id"]
    entry = _wait_prompt(args.host, prompt_id, timeout_s=args.timeout)
    wall_s = round(time.perf_counter() - t0, 2)

    node6_out = (entry.get("outputs") or {}).get("6") or {}
    run_id = (node6_out.get("run_id") or [""])[0]
    elapsed_s = (node6_out.get("elapsed_s") or [wall_s])[0]

    img_refs = ((entry.get("outputs") or {}).get("7") or {}).get("images") or []
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[tuple[str, bytes]] = []
    for i, ref in enumerate(img_refs):
        qs = urllib.parse.urlencode(
            {"filename": ref["filename"], "subfolder": ref.get("subfolder", ""), "type": ref.get("type", "temp")}
        )
        raw = _http_bytes(args.host, f"/view?{qs}")
        (out_dir / f"tile_{i + 1:02d}.png").write_bytes(raw)
        downloaded.append((f"Tile #{i + 1:02d}", raw))

    sheet_path = out_dir / "contact_sheet.jpg"
    _make_numbered_sheet(downloaded, sheet_path, cols=8 if len(downloaded) >= 16 else 4)
    summary = {
        "prompt_id": prompt_id,
        "run_id": run_id,
        "count": len(downloaded),
        "node_elapsed_s": elapsed_s,
        "client_wall_s": wall_s,
        "contact_sheet": str(sheet_path),
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def cmd_enhance(args: argparse.Namespace) -> int:
    graph: dict = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": args.unet, "weight_dtype": "default"}},
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": args.clip, "type": "stable_diffusion", "device": "default"},
        },
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": args.vae}},
        "4": {
            "class_type": "DraftPickAndEnhance",
            "inputs": {
                "model_refine": ["1", 0],
                "clip": ["2", 0],
                "vae": ["3", 0],
                "selected_indices": args.pick,
                "enhance_mode": args.mode,
                "target_width": args.width,
                "target_height": args.height,
                "denoise": args.denoise,
                "steps": args.steps,
                "cfg": args.cfg,
                "variation_count": args.variations,
                "sampler_name": args.sampler,
                "scheduler": args.scheduler,
                "run_id_fallback": args.run_id,
                "turbo_lora_for_strict_turbo": args.turbo_lora,
                "turbo_strength": args.turbo_strength,
                "override_style_lora": args.override_style_lora,
                "override_style_strength": args.override_style_strength,
                "char_lora_override": args.char_lora_override,
                "char_lora_strength": args.char_lora_strength,
                "char_lora_end_percent": args.char_lora_end_percent,
                "extra_prompt_append": args.extra_prompt,
            },
        },
        "5": {"class_type": "PreviewImage", "inputs": {"images": ["4", 0]}},
    }

    t0 = time.perf_counter()
    resp = _http_json(args.host, "/prompt", {"prompt": graph})
    prompt_id = resp["prompt_id"]
    entry = _wait_prompt(args.host, prompt_id, timeout_s=args.timeout)
    wall_s = round(time.perf_counter() - t0, 2)

    img_refs = ((entry.get("outputs") or {}).get("5") or {}).get("images") or []
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for i, ref in enumerate(img_refs):
        qs = urllib.parse.urlencode(
            {"filename": ref["filename"], "subfolder": ref.get("subfolder", ""), "type": ref.get("type", "temp")}
        )
        raw = _http_bytes(args.host, f"/view?{qs}")
        p = out_dir / f"enhanced_{args.mode}_{i + 1:02d}.png"
        p.write_bytes(raw)
        saved.append(str(p))

    summary = {"prompt_id": prompt_id, "run_id": args.run_id, "mode": args.mode, "wall_s": wall_s, "files": saved}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Headless CLI for comfyui-blindbox-draft")
    sub = parser.add_subparsers(dest="cmd", required=True)

    def add_common_deal_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--prompt", required=True)
        p.add_argument("--chaos", type=int, default=65)
        p.add_argument("--count", type=int, default=32)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--style-source", default="lora_and_tags", choices=["lora_and_tags", "lora_only", "tags_only"])
        p.add_argument("--lock-style", action="store_true")
        p.add_argument("--style-override", default="")
        p.add_argument("--lock-character", action="store_true")
        p.add_argument("--character-override", default="")
        p.add_argument("--lock-outfit", action="store_true")
        p.add_argument("--outfit-override", default="")
        p.add_argument("--lock-scene", action="store_true")
        p.add_argument("--scene-override", default="")
        p.add_argument("--rack-json", default="")
        p.add_argument("--style-lora-mode", default="off", choices=["off", "locked", "blindbox_auto"])
        p.add_argument("--locked-style-lora", default="")
        p.add_argument("--locked-char-lora", default="")
        p.add_argument("--locked-char-strength", type=float, default=0.80)
        p.add_argument("--concept-lora-mode", default="off", choices=["off", "locked", "blindbox_auto"])

    p_deal = sub.add_parser("deal", help="Dry-run pure-Python blind-box deck")
    add_common_deal_args(p_deal)

    p_draft = sub.add_parser("draft", help="Run Blind-Box Draft on live ComfyUI")
    add_common_deal_args(p_draft)
    p_draft.add_argument("--host", default="http://127.0.0.1:8188")
    p_draft.add_argument("--out", required=True)
    p_draft.add_argument("--unet", default="anima_base_model.safetensors")
    p_draft.add_argument("--clip", default="qwen_3_06b_base.safetensors")
    p_draft.add_argument("--vae", default="qwen_image_vae.safetensors")
    p_draft.add_argument("--turbo-lora", default="anima_turbo_lora.safetensors")
    p_draft.add_argument("--turbo-strength", type=float, default=0.90)
    p_draft.add_argument("--lora-root", default="Anima")
    p_draft.add_argument("--lora-groups-override", type=int, default=0)
    p_draft.add_argument("--width", type=int, default=576)
    p_draft.add_argument("--height", type=int, default=768)
    p_draft.add_argument("--steps", type=int, default=6)
    p_draft.add_argument("--micro-batch", type=int, default=4)
    p_draft.add_argument("--preview-every", type=int, default=2)
    p_draft.add_argument("--sampler", default="er_sde")
    p_draft.add_argument("--scheduler", default="simple")
    p_draft.add_argument("--timeout", type=float, default=240.0)

    p_enh = sub.add_parser("enhance", help="Enhance picked tiles from a run_id")
    p_enh.add_argument("--host", default="http://127.0.0.1:8188")
    p_enh.add_argument("--run-id", required=True)
    p_enh.add_argument("--pick", required=True, help="1-based tile numbers e.g. '4,17'")
    p_enh.add_argument(
        "--mode",
        default="strict_quality",
        choices=["strict_quality", "strict_turbo", "creative_reimagine", "steppe_instant_2x"],
    )
    p_enh.add_argument("--out", required=True)
    p_enh.add_argument("--unet", default="anima_base_model.safetensors")
    p_enh.add_argument("--clip", default="qwen_3_06b_base.safetensors")
    p_enh.add_argument("--vae", default="qwen_image_vae.safetensors")
    p_enh.add_argument("--turbo-lora", default="anima_turbo_lora.safetensors")
    p_enh.add_argument("--turbo-strength", type=float, default=0.90)
    p_enh.add_argument("--width", type=int, default=896)
    p_enh.add_argument("--height", type=int, default=1152)
    p_enh.add_argument("--denoise", type=float, default=0.0)
    p_enh.add_argument("--steps", type=int, default=0)
    p_enh.add_argument("--cfg", type=float, default=0.0)
    p_enh.add_argument("--variations", type=int, default=1)
    p_enh.add_argument("--override-style-lora", default="keep_draft")
    p_enh.add_argument("--override-style-strength", type=float, default=0.65)
    p_enh.add_argument("--char-lora-override", default="keep_draft")
    p_enh.add_argument("--char-lora-strength", type=float, default=0.80)
    p_enh.add_argument("--char-lora-end-percent", type=float, default=0.65)
    p_enh.add_argument("--extra-prompt", default="")
    p_enh.add_argument("--sampler", default="er_sde")
    p_enh.add_argument("--scheduler", default="simple")
    p_enh.add_argument("--timeout", type=float, default=240.0)

    args = parser.parse_args()
    if args.cmd == "deal":
        return cmd_deal(args)
    if args.cmd == "draft":
        return cmd_draft(args)
    return cmd_enhance(args)


if __name__ == "__main__":
    raise SystemExit(main())
