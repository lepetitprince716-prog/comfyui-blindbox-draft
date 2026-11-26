# comfyui-blindbox-draft

**English** | **[简体中文](README.zh-CN.md)**

A local **Midjourney-style Blind-Box Draft Mode** node pack for ComfyUI targeting **Anima (28-block)** — built for rapid creative exploration with **true multi-prompt GPU micro-batching**, **one `0–100` chaos knob**, **4-role LoRA co-grouping**, a **decoupled full-canvas 32-tile progressive preview wall**, and **Strict / Creative dual-intent HD restoration**.

## Measured Performance (RTX 5080 16 GB, ComfyUI v0.46.0)

| Workload | Settings | Wall Time | Peak VRAM | Notes |
|---|---|---:|---:|---|
| **32-card Blind-Box Wall (`auto_fast_wall`)** | `576×768`, 6 steps, CFG 1.0, `micro_batch=4`, 8 distinct Style LoRAs (cold cache, `lighttaew2_1` native `TAEHV` preview) | **24.69 s** (`0.77 s/card`) | **7.5–8.1 GB** (`46–51%`) | Live step-2/4 blur→sharp emergence; lossless full-VAE decode restored automatically on Enhance from persisted `latent_*.pt` |
| **16-card Character-Lock Style Showdown** | `512×640`, 8 steps, 1 frozen Character LoRA + 4 Style LoRAs | **12.34 s** (`0.77 s/card`) | **~7.5 GB** | Zero base-model drift (`0.0` MAE) via `bypass` LoRA mounting |
| **Strict Quality HD Enhance** | `896×1152`, 22 steps, CFG 4.0, `denoise 0.48` | **~6.5 s** | **~8.5 GB** | Preserves composition, pose, and face from picked draft |
| **Creative Re-Imagine 2× Variations** | `896×1152`, 2 variations, `denoise 0.62`, post-loop `vae.decode` | **29.45 s** (`2.79 it/s`) | **~9.2 GB** | Samples all variations while UNET is GPU-resident before VAE decode |

> Optional fast wall preview decoder: place Apache-2.0 [`lighttaew2_1.safetensors`](https://huggingface.co/lightx2v/Autoencoders) (~45 MB) into `ComfyUI/models/vae_approx/`. When absent, `auto_fast_wall` gracefully falls back to `full_vae_each_batch`.

## Architecture & Nodes (`BlindBox Draft`)

1. **`BlindBoxLoRARack`**: Zero-weight local folder auto-scan across all configured ComfyUI `loras` roots or curated JSON catalog (`style`, `character`, `concept_action`, `outfit`), with **fail-closed `sfw_only` default**, authoritative **28-block safetensors header guard**, and file-stat fingerprint invalidation.
2. **`BlindBoxPromptDeck`**: Pure-Python (`< 5 ms`) deterministic `0–100` divergence dealer with 5-axis stratification, farthest-point repulsion, N/R/SR/SSR rarity tiers, wildcard pity, 4 independent slot locks (`style`, `character`, `outfit`, `scene`), and fail-loud preflight pool checks.
3. **`AnimaMultiPromptBatchDraft`**: Compact sampler node (`380×380`) packing `micro_batch=4` completely distinct prompts per forward pass (`[B, 512, 1024]`), co-grouping LoRAs with `bypass` mounting + host-RAM working-set cache, and atomically persisting `card_XX.png` + `latent_XX.pt` + `manifest.json` per micro-batch so mid-run **Abort** preserves every finished card.
4. **`BlindBoxPreviewWall`**: Decoupled pure-canvas 32-tile progressive preview wall (`1200×880`, zero parameter sliders) featuring `8 / 6 / 4 cols` density cycling, **1-click Fullscreen Wall (`⛶ Fullscreen`, `Esc` to exit)** with uncropped `3:4` scrolling gallery tiles, DNA Lightbox (`🔍` / double-click), emerald multi-select auto-sync to downstream `DraftPickAndEnhance`, and live **Abort**.
5. **`DraftPickAndEnhance`**: Click-synced HD restorer supporting live `bundle` or post-abort `run_id_fallback` across `strict_quality`, `strict_turbo`, `creative_reimagine` (1–4 variations + ComfyUI native Hook-scheduled Character LoRA `0% → 65%`), and optional zero-dependency `STEPPE_UPSCALER` (`steppe_instant_2x`).

## Example Workflows

- `workflows/01_anima_blindbox_32_draft_and_enhance.ui.json` (and `.api.json`): Decoupled 9-node 32-card blind-box wall + Strict/Creative HD Enhance.
- `workflows/02_anima_char_lock_style_lora_showdown.ui.json` (and `.api.json`): Frozen character lock + 8-group Style LoRA showdown + Hook-scheduled Enhance.

Model filenames in the example workflows (`anima_base_model.safetensors`, `anima_turbo_lora.safetensors`, etc.) are placeholders — pick your own Anima weights in the loader nodes.

## Installation

Clone or copy this repository into `ComfyUI/custom_nodes/comfyui-blindbox-draft` and restart ComfyUI:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/lepetitprince716-prog/comfyui-blindbox-draft.git
```

No extra Python dependencies beyond standard ComfyUI (`torch`, `numpy`, `Pillow`) are required. The frontend extension (`web/blindbox_wall.js`) is a zero-build native ES module.

## Headless / Agent CLI

```bash
# Dry-run 32-card blind-box plan (pure Python, no GPU)
python3 scripts/draft_cli.py deal --prompt "1girl, rooftop sunset" --chaos 65 --count 32

# Execute 32-card Draft on ComfyUI and render a numbered contact sheet
python3 scripts/draft_cli.py draft --prompt "1girl, rooftop sunset" --chaos 65 --count 32 --out ./draft_run

# Enhance picked tiles (works even after early Abort via run_id)
python3 scripts/draft_cli.py enhance --run-id bb_20261126_031500_a1b2c3 --pick "3,17" --mode strict_quality --out ./enhanced
```

## Testing

```bash
./check
```

Runs the full `pytest` unit suite (dealer diversity, prompt hygiene, multi-root LoRA header guard, manifest abort recovery, sub-batch OOM fallback, post-loop VAE decode ordering, workflow schema & privacy checks) plus `node --check web/blindbox_wall.js`.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
