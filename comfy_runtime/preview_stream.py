"""Progressive Wan21 latent preview streaming and atomic per-batch run persistence.

Atomic persistence guarantees:
- Creates temp/blindbox/<run_id>/manifest.json at run start.
- After EVERY completed micro-batch, atomically saves card_<slot:02d>.png,
  latent_<slot:02d>.pt (fp16), and updates manifest.json via os.replace.
- If the user aborts mid-run (/interrupt), all already-rendered tiles remain
  persisted on disk so Node 4 (DraftPickAndEnhance) can enhance any completed
  tile via run_id_fallback without re-running Node 3.
"""

from __future__ import annotations

import base64
import io
import json
import os
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from ..blindbox_core.schema import DraftCardSpec, DraftDeck

# Built-in fallback constants matching ComfyUI's comfy.latent_formats.Wan21
# so preview projection works cleanly even if called in unit tests.
WAN21_LATENT_RGB_FACTORS = (
    (-0.1299, -0.1692, 0.2932),
    (0.0671, 0.0406, 0.0442),
    (0.3568, 0.3148, 0.1747),
    (0.0372, -0.0234, -0.1420),
    (0.0313, 0.0150, -0.0328),
    (0.0296, -0.0371, -0.1549),
    (0.0187, 0.1813, 0.1149),
    (0.0517, 0.0727, -0.0798),
    (-0.1289, -0.0279, 0.0446),
    (-0.0255, 0.0892, 0.0432),
    (-0.1259, -0.0059, 0.1147),
    (0.0147, -0.0065, -0.0184),
    (0.1823, 0.1571, 0.0643),
    (-0.0029, -0.0454, -0.0972),
    (-0.0869, -0.0365, -0.0019),
    (-0.0663, -0.1069, -0.0947),
)
WAN21_LATENT_RGB_BIAS = (-0.0620, -0.1301, -0.0980)


def get_blindbox_temp_root(override_root: Path | None = None) -> Path:
    if override_root is not None:
        root = Path(override_root)
    else:
        try:
            import folder_paths  # type: ignore

            root = Path(folder_paths.get_temp_directory()) / "blindbox"
        except Exception:
            root = Path(tempfile.gettempdir()) / "comfyui_blindbox"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, path)


def pil_to_jpeg_data_uri(img: Any, *, max_side: int = 384, quality: int = 80) -> str:
    """Encode a PIL Image into a compact JPEG data URI for WebSocket tile streaming."""
    from PIL import Image

    rgb = img.convert("RGB")
    if max(rgb.width, rgb.height) > max_side:
        rgb = rgb.copy()
        rgb.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality, optimize=False)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def project_wan21_batch_to_pils(denoised_batch: Any, *, upscale: int = 4) -> list[Any]:
    """Project [B, 16, H, W] or [B, 16, 1, H, W] Wan21 latent batch to PIL images on GPU."""
    import torch
    from PIL import Image

    try:
        import comfy.latent_formats  # type: ignore

        lf = comfy.latent_formats.Wan21()
        factors_list = lf.latent_rgb_factors
        bias_list = lf.latent_rgb_factors_bias
    except Exception:
        factors_list = WAN21_LATENT_RGB_FACTORS
        bias_list = WAN21_LATENT_RGB_BIAS

    with torch.no_grad():
        t = denoised_batch.detach().float()
        if t.ndim == 5:
            t = t[:, :, 0]  # [B, 16, H, W]
        factors = torch.tensor(factors_list, device=t.device, dtype=torch.float32)  # [16, 3]
        bias = torch.tensor(bias_list, device=t.device, dtype=torch.float32)  # [3]
        # [B, 16, H, W] x [16, 3] -> [B, H, W, 3]
        rgb = torch.einsum("bchw,cd->bhwd", t, factors) + bias
        rgb_u8 = ((rgb + 1.0) * 0.5).clamp(0.0, 1.0).mul(255.0).byte().cpu().numpy()

    out: list[Any] = []
    for i in range(rgb_u8.shape[0]):
        im = Image.fromarray(rgb_u8[i])
        if upscale > 1:
            im = im.resize((im.width * upscale, im.height * upscale), Image.Resampling.BICUBIC)
        out.append(im)
    return out


_FAST_TAE_SINGLETON: dict[str, Any] = {"loaded": False, "path": None, "vae": None}


def load_optional_wan21_tae() -> tuple[Any | None, str | None]:
    """Load ComfyUI 0.46 native lighttaew2_1 / taew2_1 tiny Wan2.1 decoder if installed.

    Requires zero hard dependencies: if models/vae_approx/lighttaew2_1.safetensors
    is present (~22 MB, ~0.4 GB VRAM), decodes 32 Wan2.1 latents in <0.5 s without
    evicting the Anima UNET from 16 GB consumer VRAM.
    """
    if _FAST_TAE_SINGLETON["loaded"]:
        return _FAST_TAE_SINGLETON["vae"], _FAST_TAE_SINGLETON["path"]

    _FAST_TAE_SINGLETON["loaded"] = True
    try:
        import comfy.sd  # type: ignore
        import comfy.utils  # type: ignore
        import folder_paths  # type: ignore

        candidates = list(folder_paths.get_filename_list("vae_approx"))
        chosen = None
        for prefix in ("lighttaew2_1", "taew2_1", "taehv"):
            for fn in candidates:
                if Path(fn).name.lower().startswith(prefix):
                    chosen = folder_paths.get_full_path("vae_approx", fn)
                    break
            if chosen:
                break
        if chosen and Path(chosen).exists():
            tae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(chosen, safe_load=True))
            if hasattr(tae, "first_stage_model") and hasattr(tae.first_stage_model, "show_progress_bar"):
                tae.first_stage_model.show_progress_bar = False
            _FAST_TAE_SINGLETON["vae"] = tae
            _FAST_TAE_SINGLETON["path"] = chosen
            return tae, chosen
    except Exception:
        pass
    return None, None


class RunManifestStore:
    """Incremental atomic on-disk store for one Blind-Box Draft run."""

    def __init__(self, run_id: str | None = None, *, root: Path | None = None) -> None:
        self.run_id = run_id or f"bb_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        self.root = get_blindbox_temp_root(root)
        self.run_dir = self.root / self.run_id
        self.manifest_path = self.run_dir / "manifest.json"
        self._manifest: dict[str, Any] = {}

    def init_run(self, deck: DraftDeck, *, run_params: dict[str, Any]) -> Path:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._manifest = {
            "schema": "comfyui.blindbox_draft.run/v1",
            "run_id": self.run_id,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "status": "running",
            "run_params": dict(run_params),
            "deck": deck.to_manifest_dict(),
            "completed_slots": [],
            "slot_files": {},
            "effective_shifts": {},
            "metrics": {},
        }
        _atomic_write_json(self.manifest_path, self._manifest)
        return self.manifest_path

    def save_completed_batch(
        self,
        items: list[tuple[DraftCardSpec, Any, Any, float]],
    ) -> list[int]:
        """Atomically persist (card, PIL image, latent tensor [1,...], effective_shift) items."""
        import torch

        saved_slots: list[int] = []
        completed = set(self._manifest.get("completed_slots", []))
        slot_files = self._manifest.setdefault("slot_files", {})
        eff_shifts = self._manifest.setdefault("effective_shifts", {})

        for card, pil_img, latent_slice, effective_shift in items:
            slot = int(card.slot_idx)
            img_name = f"card_{slot:02d}.png"
            lat_name = f"latent_{slot:02d}.pt"
            img_path = self.run_dir / img_name
            lat_path = self.run_dir / lat_name

            pil_img.convert("RGB").save(img_path, format="PNG")
            lat_cpu = latent_slice.detach().to(device="cpu", dtype=torch.float16).contiguous()
            lat_tmp = self.run_dir / f"{lat_name}.{os.getpid()}.tmp"
            torch.save(lat_cpu, lat_tmp)
            os.replace(lat_tmp, lat_path)

            completed.add(slot)
            slot_files[str(slot)] = {"image": img_name, "latent": lat_name}
            eff_shifts[str(slot)] = round(float(effective_shift), 3)
            saved_slots.append(slot)

        self._manifest["completed_slots"] = sorted(completed)
        _atomic_write_json(self.manifest_path, self._manifest)
        return saved_slots

    def finalize(self, *, status: str, metrics: dict[str, Any]) -> Path:
        self._manifest["status"] = status
        self._manifest["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self._manifest["metrics"] = dict(metrics)
        _atomic_write_json(self.manifest_path, self._manifest)
        return self.manifest_path

    @staticmethod
    def load_run(run_id: str, *, root: Path | None = None) -> tuple[Path, dict[str, Any]]:
        clean_id = run_id.strip()
        if not clean_id or "/" in clean_id or "\\" in clean_id or ".." in clean_id:
            raise ValueError(f"Invalid run_id: {run_id!r}")
        run_dir = get_blindbox_temp_root(root) / clean_id
        manifest_path = run_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Blind-Box run manifest not found for run_id={clean_id!r} at {manifest_path}"
            )
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        return run_dir, data

    @staticmethod
    def load_slot_artifacts(
        run_dir: Path,
        manifest: dict[str, Any],
        slot_idx: int,
    ) -> tuple[dict[str, Any], Any, Any]:
        """Return (card_dna_dict, PIL Image, latent tensor [1,...]) for one completed slot."""
        import torch
        from PIL import Image

        slot_key = str(slot_idx)
        entry = (manifest.get("slot_files") or {}).get(slot_key)
        if not entry:
            completed = manifest.get("completed_slots", [])
            raise KeyError(
                f"Tile #{slot_idx + 1} was not completed in run {manifest.get('run_id')!r} "
                f"(completed 1-based tiles: {[s + 1 for s in completed]})."
            )

        card_dict = None
        for c in (manifest.get("deck") or {}).get("cards", []):
            if int(c.get("slot_idx", -1)) == slot_idx:
                card_dict = dict(c)
                break
        if card_dict is None:
            raise KeyError(f"Card DNA for slot_idx={slot_idx} missing from manifest.")

        eff_shift = (manifest.get("effective_shifts") or {}).get(slot_key)
        if eff_shift is not None:
            card_dict["effective_shift"] = eff_shift

        img = Image.open(run_dir / entry["image"]).convert("RGB")
        latent = torch.load(run_dir / entry["latent"], map_location="cpu", weights_only=True)
        return card_dict, img, latent


class BlindBoxEventEmitter:
    """WebSocket event emitter for the 32-tile progressive ComfyUI frontend wall."""

    def __init__(self, node_id: str | None = None, *, enabled: bool = True) -> None:
        self.node_id = str(node_id) if node_id is not None else ""
        self.enabled = enabled

    def _send(self, event_name: str, payload: dict[str, Any]) -> None:
        if not self.enabled:
            return
        try:
            from server import PromptServer  # type: ignore

            inst = getattr(PromptServer, "instance", None)
            if inst is not None:
                inst.send_sync(event_name, payload)
        except Exception:
            # Running headless or inside pytest without PromptServer
            pass

    def emit_run_start(self, *, run_id: str, deck: DraftDeck, steps: int) -> None:
        group_labels = {g.group_id: g.label for g in deck.groups}
        cards_meta = [
            {
                "slot_idx": c.slot_idx,
                "card_idx": c.card_idx,
                "group_id": c.group_id,
                "group_label": group_labels.get(c.group_id, "Base"),
                "rarity": c.rarity_bucket,
                "wildcard": c.is_wildcard,
                "seed": c.seed,
                "shift": c.shift,
                "axes": dict(c.axes),
                "lora_chips": [f"{m.name[:16]} ({m.effective_strength:.2f})" for m in c.all_loras],
                "prompt": c.prompt,
            }
            for c in sorted(deck.cards, key=lambda x: x.slot_idx)
        ]
        self._send(
            "blindbox.run_start",
            {
                "node_id": self.node_id,
                "run_id": run_id,
                "count": deck.count,
                "chaos": deck.chaos,
                "box_seed": deck.box_seed,
                "steps": steps,
                "groups": len(deck.groups),
                "cards": cards_meta,
            },
        )

    def emit_tile(
        self,
        *,
        run_id: str,
        card: DraftCardSpec,
        group_label: str,
        stage: str,
        step: int,
        total_steps: int,
        pil_img: Any,
        effective_shift: float | None = None,
    ) -> None:
        max_side = 288 if stage == "preview" else 560
        quality = 72 if stage == "preview" else 88
        self._send(
            "blindbox.draft_tile",
            {
                "node_id": self.node_id,
                "run_id": run_id,
                "slot_idx": card.slot_idx,
                "card_idx": card.card_idx,
                "group_id": card.group_id,
                "group_label": group_label,
                "stage": stage,
                "step": step,
                "total_steps": total_steps,
                "rarity": card.rarity_bucket,
                "wildcard": card.is_wildcard,
                "seed": card.seed,
                "shift": effective_shift if effective_shift is not None else card.shift,
                "lora_chips": [f"{m.name[:16]} ({m.effective_strength:.2f})" for m in card.all_loras],
                "prompt": card.prompt,
                "image": pil_to_jpeg_data_uri(pil_img, max_side=max_side, quality=quality),
            },
        )

    def emit_run_done(
        self,
        *,
        run_id: str,
        status: str,
        completed_slots: list[int],
        elapsed_s: float,
        lora_cache_misses: int,
    ) -> None:
        self._send(
            "blindbox.run_done",
            {
                "node_id": self.node_id,
                "run_id": run_id,
                "status": status,
                "completed_slots": completed_slots,
                "elapsed_s": round(elapsed_s, 2),
                "lora_cache_misses": lora_cache_misses,
            },
        )
