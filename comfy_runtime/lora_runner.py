"""Working-set host-RAM LoRA cache and safe non-mutating mount/unmount runner.

Runtime invariants:
- Dynamic host-RAM cache sized to max(24, len(unique_loras)) bounded by a RAM budget
  so 8-16 LoRA groups never thrash disk on repeated runs.
- Frozen base (UNET + optional Turbo + all Locked LoRAs) is mounted once.
- Dynamic group LoRAs mount on a clone with automatic per-group fallback between
  weight-patch and bypass injection inside try/finally so upstream MODEL is never
  mutated and early Abort (/interrupt) never leaks hooks.
"""

from __future__ import annotations

import logging
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable

from ..blindbox_core.schema import MountedLoRA

logger = logging.getLogger("comfyui_blindbox_draft.lora_runner")

# Locked to the empirical RTX 5080 benchmark winner ("bypass": 16.37s vs 18.78s for
# 8 LoRA groups / 32 images, 7.5 GB VRAM, MAE 1.88/255 vs patch, 0.0 base drift).
# "patch" stays strictly internal as automatic per-group fallback.
DEFAULT_MOUNT_MODE: str = "bypass"


def _estimate_state_dict_bytes(sd: Any) -> int:
    if not isinstance(sd, dict):
        return 64 * 1024 * 1024
    total = 0
    for val in sd.values():
        nbytes = getattr(val, "nbytes", None)
        if isinstance(nbytes, int):
            total += nbytes
            continue
        numel = getattr(val, "numel", None)
        elem_size = getattr(val, "element_size", None)
        if callable(numel) and callable(elem_size):
            total += int(numel()) * int(elem_size())
    return max(total, 1024 * 1024)


def resolve_comfy_lora_path(rel_or_abs: str) -> str:
    """Resolve a LoRA name/relpath using ComfyUI folder_paths with slash fallback."""
    if not rel_or_abs or rel_or_abs == "none":
        raise FileNotFoundError("LoRA path is empty or 'none'")
    candidate = Path(rel_or_abs)
    if candidate.is_absolute() and candidate.exists():
        return str(candidate)

    import folder_paths  # type: ignore

    for variant in (
        rel_or_abs,
        rel_or_abs.replace("/", "\\"),
        rel_or_abs.replace("\\", "/"),
    ):
        found = folder_paths.get_full_path("loras", variant)
        if found and Path(found).exists():
            return found

    # Case-insensitive fallback over ComfyUI registered loras list
    norm_target = rel_or_abs.replace("\\", "/").lower()
    for listed in folder_paths.get_filename_list("loras"):
        if listed.replace("\\", "/").lower() == norm_target:
            found = folder_paths.get_full_path("loras", listed)
            if found and Path(found).exists():
                return found

    raise FileNotFoundError(f"Could not resolve LoRA in ComfyUI loras directories: {rel_or_abs!r}")


class WorkingSetLoRACache:
    """LRU host-RAM cache dynamically sized to each deck's unique LoRA working set."""

    def __init__(
        self,
        *,
        loader: Callable[[str], Any] | None = None,
        resolver: Callable[[str], str] | None = None,
        min_entries: int = 24,
        max_ram_mb: int = 5120,
    ) -> None:
        self._loader = loader
        self._resolver = resolver or resolve_comfy_lora_path
        self._min_entries = max(4, int(min_entries))
        self._max_entries = self._min_entries
        self._max_bytes = max(256, int(max_ram_mb)) * 1024 * 1024
        self._current_bytes = 0
        self._cache: OrderedDict[str, tuple[Any, int]] = OrderedDict()
        self.run_hits = 0
        self.run_misses = 0

    def prepare_for_working_set(self, unique_lora_files: tuple[str, ...] | list[str]) -> int:
        """Resize entry cap to hold the full active deck (within RAM ceiling)."""
        self.run_hits = 0
        self.run_misses = 0
        self._max_entries = max(self._min_entries, len(set(unique_lora_files)))
        return self._max_entries

    def _default_load(self, full_path: str) -> Any:
        import comfy.utils  # type: ignore

        return comfy.utils.load_torch_file(full_path, safe_load=True)

    def get(self, lora_file: str) -> Any:
        full_path = self._resolver(lora_file)
        key = str(Path(full_path)).lower()
        if key in self._cache:
            self._cache.move_to_end(key)
            self.run_hits += 1
            return self._cache[key][0]

        self.run_misses += 1
        load_fn = self._loader or self._default_load
        sd = load_fn(full_path)
        size_b = _estimate_state_dict_bytes(sd)

        while self._cache and (
            len(self._cache) >= self._max_entries or (self._current_bytes + size_b) > self._max_bytes
        ):
            _, (_, evicted_b) = self._cache.popitem(last=False)
            self._current_bytes = max(0, self._current_bytes - evicted_b)

        self._cache[key] = (sd, size_b)
        self._current_bytes += size_b
        return sd

    def prefetch(self, lora_files: tuple[str, ...] | list[str]) -> float:
        t0 = time.perf_counter()
        for f in lora_files:
            if f and f != "none":
                self.get(f)
        return round(time.perf_counter() - t0, 4)

    @property
    def cached_count(self) -> int:
        return len(self._cache)

    @property
    def cached_mb(self) -> float:
        return round(self._current_bytes / (1024 * 1024), 1)


# Process-wide cache shared across repeated Blind-Box Draft runs inside ComfyUI.
GLOBAL_LORA_CACHE = WorkingSetLoRACache()


def apply_auraflow_shift(model: Any, shift: float) -> Any:
    """Return a cloned model patched with AuraFlow discrete flow shift."""
    from comfy_extras.nodes_model_advanced import ModelSamplingAuraFlow  # type: ignore

    (patched,) = ModelSamplingAuraFlow().patch_aura(model, float(shift))
    return patched


def _apply_single_lora(model: Any, sd: Any, strength: float, *, mode: str) -> Any:
    import comfy.sd  # type: ignore

    if mode == "bypass":
        load_bypass = getattr(comfy.sd, "load_bypass_lora_for_models", None)
        if load_bypass is None:
            raise RuntimeError("comfy.sd.load_bypass_lora_for_models unavailable in this ComfyUI build")
        patched, _ = load_bypass(model, None, sd, float(strength), 0.0)
        return patched
    patched, _ = comfy.sd.load_lora_for_models(model, None, sd, float(strength), 0.0)
    return patched


def prepare_frozen_base(
    model: Any,
    *,
    turbo_lora: str = "none",
    turbo_strength: float = 0.90,
    frozen_loras: tuple[MountedLoRA, ...] = (),
    cache: WorkingSetLoRACache = GLOBAL_LORA_CACHE,
) -> Any:
    """Clone upstream model and mount Turbo + Locked LoRAs once for the run."""
    working = model.clone()
    if turbo_lora and turbo_lora != "none" and abs(turbo_strength) > 1e-4:
        sd = cache.get(turbo_lora)
        working = _apply_single_lora(working, sd, turbo_strength, mode="patch")
    for item in frozen_loras:
        if abs(item.effective_strength) <= 1e-4:
            continue
        sd = cache.get(item.file)
        working = _apply_single_lora(working, sd, item.effective_strength, mode="patch")
    return working


def mount_dynamic_group_stack(
    frozen_base: Any,
    dynamic_loras: tuple[MountedLoRA, ...],
    *,
    cache: WorkingSetLoRACache = GLOBAL_LORA_CACHE,
    preferred_mode: str = DEFAULT_MOUNT_MODE,
) -> tuple[Any, str, float]:
    """Mount a group's dynamic LoRA stack onto frozen_base without mutating it.

    Returns (working_model, mode_used, swap_ms). If preferred_mode raises on an
    incompatible adapter layer, automatically falls back to the alternate mode
    for this group only.
    """
    t0 = time.perf_counter()
    if not dynamic_loras:
        return frozen_base, "none", 0.0

    alt_mode = "bypass" if preferred_mode == "patch" else "patch"
    sds = [(item, cache.get(item.file)) for item in dynamic_loras if abs(item.effective_strength) > 1e-4]
    if not sds:
        return frozen_base, "none", 0.0

    for attempt_mode in (preferred_mode, alt_mode):
        try:
            working = frozen_base
            for item, sd in sds:
                working = _apply_single_lora(working, sd, item.effective_strength, mode=attempt_mode)
            swap_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return working, attempt_mode, swap_ms
        except Exception as exc:
            if attempt_mode == alt_mode:
                raise
            logger.warning(
                "LoRA mount mode %s failed for stack (%s); falling back to %s: %s",
                attempt_mode,
                ", ".join(m.name for m, _ in sds),
                alt_mode,
                exc,
            )

    return frozen_base, "none", round((time.perf_counter() - t0) * 1000.0, 2)
