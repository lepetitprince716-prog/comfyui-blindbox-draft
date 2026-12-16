"""Multi-role LoRA rack scanner, architecture guard, and weight-budget governor.

Supports two rack sources:
1. curated_json (recommended for audited deployments): consumes an
   explicitly adjudicated JSON catalog so human role/rating verdicts are never
   drifted by raw folder heuristics.
2. folder_autoscan (zero-config path for public community installs): scans a
   LoRA root folder using adjacent .metadata.json sidecars plus zero-weight
   safetensors JSON headers (<0.5 ms/file).

Safety and compatibility invariants enforced:
- rating_filter defaults strictly to "sfw_only".
- Under "sfw_only", rating == "unknown" (including metadata-less files) is
  STRICTLY EXCLUDED (fail-closed).
- Cache fingerprint hashes (relpath, size, mtime_ns) across both .safetensors
  and adjacent .metadata.json files so in-place metadata edits invalidate.
- Block guard rejects LoRAs whose detected block count != expected_blocks.
- Unified multi-role weight budget governor enforces role-priority damping and
  per-role floors across 1, 2, and 3+ active non-Turbo LoRAs.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import threading
from collections import OrderedDict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .schema import LORA_ROLES, LoRAEntry, LoRARack, LoRASlotSpec, MountedLoRA

SKIP_DIRS = frozenset({".lm-pending-delete", "turbo", "tool", "__pycache__", ".git"})

SUBFOLDER_ROLE_MAP = {
    "style": "style",
    "styles": "style",
    "artist": "style",
    "artists": "style",
    "character": "character",
    "characters": "character",
    "char": "character",
    "concept": "concept_action",
    "concepts": "concept_action",
    "pose": "concept_action",
    "poses": "concept_action",
    "action": "concept_action",
    "actions": "concept_action",
    "clothing": "outfit",
    "outfit": "outfit",
    "outfits": "outfit",
    "costume": "outfit",
}

ROLE_DEFAULT_STRENGTH = {
    "style": 0.70,
    "character": 0.80,
    "concept_action": 0.75,
    "outfit": 0.75,
}

# Higher priority = protected more during multi-LoRA proportional damping.
ROLE_DAMP_PRIORITY = {
    ("character", True): 1.00,
    ("style", True): 0.95,
    ("concept_action", True): 0.90,
    ("outfit", True): 0.90,
    ("style", False): 0.80,
    ("concept_action", False): 0.75,
    ("outfit", False): 0.75,
    ("character", False): 0.75,
}

_BLOCK_IDX_RE = re.compile(r"(?:blocks|dit_blocks|transformer_blocks)[._](\d+)[._]")
_STRENGTH_RE = re.compile(r"(?:strength|weight)\s*[:=]?\s*([0-1](?:\.\d+)?)", re.IGNORECASE)
_NSFW_TAG_HINTS = frozenset({"nsfw", "r18", "r-18", "explicit", "hentai", "porn", "nude", "sex", "ntr", "erotic"})

_HEADER_CACHE_MAX_ENTRIES = 4096
_HEADER_CACHE_LOCK = threading.Lock()
_HEADER_CACHE: OrderedDict[tuple[str, int, int], tuple[int | None, str, tuple[str, ...]]] = OrderedDict()


def _clear_header_cache() -> None:
    """Clear the bounded safetensors header cache (intended for test isolation)."""
    with _HEADER_CACHE_LOCK:
        _HEADER_CACHE.clear()


def _inspect_safetensors_header_cached(
    path: Path,
    st_size: int,
    st_mtime_ns: int,
) -> tuple[int | None, str, tuple[str, ...]]:
    """Inspect a safetensors header with bounded LRU caching keyed by (path, size, mtime_ns).

    Only successful parses are cached so transient I/O errors or corrupt files
    are retried once fixed on disk.
    """
    cache_key = (os.fspath(path), st_size, st_mtime_ns)
    with _HEADER_CACHE_LOCK:
        cached = _HEADER_CACHE.get(cache_key)
        if cached is not None:
            _HEADER_CACHE.move_to_end(cache_key)
            return cached

    hdr = inspect_safetensors_header(path)
    value: tuple[int | None, str, tuple[str, ...]] = (
        hdr["blocks"],
        hdr["adapter_family"],
        hdr["header_triggers"],
    )
    with _HEADER_CACHE_LOCK:
        _HEADER_CACHE[cache_key] = value
        _HEADER_CACHE.move_to_end(cache_key)
        while len(_HEADER_CACHE) > _HEADER_CACHE_MAX_ENTRIES:
            _HEADER_CACHE.popitem(last=False)
    return value


def inspect_safetensors_header(path: Path) -> dict[str, Any]:
    """Read ONLY the 8-byte length prefix + JSON header of a .safetensors file."""
    with path.open("rb") as fh:
        prefix = fh.read(8)
        if len(prefix) < 8:
            raise ValueError(f"Truncated safetensors header: {path}")
        header_len = struct.unpack("<Q", prefix)[0]
        if header_len == 0 or header_len > 64 * 1024 * 1024:
            raise ValueError(f"Implausible safetensors header length {header_len}: {path}")
        header = json.loads(fh.read(header_len).decode("utf-8", errors="replace"))

    max_block = -1
    adapter_family = "lora"
    for key in header.keys():
        if key == "__metadata__":
            continue
        lk = key.lower()
        if "lokr_" in lk:
            adapter_family = "lokr"
        elif "hada_" in lk or "loha_" in lk:
            adapter_family = "loha"
        elif "oft_" in lk:
            adapter_family = "oft"
        elif "boft_" in lk:
            adapter_family = "boft"
        m = _BLOCK_IDX_RE.search(key)
        if m:
            idx = int(m.group(1))
            if idx > max_block:
                max_block = idx

    meta = header.get("__metadata__") if isinstance(header.get("__metadata__"), dict) else {}
    header_triggers: list[str] = []
    for k in ("modelspec.trigger_word", "trigger_word", "ss_trigger_word"):
        val = meta.get(k)
        if isinstance(val, str) and val.strip():
            header_triggers.append(val.strip())

    blocks = (max_block + 1) if max_block >= 0 else None
    return {
        "blocks": blocks,
        "adapter_family": adapter_family,
        "header_triggers": tuple(header_triggers),
    }


def _parse_metadata_json(meta_path: Path) -> dict[str, Any] | None:
    if not meta_path.exists():
        return None
    try:
        return json.loads(meta_path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return None


def _extract_triggers(meta: dict[str, Any] | None, header_triggers: tuple[str, ...]) -> tuple[str, ...]:
    raw: list[str] = []
    if meta:
        for src in (
            meta.get("trainedWords"),
            (meta.get("civitai") or {}).get("trainedWords") if isinstance(meta.get("civitai"), dict) else None,
            meta.get("triggers"),
        ):
            if isinstance(src, list):
                for item in src:
                    if isinstance(item, str) and item.strip():
                        raw.append(item.strip())
    if not raw:
        raw.extend(header_triggers)
    # Deduplicate preserving order
    seen: set[str] = set()
    out: list[str] = []
    for item in raw:
        k = item.lower()
        if k not in seen:
            seen.add(k)
            out.append(item)
    return tuple(out)


def _extract_rating(meta: dict[str, Any] | None, explicit_rating: str | None = None) -> str:
    if explicit_rating:
        r = explicit_rating.strip().lower()
        if r in ("sfw", "nsfw"):
            return r
        return "unknown"
    if not meta:
        return "unknown"
    civitai = meta.get("civitai") if isinstance(meta.get("civitai"), dict) else {}
    model_info = civitai.get("model") if isinstance(civitai.get("model"), dict) else {}
    tags = {str(t).strip().lower() for t in (meta.get("tags") or []) if isinstance(t, str)}
    if tags & _NSFW_TAG_HINTS:
        return "nsfw"
    if model_info.get("nsfw") is True:
        return "nsfw"
    nsfw_level = meta.get("preview_nsfw_level")
    if nsfw_level is None:
        nsfw_level = civitai.get("nsfwLevel")
    if isinstance(nsfw_level, (int, float)):
        # Civitai bitmask: 1=PG, 2=PG13; >=4 includes R/X/XXX
        if nsfw_level <= 2:
            return "sfw"
        return "nsfw"
    if model_info.get("nsfw") is False:
        return "sfw"
    return "unknown"


def _infer_role(rel_parts: tuple[str, ...], meta: dict[str, Any] | None, explicit_role: str | None = None) -> str:
    if explicit_role:
        r = explicit_role.strip().lower()
        if r in LORA_ROLES:
            return r
        if r in SUBFOLDER_ROLE_MAP:
            return SUBFOLDER_ROLE_MAP[r]
    for part in rel_parts[:-1]:
        mapped = SUBFOLDER_ROLE_MAP.get(part.lower())
        if mapped:
            return mapped
    if meta:
        tags = {str(t).strip().lower() for t in (meta.get("tags") or []) if isinstance(t, str)}
        for tag in ("style", "character", "concept", "pose", "poses", "action", "clothing", "outfit"):
            if tag in tags:
                return SUBFOLDER_ROLE_MAP[tag]
    return "unclassified"


def _extract_strength(meta: dict[str, Any] | None, role: str, explicit_strength: float | None = None) -> float:
    if isinstance(explicit_strength, (int, float)) and 0.05 <= explicit_strength <= 1.5:
        return round(float(explicit_strength), 3)
    if meta:
        tips = meta.get("usage_tips")
        if isinstance(tips, str):
            try:
                parsed = json.loads(tips)
                if isinstance(parsed, dict) and isinstance(parsed.get("strength"), (int, float)):
                    val = float(parsed["strength"])
                    if 0.05 <= val <= 1.5:
                        return round(val, 3)
            except Exception:
                m = _STRENGTH_RE.search(tips)
                if m:
                    val = float(m.group(1))
                    if 0.05 <= val <= 1.5:
                        return round(val, 3)
    return ROLE_DEFAULT_STRENGTH.get(role, 0.75)


def _matches_filters(entry: LoRAEntry, include_terms: tuple[str, ...], exclude_terms: tuple[str, ...]) -> bool:
    hay = f"{entry.name} {entry.file} {' '.join(entry.triggers)}".lower()
    if include_terms and not any(t in hay for t in include_terms):
        return False
    if exclude_terms and any(t in hay for t in exclude_terms):
        return False
    return True


def _build_rack_from_entries(
    entries: list[LoRAEntry],
    *,
    source: str,
    rating_filter: str,
    expected_blocks: int,
    role_specs: dict[str, LoRASlotSpec],
    include_filter: str = "",
    exclude_filter: str = "",
    fingerprint: str = "",
) -> LoRARack:
    if rating_filter not in ("sfw_only", "all"):
        raise ValueError(f"Invalid rating_filter: {rating_filter!r}")

    inc = tuple(t.strip().lower() for t in include_filter.split(",") if t.strip())
    exc = tuple(t.strip().lower() for t in exclude_filter.split(",") if t.strip())

    pools: dict[str, list[LoRAEntry]] = {r: [] for r in LORA_ROLES}
    stats = {
        "total_seen": len(entries),
        "excluded_flag": 0,
        "excluded_unclassified": 0,
        "excluded_unknown_rating": 0,
        "excluded_nsfw": 0,
        "excluded_unknown_blocks": 0,
        "excluded_block_mismatch": 0,
        "excluded_text_filter": 0,
        "accepted": 0,
    }

    for entry in entries:
        if entry.exclude:
            stats["excluded_flag"] += 1
            continue
        if entry.role not in LORA_ROLES:
            stats["excluded_unclassified"] += 1
            continue
        if rating_filter == "sfw_only":
            if entry.rating == "nsfw":
                stats["excluded_nsfw"] += 1
                continue
            if entry.rating != "sfw":
                # Fail-closed: unknown / metadata-less entries never leak into SFW boxes.
                stats["excluded_unknown_rating"] += 1
                continue
        if expected_blocks > 0:
            if entry.blocks is None:
                # Fail-closed: undetected/missing block metadata never bypasses architecture guard.
                stats["excluded_unknown_blocks"] += 1
                continue
            if entry.blocks != expected_blocks:
                stats["excluded_block_mismatch"] += 1
                continue
        if not _matches_filters(entry, inc, exc):
            stats["excluded_text_filter"] += 1
            continue
        pools[entry.role].append(entry)
        stats["accepted"] += 1

    # Deterministic ordering across runs + hard post-guard invariant
    frozen_pools = {r: tuple(sorted(v, key=lambda e: e.file.lower())) for r, v in pools.items()}
    if expected_blocks > 0:
        for pool in frozen_pools.values():
            for ent in pool:
                if ent.blocks != expected_blocks:
                    raise AssertionError(
                        f"Post-guard block invariant violated for {ent.file!r}: {ent.blocks} != {expected_blocks}"
                    )
    norm_specs = {r: role_specs.get(r, LoRASlotSpec()) for r in LORA_ROLES}
    return LoRARack(
        source=source,
        rating_filter=rating_filter,
        expected_blocks=expected_blocks,
        role_specs=norm_specs,
        pools=frozen_pools,
        exclusion_stats=stats,
        fingerprint=fingerprint,
    )


def _resolve_existing_lora_targets(
    loras_root: Path | list[Path] | tuple[Path, ...],
    subfolder: str,
) -> list[tuple[Path, Path]]:
    roots = [loras_root] if isinstance(loras_root, Path) else list(loras_root)
    return [
        (r, (r / subfolder if subfolder else r))
        for r in roots
        if (r / subfolder if subfolder else r).exists()
    ]


def _iter_lora_folder_stat_entries(
    existing_targets: list[tuple[Path, Path]],
) -> Iterator[tuple[Path, Path, tuple[str, ...], os.stat_result, Path, os.stat_result | None]]:
    seen_rel: set[str] = set()
    for root_dir, target_dir in existing_targets:
        for sf_path in sorted(target_dir.rglob("*.safetensors")):
            rel_from_root = sf_path.relative_to(root_dir)
            rel_key = rel_from_root.as_posix().lower()
            if rel_key in seen_rel:
                continue
            rel_parts = rel_from_root.parts
            if any(p.lower() in SKIP_DIRS for p in rel_parts[:-1]):
                continue
            try:
                sf_stat = sf_path.stat()
            except FileNotFoundError:
                continue
            seen_rel.add(rel_key)

            meta_path = sf_path.with_suffix(".metadata.json")
            try:
                m_stat: os.stat_result | None = meta_path.stat()
            except FileNotFoundError:
                m_stat = None

            yield sf_path, rel_from_root, rel_parts, sf_stat, meta_path, m_stat


def _update_lora_file_hash(
    hasher: Any,
    rel_from_root: Path,
    sf_stat: os.stat_result,
    meta_path: Path,
    m_stat: os.stat_result | None,
) -> None:
    hasher.update(f"{rel_from_root.as_posix()}|{sf_stat.st_size}|{sf_stat.st_mtime_ns}\n".encode("utf-8"))
    if m_stat is not None:
        hasher.update(f"{meta_path.name}|{m_stat.st_size}|{m_stat.st_mtime_ns}\n".encode("utf-8"))


def fingerprint_lora_folder(
    loras_root: Path | list[Path] | tuple[Path, ...],
    *,
    subfolder: str = "Anima",
    rating_filter: str = "sfw_only",
    expected_blocks: int = 28,
    include_filter: str = "",
    exclude_filter: str = "",
) -> str:
    """Compute a stat-only 16-char SHA-256 fingerprint matching scan_lora_folder().fingerprint.

    Opens zero .safetensors or .metadata.json files and performs zero json.loads calls.
    """
    existing_targets = _resolve_existing_lora_targets(loras_root, subfolder)
    if not existing_targets:
        return "missing"

    hasher = hashlib.sha256()
    for _sf_path, rel_from_root, _rel_parts, sf_stat, meta_path, m_stat in _iter_lora_folder_stat_entries(
        existing_targets
    ):
        _update_lora_file_hash(hasher, rel_from_root, sf_stat, meta_path, m_stat)

    hasher.update(f"{rating_filter}|{expected_blocks}|{include_filter}|{exclude_filter}".encode("utf-8"))
    return hasher.hexdigest()[:16]


def scan_lora_folder(
    loras_root: Path | list[Path] | tuple[Path, ...],
    *,
    subfolder: str = "Anima",
    rating_filter: str = "sfw_only",
    expected_blocks: int = 28,
    role_specs: dict[str, LoRASlotSpec] | None = None,
    include_filter: str = "",
    exclude_filter: str = "",
    inspect_headers: bool = True,
) -> LoRARack:
    """Zero-weight scan of one or more ComfyUI loras/ roots with full mtime digest."""
    existing_targets = _resolve_existing_lora_targets(loras_root, subfolder)
    if not existing_targets:
        return _build_rack_from_entries(
            [],
            source="folder_autoscan",
            rating_filter=rating_filter,
            expected_blocks=expected_blocks,
            role_specs=role_specs or {},
            include_filter=include_filter,
            exclude_filter=exclude_filter,
            fingerprint="missing",
        )

    hasher = hashlib.sha256()
    entries: list[LoRAEntry] = []

    for sf_path, rel_from_root, rel_parts, sf_stat, meta_path, m_stat in _iter_lora_folder_stat_entries(
        existing_targets
    ):
        _update_lora_file_hash(hasher, rel_from_root, sf_stat, meta_path, m_stat)
        meta = _parse_metadata_json(meta_path) if m_stat is not None else None

        blocks: int | None = None
        adapter_family = "lora"
        header_triggers: tuple[str, ...] = ()
        if inspect_headers:
            try:
                blocks, adapter_family, header_triggers = _inspect_safetensors_header_cached(
                    sf_path, sf_stat.st_size, sf_stat.st_mtime_ns
                )
            except Exception:
                # Corrupt or unreadable safetensors header -> exclude safely
                continue

        role = _infer_role(rel_parts, meta)
        rating = _extract_rating(meta)
        triggers = _extract_triggers(meta, header_triggers)
        strength = _extract_strength(meta, role)
        name = (meta.get("model_name") if meta else None) or sf_path.stem
        entries.append(
            LoRAEntry(
                file=str(rel_from_root).replace("/", "\\"),
                name=str(name),
                role=role,
                triggers=triggers,
                strength_default=strength,
                rating=rating,
                blocks=blocks,
                adapter_family=adapter_family,
                favorite=bool(meta.get("favorite")) if meta else False,
                exclude=bool(meta.get("exclude")) if meta else False,
                has_metadata=meta is not None,
            )
        )

    hasher.update(f"{rating_filter}|{expected_blocks}|{include_filter}|{exclude_filter}".encode("utf-8"))
    return _build_rack_from_entries(
        entries,
        source="folder_autoscan",
        rating_filter=rating_filter,
        expected_blocks=expected_blocks,
        role_specs=role_specs or {},
        include_filter=include_filter,
        exclude_filter=exclude_filter,
        fingerprint=hasher.hexdigest()[:16],
    )


def _load_curated_json_source(
    json_path_or_payload: Path | str | list[dict[str, Any]] | dict[str, Any],
    hasher: Any,
) -> Any:
    if isinstance(json_path_or_payload, Path):
        st = json_path_or_payload.stat()
        hasher.update(f"{json_path_or_payload.as_posix()}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8"))
        return json.loads(json_path_or_payload.read_text(encoding="utf-8"))
    if isinstance(json_path_or_payload, str):
        p = Path(json_path_or_payload)
        if p.exists():
            st = p.stat()
            hasher.update(f"{p.as_posix()}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8"))
            return json.loads(p.read_text(encoding="utf-8"))
        hasher.update(json_path_or_payload.encode("utf-8"))
        return json.loads(json_path_or_payload)
    hasher.update(json.dumps(json_path_or_payload, sort_keys=True).encode("utf-8"))
    return json_path_or_payload


def fingerprint_curated_rack_json(
    json_path_or_payload: Path | str | list[dict[str, Any]] | dict[str, Any],
    *,
    base_model_filter: str = "anima",
    rating_filter: str = "sfw_only",
    expected_blocks: int = 28,
    include_filter: str = "",
    exclude_filter: str = "",
    loras_root: Path | list[Path] | tuple[Path, ...] | None = None,
) -> str:
    """Compute a stat-only 16-char SHA-256 fingerprint for a curated rack JSON.

    Probes candidate .safetensors files on disk using stat() only; never opens
    any .safetensors file.
    """
    hasher = hashlib.sha256()
    raw_obj = _load_curated_json_source(json_path_or_payload, hasher)
    rows = raw_obj.get("loras", []) if isinstance(raw_obj, dict) else raw_obj
    roots = (
        ([loras_root] if isinstance(loras_root, Path) else list(loras_root))
        if loras_root is not None
        else None
    )

    for row in rows:
        if not isinstance(row, dict):
            continue
        base_str = str(row.get("base_model") or row.get("arch") or "").lower()
        if base_model_filter and base_model_filter.lower() not in base_str:
            continue
        file_rel = str(row.get("file") or "").strip()
        if not file_rel:
            continue
        rel_parts = tuple(file_rel.replace("\\", "/").split("/"))
        if any(p.lower() in SKIP_DIRS for p in rel_parts[:-1]):
            continue

        if roots is not None:
            found_stat: os.stat_result | None = None
            for root_dir in roots:
                probe = root_dir / Path(*rel_parts)
                try:
                    found_stat = probe.stat()
                    break
                except FileNotFoundError:
                    continue
            if found_stat is not None:
                hasher.update(f"{file_rel}|{found_stat.st_size}|{found_stat.st_mtime_ns}\n".encode("utf-8"))
            else:
                hasher.update(f"{file_rel}|missing\n".encode("utf-8"))
        else:
            declared_blocks = row.get("blocks")
            blocks = int(declared_blocks) if declared_blocks is not None else None
            adapter_family = str(row.get("adapter_family") or "lora")
            hasher.update(f"{file_rel}|no_root|{blocks}|{adapter_family}\n".encode("utf-8"))

    hasher.update(f"{rating_filter}|{expected_blocks}|{include_filter}|{exclude_filter}".encode("utf-8"))
    return hasher.hexdigest()[:16]


def load_curated_rack_json(
    json_path_or_payload: Path | str | list[dict[str, Any]] | dict[str, Any],
    *,
    base_model_filter: str = "anima",
    rating_filter: str = "sfw_only",
    expected_blocks: int = 28,
    role_specs: dict[str, LoRASlotSpec] | None = None,
    include_filter: str = "",
    exclude_filter: str = "",
    loras_root: Path | list[Path] | tuple[Path, ...] | None = None,
) -> LoRARack:
    """Load an adjudicated LoRA catalog JSON (e.g. a curated rack or index JSON).

    When a row omits 'blocks' and loras_root is supplied, falls back to zero-weight
    safetensors header inspection so the 28-block guard stays fail-closed on disk.
    """
    hasher = hashlib.sha256()
    raw_obj = _load_curated_json_source(json_path_or_payload, hasher)

    rows = raw_obj.get("loras", []) if isinstance(raw_obj, dict) else raw_obj
    roots = (
        ([loras_root] if isinstance(loras_root, Path) else list(loras_root))
        if loras_root is not None
        else None
    )
    entries: list[LoRAEntry] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        base_str = str(row.get("base_model") or row.get("arch") or "").lower()
        if base_model_filter and base_model_filter.lower() not in base_str:
            continue
        file_rel = str(row.get("file") or "").strip()
        if not file_rel:
            continue
        rel_parts = tuple(file_rel.replace("\\", "/").split("/"))
        if any(p.lower() in SKIP_DIRS for p in rel_parts[:-1]):
            continue
        explicit_role = row.get("role") or row.get("category")
        if isinstance(explicit_role, str) and explicit_role.lower() in ("root", "anima", "anime"):
            explicit_role = None
        role = _infer_role(rel_parts, row, explicit_role=explicit_role)
        rating = _extract_rating(row, explicit_rating=row.get("content_rating") or row.get("rating"))
        triggers = _extract_triggers(row, ())
        strength = _extract_strength(row, role, explicit_strength=row.get("strength_default"))
        declared_blocks = row.get("blocks")
        adapter_family = str(row.get("adapter_family") or "lora")
        blocks: int | None
        if roots is not None:
            # Authoritative on-disk verification across ALL configured ComfyUI loras roots
            # (handles extra_model_paths.yaml multi-drive setups seamlessly).
            cand: Path | None = None
            st: os.stat_result | None = None
            for root_dir in roots:
                probe = root_dir / Path(*rel_parts)
                try:
                    st = probe.stat()
                    cand = probe
                    break
                except FileNotFoundError:
                    continue
            try:
                if cand is None or st is None:
                    raise FileNotFoundError(file_rel)
                blocks, adapter_family, _header_triggers = _inspect_safetensors_header_cached(
                    cand, st.st_size, st.st_mtime_ns
                )
                hasher.update(
                    f"{file_rel}|{st.st_size}|{st.st_mtime_ns}|{blocks}|{adapter_family}\n".encode("utf-8")
                )
            except Exception:
                blocks = None
                hasher.update(f"{file_rel}|missing_or_unreadable\n".encode("utf-8"))
        else:
            blocks = int(declared_blocks) if declared_blocks is not None else None
            hasher.update(f"{file_rel}|no_root|{blocks}|{adapter_family}\n".encode("utf-8"))
        entries.append(
            LoRAEntry(
                file=file_rel,
                name=str(row.get("name") or Path(file_rel).stem),
                role=role,
                triggers=triggers,
                strength_default=strength,
                rating=rating,
                blocks=blocks,
                adapter_family=adapter_family,
                finish_family=row.get("finish_family"),
                favorite=bool(row.get("favorite", False)),
                exclude=bool(row.get("exclude", False)),
                has_metadata=bool(row.get("has_meta", True)),
            )
        )

    hasher.update(f"{rating_filter}|{expected_blocks}|{include_filter}|{exclude_filter}".encode("utf-8"))
    return _build_rack_from_entries(
        entries,
        source="curated_json",
        rating_filter=rating_filter,
        expected_blocks=expected_blocks,
        role_specs=role_specs or {},
        include_filter=include_filter,
        exclude_filter=exclude_filter,
        fingerprint=hasher.hexdigest()[:16],
    )


def normalize_lora_stack(loras: list[MountedLoRA]) -> tuple[tuple[MountedLoRA, ...], tuple[str, ...]]:
    """Apply unified multi-role weight budget damping.

    - Excludes Turbo (handled separately at calibrated 0.90).
    - Pre-caps dual-style hybrids so combined style strength <= 1.05.
    - Caps combined non-Turbo strength at: 1 LoRA <= 1.00, 2 LoRAs <= 1.55,
      3+ LoRAs <= 1.85.
    - Protects higher-priority roles (locked character > locked style >
      locked concept/outfit > auto style > auto concept/outfit/character)
      and preserves per-role floors (locked character >= 0.60, style >= 0.45).
    """
    if not loras:
        return (), ()

    warnings: list[str] = []
    # Deduplicate identical files keeping the locked / higher-strength instance.
    dedup: dict[str, MountedLoRA] = {}
    for item in loras:
        k = item.file.lower()
        if k not in dedup or (item.locked and not dedup[k].locked):
            dedup[k] = item
    working = [
        {
            "item": m,
            "val": max(0.05, float(m.raw_strength)),
        }
        for m in dedup.values()
    ]

    # Step 1: Dual-style hybrid pre-cap <= 1.05
    style_rows = [r for r in working if r["item"].role == "style"]
    if len(style_rows) >= 2:
        style_sum = sum(r["val"] for r in style_rows)
        if style_sum > 1.05:
            scale = 1.05 / style_sum
            for r in style_rows:
                r["val"] *= scale

    # Step 2: Total non-Turbo cap by active LoRA count
    n = len(working)
    cap = 1.00 if n == 1 else (1.55 if n == 2 else 1.85)
    total = sum(r["val"] for r in working)

    if total > cap:
        # Per-role minimum floors split proportionally across files in that role
        floors = [0.10] * n
        char_locked_idx = [i for i, r in enumerate(working) if r["item"].role == "character" and r["item"].locked]
        if char_locked_idx:
            per = 0.60 / len(char_locked_idx)
            for i in char_locked_idx:
                floors[i] = min(working[i]["val"], per)
        style_idx = [i for i, r in enumerate(working) if r["item"].role == "style"]
        if style_idx:
            per = 0.45 / len(style_idx)
            for i in style_idx:
                floors[i] = min(working[i]["val"], per)

        floor_sum = sum(floors)
        if floor_sum > cap:
            warnings.append(
                f"Locked/role floors ({floor_sum:.2f}) exceed stack cap ({cap:.2f}); honoring floors."
            )
            for i, r in enumerate(working):
                r["val"] = max(floors[i], min(r["val"], floors[i]))
        else:
            # Reduce excess preferentially from lower-priority roles
            excess = total - cap
            for _ in range(8):
                if excess <= 1e-4:
                    break
                slack = [max(0.0, working[i]["val"] - floors[i]) for i in range(n)]
                if sum(slack) <= 1e-6:
                    break
                # Inverse priority weights: lower priority sheds more weight
                shed_w = []
                for i in range(n):
                    prio = ROLE_DAMP_PRIORITY.get((working[i]["item"].role, working[i]["item"].locked), 0.75)
                    shed_w.append(slack[i] * (1.25 - prio))
                denom = sum(shed_w)
                if denom <= 1e-9:
                    break
                taken = 0.0
                for i in range(n):
                    delta = min(slack[i], excess * (shed_w[i] / denom))
                    working[i]["val"] -= delta
                    taken += delta
                excess -= taken

    out = tuple(
        MountedLoRA(
            file=r["item"].file,
            name=r["item"].name,
            role=r["item"].role,
            raw_strength=round(float(r["item"].raw_strength), 3),
            effective_strength=round(float(r["val"]), 3),
            locked=r["item"].locked,
            triggers=r["item"].triggers,
        )
        for r in working
    )
    return out, tuple(warnings)
