"""Unit tests for LoRA rack scanning, fail-closed SFW gating, block guard, and weight budget."""

from __future__ import annotations

import json
import os
import struct
import sys
import time
from pathlib import Path

import pytest

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from blindbox_core import (
    LoRASlotSpec,
    MountedLoRA,
    fingerprint_curated_rack_json,
    fingerprint_lora_folder,
    inspect_safetensors_header,
    load_curated_rack_json,
    normalize_lora_stack,
    scan_lora_folder,
)
from blindbox_core import lora_scanner as lora_scanner_mod


def _write_fake_safetensors(path: Path, header: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def test_header_block_detection_and_adapter_family(tmp_path: Path):
    sf28 = tmp_path / "m28.safetensors"
    _write_fake_safetensors(
        sf28,
        {
            "lora_unet_blocks_0_attn_q.lora_down.weight": {"dtype": "BF16", "shape": [16, 2048], "data_offsets": [0, 0]},
            "lora_unet_blocks_27_attn_o.lora_up.weight": {"dtype": "BF16", "shape": [2048, 16], "data_offsets": [0, 0]},
            "__metadata__": {"modelspec.trigger_word": "@test28"},
        },
    )
    info28 = inspect_safetensors_header(sf28)
    assert info28["blocks"] == 28
    assert info28["adapter_family"] == "lora"
    assert info28["header_triggers"] == ("@test28",)

    sf40 = tmp_path / "m40.safetensors"
    _write_fake_safetensors(
        sf40,
        {
            "diffusion_model.blocks.39.mlp.lokr_w1": {"dtype": "BF16", "shape": [16, 16], "data_offsets": [0, 0]},
        },
    )
    info40 = inspect_safetensors_header(sf40)
    assert info40["blocks"] == 40
    assert info40["adapter_family"] == "lokr"


def test_fail_closed_sfw_and_inplace_metadata_invalidation(tmp_path: Path):
    style_dir = tmp_path / "Anima" / "style"
    hdr28 = {"lora_unet_blocks_27_q.lora_up.weight": {"dtype": "BF16", "shape": [1, 1], "data_offsets": [0, 0]}}
    hdr40 = {"lora_unet_blocks_39_q.lora_up.weight": {"dtype": "BF16", "shape": [1, 1], "data_offsets": [0, 0]}}

    # 1. Valid SFW 28-block
    _write_fake_safetensors(style_dir / "good_sfw.safetensors", hdr28)
    meta_good = style_dir / "good_sfw.metadata.json"
    meta_good.write_text(
        json.dumps({"model_name": "Good SFW", "preview_nsfw_level": 1, "trainedWords": ["@goodstyle"]}),
        encoding="utf-8",
    )

    # 2. Metadata-less (unknown rating -> MUST be excluded under sfw_only)
    _write_fake_safetensors(style_dir / "unknown_nometa.safetensors", hdr28)

    # 3. Explicit NSFW flagged
    _write_fake_safetensors(style_dir / "explicit_item.safetensors", hdr28)
    (style_dir / "explicit_item.metadata.json").write_text(
        json.dumps({"model_name": "Explicit", "preview_nsfw_level": 8, "civitai": {"model": {"nsfw": True}}}),
        encoding="utf-8",
    )

    # 4. 40-block mismatch (must be excluded by expected_blocks=28)
    _write_fake_safetensors(style_dir / "wrong_40blk.safetensors", hdr40)
    (style_dir / "wrong_40blk.metadata.json").write_text(
        json.dumps({"model_name": "Wrong40", "preview_nsfw_level": 1}),
        encoding="utf-8",
    )

    rack1 = scan_lora_folder(tmp_path, subfolder="Anima", rating_filter="sfw_only", expected_blocks=28)
    assert [e.name for e in rack1.pools["style"]] == ["Good SFW"]
    assert rack1.exclusion_stats["excluded_unknown_rating"] == 1
    assert rack1.exclusion_stats["excluded_nsfw"] == 1
    assert rack1.exclusion_stats["excluded_block_mismatch"] == 1

    # Edit metadata.json IN PLACE (does not change directory mtime) -> fingerprint MUST change
    time.sleep(0.02)
    meta_good.write_text(
        json.dumps({"model_name": "Good SFW Updated", "preview_nsfw_level": 1, "trainedWords": ["@goodstyle_v2"]}),
        encoding="utf-8",
    )
    os.utime(meta_good, None)
    rack2 = scan_lora_folder(tmp_path, subfolder="Anima", rating_filter="sfw_only", expected_blocks=28)
    assert rack2.fingerprint != rack1.fingerprint
    assert rack2.pools["style"][0].triggers == ("@goodstyle_v2",)


def test_weight_budget_governor_caps_and_floors():
    # Dual style + locked character + concept -> raw sum = 0.8 + 0.8 + 0.8 + 0.75 = 3.15
    raw = [
        MountedLoRA("char.safetensors", "Char", "character", 0.80, 0.80, locked=True),
        MountedLoRA("st1.safetensors", "St1", "style", 0.80, 0.80, locked=False),
        MountedLoRA("st2.safetensors", "St2", "style", 0.80, 0.80, locked=False),
        MountedLoRA("con.safetensors", "Con", "concept_action", 0.75, 0.75, locked=False),
    ]
    norm, warns = normalize_lora_stack(raw)
    assert warns == ()
    by_name = {m.name: m.effective_strength for m in norm}
    total = sum(by_name.values())
    assert total <= 1.86
    # Locked character floor preserved (>= 0.60) and protected higher than auto concept
    assert by_name["Char"] >= 0.60
    assert by_name["St1"] + by_name["St2"] >= 0.44
    assert by_name["St1"] + by_name["St2"] <= 1.06


def test_fail_closed_unknown_blocks_and_curated_header_fallback(tmp_path: Path):
    """Regression: blocks=None must be rejected under expected_blocks=28;
    when loras_root is supplied, curated rows fall back to safetensors header inspection."""
    st_dir = tmp_path / "Anima" / "style"
    st_dir.mkdir(parents=True)
    _write_fake_safetensors(
        st_dir / "valid_28.safetensors",
        {"lora_unet_blocks_27_attn_o.lora_up.weight": {"dtype": "BF16", "shape": [16, 16], "data_offsets": [0, 0]}},
    )
    _write_fake_safetensors(
        st_dir / "wrong_40.safetensors",
        {"lora_unet_blocks_39_attn_o.lora_up.weight": {"dtype": "BF16", "shape": [16, 16], "data_offsets": [0, 0]}},
    )

    curated_payload = {
        "loras": [
            {
                "file": "Anima\\style\\valid_28.safetensors",
                "name": "Valid 28",
                "base_model": "Anima",
                "role": "style",
                "content_rating": "sfw",
            },
            {
                "file": "Anima\\style\\wrong_40.safetensors",
                "name": "Wrong 40",
                "base_model": "Anima",
                "role": "style",
                "content_rating": "sfw",
            },
            {
                "file": "Anima\\style\\missing_file.safetensors",
                "name": "Missing",
                "base_model": "Anima",
                "role": "style",
                "content_rating": "sfw",
            },
        ]
    }

    # Without loras_root, all rows have blocks=None -> strictly excluded under expected_blocks=28
    rack_no_root = load_curated_rack_json(
        curated_payload,
        rating_filter="sfw_only",
        expected_blocks=28,
        role_specs={"style": LoRASlotSpec(mode="blindbox_auto")},
    )
    assert len(rack_no_root.pools["style"]) == 0
    assert rack_no_root.exclusion_stats["excluded_unknown_blocks"] == 3

    # With loras_root, headers are read: 28-block accepted, 40-block rejected, missing file rejected
    rack_with_root = load_curated_rack_json(
        curated_payload,
        rating_filter="sfw_only",
        expected_blocks=28,
        role_specs={"style": LoRASlotSpec(mode="blindbox_auto")},
        loras_root=tmp_path,
    )
    assert [e.name for e in rack_with_root.pools["style"]] == ["Valid 28"]
    assert rack_with_root.pools["style"][0].blocks == 28
    assert rack_with_root.exclusion_stats["excluded_block_mismatch"] == 1
    assert rack_with_root.exclusion_stats["excluded_unknown_blocks"] == 1
    assert rack_with_root.fingerprint != rack_no_root.fingerprint

    # Multi-root loras_root resolution (e.g. ComfyUI extra_model_paths with empty D: + populated E:)
    empty_root = tmp_path / "empty_loras"
    empty_root.mkdir()
    rack_multi = load_curated_rack_json(
        curated_payload,
        rating_filter="sfw_only",
        expected_blocks=28,
        role_specs={"style": LoRASlotSpec(mode="blindbox_auto")},
        loras_root=[empty_root, tmp_path],
    )
    assert [e.name for e in rack_multi.pools["style"]] == ["Valid 28"]

    # Overwriting valid_28.safetensors in place with a 40-block header MUST change fingerprint & exclude it
    _write_fake_safetensors(
        st_dir / "valid_28.safetensors",
        {"lora_unet_blocks_39_attn_o.lora_up.weight": {"dtype": "BF16", "shape": [16, 16], "data_offsets": [0, 0]}},
    )
    future_t = time.time() + 120
    os.utime(st_dir / "valid_28.safetensors", (future_t, future_t))
    rack_after_rewrite = load_curated_rack_json(
        curated_payload,
        rating_filter="sfw_only",
        expected_blocks=28,
        role_specs={"style": LoRASlotSpec(mode="blindbox_auto")},
        loras_root=tmp_path,
    )
    assert len(rack_after_rewrite.pools["style"]) == 0
    assert rack_after_rewrite.fingerprint != rack_with_root.fingerprint
    assert rack_after_rewrite.fingerprint != rack_no_root.fingerprint


def test_exporter_to_consumer_roundtrip_invariant(tmp_path: Path):
    """Hard constraint: every entry exported with --loras-root must be accepted by consumer with 0 unknown blocks."""
    from scripts.export_curated_rack import export_curated_sfw_anima_rack

    st_dir = tmp_path / "Anima" / "style"
    st_dir.mkdir(parents=True)
    _write_fake_safetensors(
        st_dir / "ok_28.safetensors",
        {"lora_unet_blocks_27_attn_o.lora_up.weight": {"dtype": "BF16", "shape": [16, 16], "data_offsets": [0, 0]}},
    )
    _write_fake_safetensors(
        st_dir / "bad_40.safetensors",
        {"lora_unet_blocks_39_attn_o.lora_up.weight": {"dtype": "BF16", "shape": [16, 16], "data_offsets": [0, 0]}},
    )
    src_idx = tmp_path / "src_index.json"
    src_idx.write_text(
        json.dumps(
            [
                {"file": "Anima\\style\\ok_28.safetensors", "base_model": "Anima", "category": "style", "content_rating": "sfw"},
                {"file": "Anima\\style\\bad_40.safetensors", "base_model": "Anima", "category": "style", "content_rating": "sfw"},
                {"file": "Anima\\style\\nsfw_28.safetensors", "base_model": "Anima", "category": "style", "content_rating": "nsfw"},
            ]
        ),
        encoding="utf-8",
    )
    out_rack = tmp_path / "exported_rack.json"
    summary = export_curated_sfw_anima_rack(src_idx, out_rack, loras_root=tmp_path, expected_blocks=28)
    assert summary["exported"] == 1
    assert summary["skipped"]["block_mismatch"] == 1
    assert summary["skipped"]["non_sfw"] == 1

    rack = load_curated_rack_json(out_rack, rating_filter="sfw_only", expected_blocks=28, loras_root=tmp_path)
    assert rack.exclusion_stats["accepted"] == summary["exported"]
    assert rack.exclusion_stats["excluded_unknown_blocks"] == 0
    for pool in rack.pools.values():
        for ent in pool:
            sf = tmp_path.joinpath(*ent.file.replace("\\", "/").split("/"))
            assert sf.exists()
            assert inspect_safetensors_header(sf)["blocks"] == ent.blocks

    # Even when exported JSON declares blocks=28, overwriting ok_28.safetensors on disk
    # with a 40-block file MUST invalidate fingerprint and reject the mutated file!
    _write_fake_safetensors(
        st_dir / "ok_28.safetensors",
        {"lora_unet_blocks_39_attn_o.lora_up.weight": {"dtype": "BF16", "shape": [16, 16], "data_offsets": [0, 0]}},
    )
    future_t = time.time() + 180
    os.utime(st_dir / "ok_28.safetensors", (future_t, future_t))
    rack_mut = load_curated_rack_json(out_rack, rating_filter="sfw_only", expected_blocks=28, loras_root=tmp_path)
    assert rack_mut.fingerprint != rack.fingerprint
    assert rack_mut.pools["style"] == ()
    assert rack_mut.exclusion_stats["excluded_block_mismatch"] == 1


def test_curated_index_fail_closed_without_blocks_and_sfw_filter(tmp_path: Path):
    """Rows without block counts fail closed under expected_blocks=28, and SFW filtering rejects non-SFW rows."""
    rows = [
        {"file": f"Anima\\style\\style_{i:02d}.safetensors", "base_model": "Anima", "category": "style", "content_rating": "sfw"}
        for i in range(24)
    ] + [
        {"file": "Anima\\style\\mature_01.safetensors", "base_model": "Anima", "category": "style", "content_rating": "nsfw"},
        {"file": "Anima\\style\\unrated_01.safetensors", "base_model": "Anima", "category": "style", "content_rating": "unknown"},
    ]
    idx_path = tmp_path / "catalog_index.json"
    idx_path.write_text(json.dumps({"loras": rows}), encoding="utf-8")

    # 1) Under expected_blocks=28 without local loras_root, rows missing 'blocks' fail closed
    rack_strict = load_curated_rack_json(
        idx_path,
        rating_filter="sfw_only",
        expected_blocks=28,
        role_specs={"style": LoRASlotSpec(mode="blindbox_auto")},
    )
    assert len(rack_strict.pools["style"]) == 0
    assert rack_strict.exclusion_stats["excluded_unknown_blocks"] == 24

    # 2) With expected_blocks=0 (rating-only check), all accepted rows must be strictly SFW
    rack = load_curated_rack_json(
        idx_path,
        rating_filter="sfw_only",
        expected_blocks=0,
        role_specs={"style": LoRASlotSpec(mode="blindbox_auto")},
    )
    assert len(rack.pools["style"]) == 24
    for role, entries in rack.pools.items():
        for ent in entries:
            assert ent.rating == "sfw", f"Leaked non-SFW entry in {role}: {ent}"


def test_fingerprint_lora_folder_matches_scan_and_opens_zero_files(tmp_path: Path, monkeypatch):
    """fingerprint_lora_folder must match scan_lora_folder().fingerprint bit-for-bit with 0 file opens."""
    # 1. Missing / empty target returns "missing"
    missing_root = tmp_path / "does_not_exist"
    assert fingerprint_lora_folder(missing_root, subfolder="Anima") == "missing"
    assert scan_lora_folder(missing_root, subfolder="Anima").fingerprint == "missing"

    # 2. Multi-root with SKIP_DIRS, case-insensitive duplicate, and sidecar .metadata.json
    root_a = tmp_path / "root_a"
    root_b = tmp_path / "root_b"
    hdr28 = {"lora_unet_blocks_27_q.lora_up.weight": {"dtype": "BF16", "shape": [1, 1], "data_offsets": [0, 0]}}

    _write_fake_safetensors(root_a / "Anima" / "style" / "Alpha.safetensors", hdr28)
    meta_a = root_a / "Anima" / "style" / "Alpha.metadata.json"
    meta_a.write_text(json.dumps({"model_name": "Alpha", "preview_nsfw_level": 1}), encoding="utf-8")

    # Ignored because inside SKIP_DIRS
    _write_fake_safetensors(root_a / "Anima" / "turbo" / "skip_me.safetensors", hdr28)

    # Duplicate relative path in second root (differing only in case) -> deduped
    _write_fake_safetensors(root_b / "Anima" / "style" / "alpha.safetensors", hdr28)
    # Unique file in second root
    _write_fake_safetensors(root_b / "Anima" / "character" / "Beta.safetensors", hdr28)

    roots = [root_a, root_b]
    rack = scan_lora_folder(
        roots,
        subfolder="Anima",
        rating_filter="sfw_only",
        expected_blocks=28,
        include_filter="alpha",
        exclude_filter="bad",
    )

    # Guard against any Path.open or json.loads during fingerprint_lora_folder
    def _fail_open(self, *args, **kwargs):
        raise AssertionError(f"fingerprint_lora_folder must not open files: {self}")

    def _fail_json_loads(*args, **kwargs):
        raise AssertionError("fingerprint_lora_folder must not call json.loads")

    monkeypatch.setattr(Path, "open", _fail_open)
    monkeypatch.setattr(lora_scanner_mod.json, "loads", _fail_json_loads)

    fp = fingerprint_lora_folder(
        roots,
        subfolder="Anima",
        rating_filter="sfw_only",
        expected_blocks=28,
        include_filter="alpha",
        exclude_filter="bad",
    )
    assert fp == rack.fingerprint

    # Restore open/json.loads, mutate .metadata.json in place, and re-verify parity
    monkeypatch.undo()
    meta_a.write_text(
        json.dumps({"model_name": "Alpha Updated", "preview_nsfw_level": 1, "trainedWords": ["@v2"]}),
        encoding="utf-8",
    )
    future_t = time.time() + 60
    os.utime(meta_a, (future_t, future_t))

    fp_after = fingerprint_lora_folder(
        roots,
        subfolder="Anima",
        rating_filter="sfw_only",
        expected_blocks=28,
        include_filter="alpha",
        exclude_filter="bad",
    )
    rack_after = scan_lora_folder(
        roots,
        subfolder="Anima",
        rating_filter="sfw_only",
        expected_blocks=28,
        include_filter="alpha",
        exclude_filter="bad",
    )
    assert fp_after != fp
    assert fp_after == rack_after.fingerprint


def test_fingerprint_curated_rack_json_opens_no_safetensors_and_tracks_disk_mutations(tmp_path: Path, monkeypatch):
    """fingerprint_curated_rack_json must never open .safetensors and must invalidate on disk edits."""
    st_dir = tmp_path / "Anima" / "style"
    hdr28 = {"lora_unet_blocks_27_q.lora_up.weight": {"dtype": "BF16", "shape": [1, 1], "data_offsets": [0, 0]}}
    hdr40 = {"lora_unet_blocks_39_q.lora_up.weight": {"dtype": "BF16", "shape": [1, 1], "data_offsets": [0, 0]}}
    sf = st_dir / "curated_a.safetensors"
    _write_fake_safetensors(sf, hdr28)

    payload = {
        "loras": [
            {
                "file": "Anima\\style\\curated_a.safetensors",
                "name": "Curated A",
                "base_model": "Anima",
                "role": "style",
                "content_rating": "sfw",
                "blocks": 28,
            },
            {
                "file": "Anima\\style\\missing_b.safetensors",
                "name": "Missing B",
                "base_model": "Anima",
                "role": "style",
                "content_rating": "sfw",
                "blocks": 28,
            },
        ]
    }
    json_path = tmp_path / "rack.json"
    json_path.write_text(json.dumps(payload), encoding="utf-8")

    # Without loras_root, fingerprint matches load_curated_rack_json identically
    assert fingerprint_curated_rack_json(json_path) == load_curated_rack_json(json_path).fingerprint

    real_open = Path.open

    def _guarded_open(self, *args, **kwargs):
        if self.suffix == ".safetensors":
            raise AssertionError(f"fingerprint_curated_rack_json must not open safetensors: {self}")
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", _guarded_open)
    fp1 = fingerprint_curated_rack_json(json_path, loras_root=tmp_path)
    assert len(fp1) == 16

    # Overwrite curated_a.safetensors with 40-block header + bumped mtime -> fingerprint changes
    monkeypatch.undo()
    _write_fake_safetensors(sf, hdr40)
    future_t = time.time() + 90
    os.utime(sf, (future_t, future_t))

    monkeypatch.setattr(Path, "open", _guarded_open)
    fp2 = fingerprint_curated_rack_json(json_path, loras_root=tmp_path)
    assert fp2 != fp1


def test_header_cache_hits_invalidation_error_retry_and_lru_eviction(tmp_path: Path, monkeypatch):
    """Verify stat-keyed header cache hits, invalidation on mtime/size change, no error caching, and LRU eviction."""
    lora_scanner_mod._clear_header_cache()
    hdr28 = {"lora_unet_blocks_27_q.lora_up.weight": {"dtype": "BF16", "shape": [1, 1], "data_offsets": [0, 0]}}
    hdr40 = {"lora_unet_blocks_39_q.lora_up.weight": {"dtype": "BF16", "shape": [1, 1], "data_offsets": [0, 0]}}

    style_dir = tmp_path / "Anima" / "style"
    f_a = style_dir / "a.safetensors"
    f_b = style_dir / "b.safetensors"
    f_c = style_dir / "c.safetensors"
    for f in (f_a, f_b, f_c):
        _write_fake_safetensors(f, hdr28)
        f.with_suffix(".metadata.json").write_text(
            json.dumps({"model_name": f.stem, "preview_nsfw_level": 1}),
            encoding="utf-8",
        )

    calls: list[str] = []
    real_inspect = lora_scanner_mod.inspect_safetensors_header

    def _counting_inspect(path: Path):
        calls.append(path.name)
        return real_inspect(path)

    monkeypatch.setattr(lora_scanner_mod, "inspect_safetensors_header", _counting_inspect)

    # First scan parses all 3 files; second scan hits cache 100%
    rack1 = scan_lora_folder(tmp_path, subfolder="Anima", expected_blocks=28)
    assert len(rack1.pools["style"]) == 3
    assert len(calls) == 3

    calls.clear()
    rack2 = scan_lora_folder(tmp_path, subfolder="Anima", expected_blocks=28)
    assert len(rack2.pools["style"]) == 3
    assert calls == []

    # Mutate ONLY f_a to 40-block + bump mtime -> only f_a is re-parsed and rejected
    _write_fake_safetensors(f_a, hdr40)
    future_t = time.time() + 120
    os.utime(f_a, (future_t, future_t))
    rack3 = scan_lora_folder(tmp_path, subfolder="Anima", expected_blocks=28)
    assert calls == ["a.safetensors"]
    assert len(rack3.pools["style"]) == 2
    assert rack3.exclusion_stats["excluded_block_mismatch"] == 1

    # Corrupt file errors are NOT cached: fixing the file allows immediate re-parse
    lora_scanner_mod._clear_header_cache()
    calls.clear()
    corrupt = style_dir / "corrupt.safetensors"
    corrupt.write_bytes(b"bad")
    st_corrupt = corrupt.stat()
    with pytest.raises(ValueError):
        lora_scanner_mod._inspect_safetensors_header_cached(corrupt, st_corrupt.st_size, st_corrupt.st_mtime_ns)
    assert len(lora_scanner_mod._HEADER_CACHE) == 0

    # Even with same cache key args, retrying calls inspect again (error wasn't cached)
    _write_fake_safetensors(corrupt, hdr28)
    st_fixed = corrupt.stat()
    blocks, fam, _ = lora_scanner_mod._inspect_safetensors_header_cached(corrupt, st_fixed.st_size, st_fixed.st_mtime_ns)
    assert blocks == 28
    assert fam == "lora"

    # Bounded LRU eviction: cap=2, insert A, B, touch A, insert C -> B evicted, A & C remain
    lora_scanner_mod._clear_header_cache()
    monkeypatch.setattr(lora_scanner_mod, "_HEADER_CACHE_MAX_ENTRIES", 2)
    calls.clear()

    sa, sb, sc = f_a.stat(), f_b.stat(), f_c.stat()
    lora_scanner_mod._inspect_safetensors_header_cached(f_a, sa.st_size, sa.st_mtime_ns)
    lora_scanner_mod._inspect_safetensors_header_cached(f_b, sb.st_size, sb.st_mtime_ns)
    # Touch f_a so f_b becomes least-recently-used
    lora_scanner_mod._inspect_safetensors_header_cached(f_a, sa.st_size, sa.st_mtime_ns)
    # Insert f_c -> evicts f_b
    lora_scanner_mod._inspect_safetensors_header_cached(f_c, sc.st_size, sc.st_mtime_ns)
    assert len(lora_scanner_mod._HEADER_CACHE) == 2
    assert calls == ["a.safetensors", "b.safetensors", "c.safetensors"]

    calls.clear()
    # A and C are still cached (0 parses); B was evicted (1 parse)
    lora_scanner_mod._inspect_safetensors_header_cached(f_a, sa.st_size, sa.st_mtime_ns)
    lora_scanner_mod._inspect_safetensors_header_cached(f_c, sc.st_size, sc.st_mtime_ns)
    assert calls == []
    lora_scanner_mod._inspect_safetensors_header_cached(f_b, sb.st_size, sb.st_mtime_ns)
    assert calls == ["b.safetensors"]

