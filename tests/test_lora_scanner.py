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
    inspect_safetensors_header,
    load_curated_rack_json,
    normalize_lora_stack,
    scan_lora_folder,
)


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
    """Gate 2 B1 regression: blocks=None MUST be rejected under expected_blocks=28;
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
