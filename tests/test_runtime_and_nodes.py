"""Unit tests for runtime persistence, LoRA cache, Enhance index parser, and core nodes."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

# Register this directory (even when hyphenated like comfyui-blindbox-draft) as a standard
# Python package, matching how ComfyUI loads custom_nodes packages with relative imports.
PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))
if "comfyui_blindbox_draft" not in sys.modules:
    _spec = importlib.util.spec_from_file_location(
        "comfyui_blindbox_draft",
        PKG_ROOT / "__init__.py",
        submodule_search_locations=[str(PKG_ROOT)],
    )
    assert _spec is not None and _spec.loader is not None
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules["comfyui_blindbox_draft"] = _mod
    _spec.loader.exec_module(_mod)

from comfyui_blindbox_draft.blindbox_core.dealer import DealerPreflightError, deal_box
from comfyui_blindbox_draft.comfy_runtime.enhance_runner import parse_selected_indices
from comfyui_blindbox_draft.comfy_runtime.lora_runner import WorkingSetLoRACache
from comfyui_blindbox_draft.comfy_runtime.preview_stream import RunManifestStore
from comfyui_blindbox_draft.nodes import (
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
    BlindBoxLoRARack,
    BlindBoxPromptDeck,
)


def test_parse_selected_indices_variants():
    assert parse_selected_indices("17") == [16]
    assert parse_selected_indices("4, 17, 29, 4") == [3, 16, 28]
    assert parse_selected_indices("1-3; 8") == [0, 1, 2, 7]
    with pytest.raises(ValueError):
        parse_selected_indices("")
    with pytest.raises(ValueError):
        parse_selected_indices("0")
    with pytest.raises(ValueError):
        parse_selected_indices("99", max_count=32)


def test_working_set_lora_cache_sizing_and_hits():
    loaded = []

    class FakeTensor:
        def __init__(self, nbytes: int) -> None:
            self.nbytes = nbytes

    def fake_loader(path: str):
        loaded.append(path)
        return {"w": FakeTensor(64 * 1024 * 1024)}  # 64 MB

    cache = WorkingSetLoRACache(
        loader=fake_loader,
        resolver=lambda name: f"/virtual/{name}",
        min_entries=4,
        max_ram_mb=512,
    )
    cap = cache.prepare_for_working_set([f"lora_{i}.safetensors" for i in range(6)])
    assert cap == 6

    for i in range(6):
        cache.get(f"lora_{i}.safetensors")
    assert cache.run_misses == 6
    assert cache.run_hits == 0

    # Second pass hits 100% from host RAM
    for i in range(6):
        cache.get(f"lora_{i}.safetensors")
    assert cache.run_misses == 6
    assert cache.run_hits == 6
    assert len(loaded) == 6


def test_manifest_store_midrun_abort_recovery(tmp_path: Path):
    torch = pytest.importorskip("torch")
    from PIL import Image

    deck = deal_box(subject_prompt="1girl, rooftop", chaos=70, count=12, box_seed=101, style_source="tags_only")
    store = RunManifestStore(run_id="bb_test_abort_01", root=tmp_path)
    store.init_run(deck, run_params={"width": 512, "height": 640, "steps": 8})

    # Simulate completing first 4 cards before user clicks Abort (/interrupt)
    first_4 = list(deck.cards[:4])
    batch_items = [
        (c, Image.new("RGB", (64, 80), (c.slot_idx * 15, 40, 90)), torch.randn(1, 16, 1, 8, 10), 1.85)
        for c in first_4
    ]
    saved = store.save_completed_batch(batch_items)
    assert len(saved) == 4
    store.finalize(status="aborted", metrics={"elapsed_s": 2.1, "completed_count": 4})

    # Post-abort Node 4 loads solely via run_id_fallback without re-running Node 3
    run_dir, manifest = RunManifestStore.load_run("bb_test_abort_01", root=tmp_path)
    assert manifest["status"] == "aborted"
    assert len(manifest["completed_slots"]) == 4

    ok_slot = first_4[1].slot_idx
    card_dna, pil_img, lat = RunManifestStore.load_slot_artifacts(run_dir, manifest, ok_slot)
    assert card_dna["slot_idx"] == ok_slot
    assert card_dna["effective_shift"] == 1.85
    assert pil_img.size == (64, 80)
    assert tuple(lat.shape) == (1, 16, 1, 8, 10)
    assert lat.dtype == torch.float16

    # Requesting an uncompleted slot fails with a clear message listing completed tiles
    missing_slot = deck.cards[9].slot_idx
    with pytest.raises(KeyError, match="was not completed"):
        RunManifestStore.load_slot_artifacts(run_dir, manifest, missing_slot)


def test_nodes_mappings_and_deck_node_execution(tmp_path: Path):
    assert set(NODE_CLASS_MAPPINGS.keys()) == {
        "BlindBoxLoRARack",
        "BlindBoxPromptDeck",
        "AnimaMultiPromptBatchDraft",
        "BlindBoxPreviewWall",
        "DraftPickAndEnhance",
    }
    assert set(NODE_DISPLAY_NAME_MAPPINGS.keys()) == set(NODE_CLASS_MAPPINGS.keys())

    # Build curated rack via Node 1
    rack_json = tmp_path / "curated.json"
    rack_json.write_text(
        json.dumps(
            {
                "loras": [
                    {
                        "file": "Anima\\style\\painterly_a.safetensors",
                        "name": "Painterly A",
                        "base_model": "Anima",
                        "role": "style",
                        "content_rating": "sfw",
                        "blocks": 28,
                    },
                    {
                        "file": "Anima\\style\\cel_b.safetensors",
                        "name": "Cel B",
                        "base_model": "Anima",
                        "role": "style",
                        "content_rating": "sfw",
                        "blocks": 28,
                    },
                    {
                        "file": "Anima\\style\\unknown_c.safetensors",
                        "name": "Unknown C",
                        "base_model": "Anima",
                        "role": "style",
                        "blocks": 28,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    rack_node = BlindBoxLoRARack()
    rack, summary_str = rack_node.build_rack(
        rack_source="curated_json",
        root_folder="Anima",
        rating_filter="sfw_only",
        expected_blocks=28,
        style_lora_mode="blindbox_auto",
        locked_style_lora="none",
        locked_style_strength=0.70,
        character_lora_mode="off",
        locked_char_lora="none",
        locked_char_strength=0.80,
        concept_lora_mode="off",
        locked_concept_lora="none",
        locked_concept_strength=0.70,
        outfit_lora_mode="off",
        locked_outfit_lora="none",
        locked_outfit_strength=0.75,
        custom_rack_json=str(rack_json),
    )
    summary = json.loads(summary_str)
    assert summary["pool_counts"]["style"] == 2
    assert summary["exclusion_stats"]["excluded_unknown_rating"] == 1

    deck_node = BlindBoxPromptDeck()
    deck, preview_str = deck_node.deal(
        subject_prompt="1girl, rooftop",
        chaos=65,
        count=16,
        box_seed=777,
        style_source="lora_and_tags",
        lock_style=False,
        lock_character=False,
        lock_outfit=False,
        lock_scene=False,
        lora_rack=rack,
    )
    preview = json.loads(preview_str)
    assert preview["count"] == 16
    assert preview["unique_dynamic_loras"] == 2

    # Preflight failure test: requesting concept_action auto when pool is 0 raises loudly
    rack_bad, _ = rack_node.build_rack(
        rack_source="curated_json",
        root_folder="Anima",
        rating_filter="sfw_only",
        expected_blocks=28,
        style_lora_mode="blindbox_auto",
        locked_style_lora="none",
        locked_style_strength=0.70,
        character_lora_mode="off",
        locked_char_lora="none",
        locked_char_strength=0.80,
        concept_lora_mode="blindbox_auto",
        locked_concept_lora="none",
        locked_concept_strength=0.70,
        outfit_lora_mode="off",
        locked_outfit_lora="none",
        locked_outfit_strength=0.75,
        custom_rack_json=str(rack_json),
    )
    with pytest.raises(DealerPreflightError, match="concept_action"):
        deck_node.deal(
            subject_prompt="1girl",
            chaos=65,
            count=16,
            box_seed=777,
            style_source="lora_and_tags",
            lock_style=False,
            lock_character=False,
            lock_outfit=False,
            lock_scene=False,
            lora_rack=rack_bad,
        )


def test_public_workflows_schema_and_whole_pack_privacy():
    import re

    wf_dir = PKG_ROOT / "workflows"
    expected = {
        "01_anima_blindbox_32_draft_and_enhance.api.json",
        "01_anima_blindbox_32_draft_and_enhance.ui.json",
        "02_anima_char_lock_style_lora_showdown.api.json",
        "02_anima_char_lock_style_lora_showdown.ui.json",
    }
    found = {p.name for p in wf_dir.glob("*.json")}
    assert expected.issubset(found)

    builtin_allowed = {"UNETLoader", "CLIPLoader", "VAELoader", "SaveImage", "PreviewImage"}
    all_valid_classes = set(NODE_CLASS_MAPPINGS.keys()) | builtin_allowed

    # Whole-pack privacy sweep across every shipped text file (excluding tests/)
    secret_pat = re.compile(
        r"(/Users/[A-Za-z0-9._-]+/|/home/[A-Za-z0-9._-]+/|[CDE]:\\|api_?key\s*=|Bearer\s+[A-Za-z0-9])",
        re.IGNORECASE,
    )
    shipped_suffixes = {".py", ".js", ".json", ".md", ".toml"}
    for path in sorted(PKG_ROOT.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in shipped_suffixes:
            continue
        rel = path.relative_to(PKG_ROOT)
        if rel.parts[0] in ("tests", "__pycache__", ".pytest_cache"):
            continue
        text = path.read_text(encoding="utf-8")
        m = secret_pat.search(text)
        assert m is None, f"Private path or secret pattern {m.group(0)!r} leaked in shipped file {rel}"

    for name in sorted(expected):
        raw = (wf_dir / name).read_text(encoding="utf-8")
        data = json.loads(raw)
        if name.endswith(".api.json"):
            for node_def in data.values():
                assert node_def["class_type"] in all_valid_classes
        else:
            assert data["version"] == 0.4
            assert len(data["nodes"]) == 9
            for node_def in data["nodes"]:
                assert node_def["type"] in all_valid_classes
                if node_def["type"] in NODE_CLASS_MAPPINGS:
                    assert isinstance(node_def.get("widgets_values"), list)
                    if node_def["type"] != "BlindBoxPreviewWall":
                        assert len(node_def["widgets_values"]) >= 9


def test_vae_decode_subbatch_chunking_and_oom_fallback(monkeypatch):
    """Verify max_vae_batch=2 sub-batching, 5D temporal squeeze, and OOM per-slice fallback."""
    torch = pytest.importorskip("torch")
    import types

    from comfyui_blindbox_draft.comfy_runtime.anima_batch import _decode_latent_batch_to_pils_and_tensors

    # Provide minimal comfy.model_management shim on machines without ComfyUI installed
    mm_calls = []
    fake_mm = types.SimpleNamespace(soft_empty_cache=lambda: mm_calls.append("soft_empty_cache"))
    fake_comfy = types.SimpleNamespace(model_management=fake_mm)
    monkeypatch.setitem(sys.modules, "comfy", fake_comfy)
    monkeypatch.setitem(sys.modules, "comfy.model_management", fake_mm)

    seen_batches: list[int] = []

    class FakeVAE:
        def __init__(self, fail_batch2: bool = False) -> None:
            self.fail_batch2 = fail_batch2

        def decode(self, lat):
            b = int(lat.shape[0])
            seen_batches.append(b)
            if self.fail_batch2 and b > 1:
                raise RuntimeError("CUDA out of memory")
            # Return 5D Wan2.1 shape [B, 1, H, W, 3]
            return torch.full((b, 1, 16, 16, 3), 0.5, dtype=torch.float32)

    latents = torch.zeros((4, 16, 1, 2, 2), dtype=torch.float32)

    # Normal path: 4 latents decoded in two chunks of 2
    pairs = _decode_latent_batch_to_pils_and_tensors(FakeVAE(fail_batch2=False), latents, max_vae_batch=2)
    assert seen_batches == [2, 2]
    assert len(pairs) == 4
    assert pairs[0][0].size == (16, 16)
    assert tuple(pairs[0][1].shape) == (1, 16, 16, 3)

    # OOM fallback path: batch=2 raises -> soft_empty_cache + per-slice decode [1, 1]
    seen_batches.clear()
    mm_calls.clear()
    pairs2 = _decode_latent_batch_to_pils_and_tensors(FakeVAE(fail_batch2=True), latents[:2], max_vae_batch=2)
    assert seen_batches == [2, 1, 1]
    assert mm_calls == ["soft_empty_cache"]
    assert len(pairs2) == 2


def test_enhance_samples_all_variations_before_vae_decode(tmp_path: Path, monkeypatch):
    """Verify creative_reimagine samples ALL variations while UNET is resident BEFORE vae.decode."""
    torch = pytest.importorskip("torch")
    import types
    from PIL import Image

    from comfyui_blindbox_draft.comfy_runtime.enhance_runner import execute_pick_and_enhance

    # Seed a persisted run manifest on disk
    deck = deal_box(subject_prompt="1girl, rooftop", chaos=50, count=4, box_seed=55, style_source="tags_only")
    store = RunManifestStore(run_id="bb_order_test", root=tmp_path)
    store.init_run(deck, run_params={"width": 64, "height": 64, "steps": 8})
    c0 = deck.card_by_slot(0)
    store.save_completed_batch([(c0, Image.new("RGB", (64, 64), (100, 120, 140)), torch.zeros(1, 16, 1, 8, 8), 1.73)])
    store.finalize(status="aborted", metrics={"completed_count": 1})

    events: list[str] = []

    class FakeModel:
        def clone(self):
            return self

    class FakeCLIP:
        def tokenize(self, text):
            return [text]

        def encode_from_tokens_scheduled(self, tokens):
            return [[torch.zeros(1, 4, 8), {}]]

    class FakeVAE:
        def encode(self, pixels):
            events.append("encode")
            return torch.zeros(1, 16, 1, 8, 8)

        def decode(self, lat):
            events.append("decode")
            return torch.full((1, 1, 64, 64, 3), 0.4)

    def fake_prepare_noise(latent, seed, batch_inds=None):
        return torch.zeros_like(latent)

    def fake_sample(*args, **kwargs):
        events.append("sample")
        return torch.zeros(1, 16, 1, 8, 8)

    fake_sample_mod = types.SimpleNamespace(prepare_noise=fake_prepare_noise, sample=fake_sample)
    fake_comfy = types.SimpleNamespace(sample=fake_sample_mod)
    monkeypatch.setitem(sys.modules, "comfy", fake_comfy)
    monkeypatch.setitem(sys.modules, "comfy.sample", fake_sample_mod)

    imgs, dna_str = execute_pick_and_enhance(
        selected_indices="1",
        model_refine=FakeModel(),
        clip=FakeCLIP(),
        vae=FakeVAE(),
        bundle=None,
        run_id_fallback="bb_order_test",
        enhance_mode="creative_reimagine",
        target_width=64,
        target_height=64,
        variation_count=3,
        temp_root=tmp_path,
    )
    assert tuple(imgs.shape) == (3, 64, 64, 3)
    assert events == ["encode", "sample", "sample", "sample", "decode", "decode", "decode"]
    parsed = json.loads(dna_str)
    assert len(parsed["items"]) == 3
    assert len({item["enhance"]["seed"] for item in parsed["items"]}) == 3

    # Verify fast-wall runs (lighttaew2_1 / wan21_linear) decode lossless draft_latent
    # via real vae.decode() BEFORE vae.encode() so Enhance loses zero fidelity!
    events.clear()
    store2 = RunManifestStore(run_id="bb_tae_lossless_test", root=tmp_path)
    store2.init_run(deck, run_params={"width": 64, "height": 64, "steps": 6, "wall_decoder_used": "lighttaew2_1"})
    store2.save_completed_batch([(c0, Image.new("RGB", (64, 64), (10, 20, 30)), torch.zeros(1, 16, 1, 8, 8), 1.73)])
    store2.finalize(status="completed", metrics={"completed_count": 1})
    imgs2, _ = execute_pick_and_enhance(
        selected_indices="1",
        model_refine=FakeModel(),
        clip=FakeCLIP(),
        vae=FakeVAE(),
        bundle=None,
        run_id_fallback="bb_tae_lossless_test",
        enhance_mode="strict_quality",
        target_width=64,
        target_height=64,
        variation_count=1,
        temp_root=tmp_path,
    )
    assert tuple(imgs2.shape) == (1, 64, 64, 3)
    assert events == ["decode", "encode", "sample", "decode"]


def test_blindbox_lora_rack_is_changed_zero_opens_and_cache_invalidation(tmp_path: Path, monkeypatch):
    """BlindBoxLoRARack.IS_CHANGED opens 0 .safetensors files; build_rack uses and invalidates header cache."""
    import os
    import struct
    import time

    from comfyui_blindbox_draft import nodes as nodes_mod
    from comfyui_blindbox_draft.blindbox_core import lora_scanner as scanner_mod

    def _write_sf(path: Path, header: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(header).encode("utf-8")
        path.write_bytes(struct.pack("<Q", len(raw)) + raw)

    hdr28 = {"lora_unet_blocks_27_q.lora_up.weight": {"dtype": "BF16", "shape": [1, 1], "data_offsets": [0, 0]}}
    hdr40 = {"lora_unet_blocks_39_q.lora_up.weight": {"dtype": "BF16", "shape": [1, 1], "data_offsets": [0, 0]}}

    style_dir = tmp_path / "Anima" / "style"
    sf1 = style_dir / "style_one.safetensors"
    sf2 = style_dir / "style_two.safetensors"
    for sf in (sf1, sf2):
        _write_sf(sf, hdr28)
        sf.with_suffix(".metadata.json").write_text(
            json.dumps({"model_name": sf.stem, "preview_nsfw_level": 1}),
            encoding="utf-8",
        )

    curated_json = tmp_path / "curated.json"
    curated_json.write_text(
        json.dumps(
            {
                "loras": [
                    {
                        "file": "Anima\\style\\style_one.safetensors",
                        "name": "Style One",
                        "base_model": "Anima",
                        "role": "style",
                        "content_rating": "sfw",
                        "blocks": 28,
                    },
                    {
                        "file": "Anima\\style\\style_two.safetensors",
                        "name": "Style Two",
                        "base_model": "Anima",
                        "role": "style",
                        "content_rating": "sfw",
                        "blocks": 28,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    scanner_mod._clear_header_cache()
    monkeypatch.setattr(nodes_mod, "_default_loras_roots", lambda: [tmp_path])

    # 1) Block all .safetensors opens & inspect_safetensors_header during IS_CHANGED
    real_open = Path.open
    opened_sf: list[str] = []

    def _blocking_open(self, *args, **kwargs):
        if self.suffix == ".safetensors":
            opened_sf.append(self.name)
            raise AssertionError(f"IS_CHANGED must not open safetensors: {self}")
        return real_open(self, *args, **kwargs)

    def _blocking_inspect(path: Path):
        raise AssertionError(f"IS_CHANGED must not call inspect_safetensors_header: {path}")

    with monkeypatch.context() as mp:
        mp.setattr(Path, "open", _blocking_open)
        mp.setattr(scanner_mod, "inspect_safetensors_header", _blocking_inspect)

        fp_folder = BlindBoxLoRARack.IS_CHANGED(
            rack_source="folder_autoscan",
            root_folder="Anima",
            rating_filter="sfw_only",
            expected_blocks=28,
        )
        assert fp_folder != "error" and len(fp_folder) == 16

        fp_curated = BlindBoxLoRARack.IS_CHANGED(
            rack_source="curated_json",
            root_folder="Anima",
            rating_filter="sfw_only",
            expected_blocks=28,
            custom_rack_json=str(curated_json),
        )
        assert fp_curated != "error" and len(fp_curated) == 16

        # folder_autoscan with non-empty custom_rack_json must take curated_json path (matching _load)
        fp_override = BlindBoxLoRARack.IS_CHANGED(
            rack_source="folder_autoscan",
            root_folder="Anima",
            rating_filter="sfw_only",
            expected_blocks=28,
            custom_rack_json=str(curated_json),
        )
        assert fp_override == fp_curated

        # Empty custom_rack_json in curated_json mode still returns "error"
        assert (
            BlindBoxLoRARack.IS_CHANGED(
                rack_source="curated_json",
                custom_rack_json="   ",
            )
            == "error"
        )
        assert opened_sf == []

    # 2) Consecutive build_rack() calls hit the header cache
    inspect_calls: list[str] = []
    real_inspect = scanner_mod.inspect_safetensors_header

    def _counting_inspect(path: Path):
        inspect_calls.append(path.name)
        return real_inspect(path)

    monkeypatch.setattr(scanner_mod, "inspect_safetensors_header", _counting_inspect)

    node = BlindBoxLoRARack()
    build_kwargs = dict(
        rack_source="folder_autoscan",
        root_folder="Anima",
        rating_filter="sfw_only",
        expected_blocks=28,
        style_lora_mode="blindbox_auto",
        locked_style_lora="none",
        locked_style_strength=0.70,
        character_lora_mode="off",
        locked_char_lora="none",
        locked_char_strength=0.80,
        concept_lora_mode="off",
        locked_concept_lora="none",
        locked_concept_strength=0.70,
        outfit_lora_mode="off",
        locked_outfit_lora="none",
        locked_outfit_strength=0.75,
    )
    rack1, _ = node.build_rack(**build_kwargs)
    assert rack1.fingerprint == fp_folder
    assert len(rack1.pools["style"]) == 2
    assert sorted(inspect_calls) == ["style_one.safetensors", "style_two.safetensors"]

    inspect_calls.clear()
    rack2, _ = node.build_rack(**build_kwargs)
    assert rack2.fingerprint == fp_folder
    assert len(rack2.pools["style"]) == 2
    assert inspect_calls == []

    # 3) Overwrite style_one.safetensors in place with 40-block header + bumped mtime
    _write_sf(sf1, hdr40)
    future_t = time.time() + 120
    os.utime(sf1, (future_t, future_t))

    fp_folder_after = BlindBoxLoRARack.IS_CHANGED(
        rack_source="folder_autoscan",
        root_folder="Anima",
        rating_filter="sfw_only",
        expected_blocks=28,
    )
    assert fp_folder_after != fp_folder

    fp_curated_after = BlindBoxLoRARack.IS_CHANGED(
        rack_source="curated_json",
        root_folder="Anima",
        rating_filter="sfw_only",
        expected_blocks=28,
        custom_rack_json=str(curated_json),
    )
    assert fp_curated_after != fp_curated

    # Incremental rebuild re-parses ONLY style_one.safetensors and rejects it via 28-block guard
    inspect_calls.clear()
    rack3, _ = node.build_rack(**build_kwargs)
    assert inspect_calls == ["style_one.safetensors"]
    assert [e.name for e in rack3.pools["style"]] == ["style_two"]
    assert rack3.exclusion_stats["excluded_block_mismatch"] == 1

    # Curated mode build_rack also sees the updated 40-block entry from cache and rejects it
    inspect_calls.clear()
    rack_curated, _ = node.build_rack(
        **{**build_kwargs, "rack_source": "curated_json", "custom_rack_json": str(curated_json)}
    )
    assert inspect_calls == []
    assert [e.name for e in rack_curated.pools["style"]] == ["Style Two"]
    assert rack_curated.exclusion_stats["excluded_block_mismatch"] == 1


