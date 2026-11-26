"""Unit tests for the 0-100 Blind-Box dealer: diversity, lock invariance, determinism, preflight."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from blindbox_core import (
    DealerPreflightError,
    LoRAEntry,
    LoRARack,
    LoRASlotSpec,
    SlotLocks,
    deal_box,
    decode_dna_token,
    resolve_chaos_profile,
    validate_anima_prompt,
)


def _mock_rack(
    *,
    style_mode: str = "blindbox_auto",
    char_mode: str = "off",
    concept_mode: str = "blindbox_auto",
    locked_char: str = "",
    n_styles: int = 12,
    n_concepts: int = 6,
) -> LoRARack:
    styles = tuple(
        LoRAEntry(
            file=f"Anima\\style\\style_{i:02d}.safetensors",
            name=f"Style_{i:02d}",
            role="style",
            triggers=(f"@style_{i:02d}",),
            strength_default=0.75,
            rating="sfw",
            blocks=28,
            favorite=(i == 0),
        )
        for i in range(n_styles)
    )
    chars = tuple(
        LoRAEntry(
            file=f"Anima\\character\\char_{i:02d}.safetensors",
            name=f"Char_{i:02d}",
            role="character",
            triggers=(f"char_trig_{i:02d}",),
            strength_default=0.80,
            rating="sfw",
            blocks=28,
        )
        for i in range(4)
    )
    concepts = tuple(
        LoRAEntry(
            file=f"Anima\\concept\\concept_{i:02d}.safetensors",
            name=f"Concept_{i:02d}",
            role="concept_action",
            triggers=(f"concept_act_{i:02d}",),
            strength_default=0.75,
            rating="sfw",
            blocks=28,
        )
        for i in range(n_concepts)
    )
    return LoRARack(
        source="curated_json",
        rating_filter="sfw_only",
        expected_blocks=28,
        role_specs={
            "style": LoRASlotSpec(mode=style_mode),
            "character": LoRASlotSpec(
                mode=char_mode,
                locked_file=locked_char,
                locked_strength=0.80,
                locked_triggers=("hero_demo",) if locked_char else (),
            ),
            "concept_action": LoRASlotSpec(mode=concept_mode),
            "outfit": LoRASlotSpec(mode="off"),
        },
        pools={
            "style": styles,
            "character": chars,
            "concept_action": concepts,
            "outfit": (),
        },
    )


def test_deal_32_cards_fast_unique_deterministic():
    rack = _mock_rack()
    t0 = time.perf_counter()
    d1 = deal_box(subject_prompt="1girl", chaos=70, count=32, box_seed=12345, lora_rack=rack)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    d2 = deal_box(subject_prompt="1girl", chaos=70, count=32, box_seed=12345, lora_rack=rack)

    assert dt_ms < 50.0, f"Dealing 32 cards took {dt_ms:.1f}ms (expected <50ms)"
    assert d1.to_manifest_dict() == d2.to_manifest_dict()
    assert len(d1.cards) == 32
    assert len({c.prompt for c in d1.cards}) == 32
    assert len({c.seed for c in d1.cards}) == 32
    assert sorted(c.slot_idx for c in d1.cards) == list(range(32))
    assert len(d1.groups) == 8

    # Every card prompt passes Anima tag hygiene (preserving literal LoRA triggers)
    for c in d1.cards:
        lits = {t for m in c.all_loras for t in m.triggers}
        assert validate_anima_prompt(c.prompt, literal_triggers=lits) == []
        # DNA round-trip check
        tok = c.encode_dna_token(box_seed=d1.box_seed, chaos=d1.chaos)
        dec = decode_dna_token(tok)
        assert dec["seed"] == c.seed
        assert dec["prompt"] == c.prompt


def test_chaos_monotonicity_and_axis_coverage():
    rack = _mock_rack()
    low = deal_box(subject_prompt="1girl", chaos=10, count=32, box_seed=777, lora_rack=rack)
    mid = deal_box(subject_prompt="1girl", chaos=50, count=32, box_seed=777, lora_rack=rack)
    high = deal_box(subject_prompt="1girl", chaos=90, count=32, box_seed=777, lora_rack=rack)

    assert low.profile.lora_groups == 1
    assert mid.profile.lora_groups == 4
    assert high.profile.lora_groups == 8
    assert low.profile.repulsion_lambda < mid.profile.repulsion_lambda < high.profile.repulsion_lambda
    assert low.profile.shift_min == low.profile.shift_max == 1.73
    assert high.profile.shift_max > mid.profile.shift_max > low.profile.shift_max

    # High chaos covers wide macroscopic visual diversity across all 5 axes
    finishes = {c.axes.get("finish_family") for c in high.cards}
    framings = {c.axes.get("framing_camera") for c in high.cards}
    lightings = {c.axes.get("lighting_palette") for c in high.cards}
    assert len(finishes) >= 6
    assert len(framings) >= 6
    assert len(lightings) >= 6

    # Interleaving spreads groups across display wall (not 4 identical group_ids in a row)
    by_slot = sorted(high.cards, key=lambda c: c.slot_idx)
    first_8_groups = [c.group_id for c in by_slot[:8]]
    assert len(set(first_8_groups)) == 8


def test_three_mandatory_lock_combinations():
    # 1. Full random -> already tested above; verify all 4 slots vary
    d_full = deal_box(subject_prompt="anime girl", chaos=75, count=24, box_seed=99, style_source="tags_only")
    assert len({c.slot_fragments["style"] for c in d_full.cards}) >= 6
    assert len({c.slot_fragments["character"] for c in d_full.cards}) >= 6
    assert len({c.slot_fragments["outfit"] for c in d_full.cards}) >= 6
    assert len({c.slot_fragments["scene"] for c in d_full.cards}) >= 6

    # 2. Style locked, character & outfit random (must NOT collapse character slot)
    rack = _mock_rack(style_mode="blindbox_auto", concept_mode="off")
    d_style_lock = deal_box(
        subject_prompt="1girl",
        chaos=70,
        count=24,
        box_seed=101,
        locks=SlotLocks(lock_style=True, style_override="clean cel shading, sharp ink outlines"),
        lora_rack=rack,
    )
    assert len({c.slot_fragments["style"] for c in d_style_lock.cards}) == 1
    assert len(d_style_lock.frozen_loras) == 1
    assert len({c.slot_fragments["character"] for c in d_style_lock.cards}) >= 8
    assert len({c.slot_fragments["outfit"] for c in d_style_lock.cards}) >= 6

    # 3. Character locked (with Character LoRA), Style LoRAs random across groups
    rack_char = _mock_rack(
        style_mode="blindbox_auto",
        char_mode="locked",
        locked_char="Anima\\character\\char_00.safetensors",
        concept_mode="off",
    )
    d_char_lock = deal_box(
        subject_prompt="1girl",
        chaos=75,
        count=24,
        box_seed=202,
        locks=SlotLocks(lock_character=True, character_override="silver white hair, amber eyes, mole under eye"),
        lora_rack=rack_char,
    )
    assert len({c.slot_fragments["character"] for c in d_char_lock.cards}) == 1
    assert all("hero_demo" in c.prompt for c in d_char_lock.cards)
    assert len(d_char_lock.groups) == 8
    style_files = {m.file for g in d_char_lock.groups for m in g.dynamic_loras if m.role == "style"}
    assert len(style_files) >= 6


def test_preflight_fails_loudly_on_empty_auto_pool():
    empty_rack = _mock_rack(style_mode="blindbox_auto", n_styles=0)
    with pytest.raises(DealerPreflightError, match="collapsed to 0"):
        deal_box(subject_prompt="1girl", chaos=65, count=16, box_seed=1, lora_rack=empty_rack)


def test_resolve_chaos_profile_continuous_bounds():
    p0 = resolve_chaos_profile(0)
    p49 = resolve_chaos_profile(49)
    p51 = resolve_chaos_profile(51)
    p100 = resolve_chaos_profile(100)
    assert abs(sum(p0.rarity_weights.values()) - 1.0) < 1e-3
    assert abs(sum(p100.rarity_weights.values()) - 1.0) < 1e-3
    # Continuous lambda has no abrupt cliff across 49 -> 51
    assert abs(p51.repulsion_lambda - p49.repulsion_lambda) < 0.05
