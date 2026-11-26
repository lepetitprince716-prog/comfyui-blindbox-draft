"""Unit tests for Anima prompt tag hygiene rules."""

from __future__ import annotations

import sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from blindbox_core import sanitize_anima_prompt, validate_anima_prompt


def test_strips_quality_and_score_tags():
    raw = [
        "masterpiece, best quality, score_9, score_8_up, very aesthetic, absurdres",
        "@yoneyama_mai, hatsune_miku, silver_hair, rooftop at sunset",
    ]
    cleaned = sanitize_anima_prompt(raw)
    assert "masterpiece" not in cleaned.lower()
    assert "best quality" not in cleaned.lower()
    assert "score" not in cleaned.lower()
    assert "@yoneyama mai" in cleaned
    assert "hatsune miku" in cleaned
    assert validate_anima_prompt(cleaned) == []


def test_preserves_literal_lora_trigger_underscores():
    cleaned = sanitize_anima_prompt(
        ["hero_demo, @style_artist, long_hair, rooftop"],
        literal_triggers={"hero_demo", "@style_artist"},
    )
    assert "hero_demo" in cleaned
    assert "long hair" in cleaned
    assert validate_anima_prompt(cleaned, literal_triggers={"hero_demo", "@style_artist"}) == []
