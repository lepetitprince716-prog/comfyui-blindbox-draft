"""Anima prompt tag hygiene enforcement (per docs/anima_line/PROMPT_TAG_RULES.md).

Rules enforced:
1. Zero quality/score boilerplate tags (masterpiece, best quality, score_9, etc.).
2. Artist, character, and series tags use spaces instead of underscores.
3. Artist style tags carry a leading '@' prefix.
4. Literal LoRA trigger tokens preserve exact underscores when trained that way.
"""

from __future__ import annotations

import re

BANNED_QUALITY_EXACT = frozenset(
    {
        "masterpiece",
        "best quality",
        "amazing quality",
        "great quality",
        "high quality",
        "good quality",
        "very aesthetic",
        "aesthetic",
        "absurdres",
        "highres",
        "incredibly absurdres",
        "newest",
        "very awa",
        "4k",
        "8k",
        "raytracing",
        "ultra detailed",
        "extremely detailed",
    }
)

_SCORE_RE = re.compile(r"^score[_\s]*\d+(?:[_\s]*(?:up|down))?$", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")


def is_banned_quality_tag(tag: str) -> bool:
    norm = _WS_RE.sub(" ", tag.strip().lower().replace("_", " "))
    if not norm:
        return True
    if norm in BANNED_QUALITY_EXACT:
        return True
    if _SCORE_RE.match(norm):
        return True
    return False


def sanitize_anima_tag(tag: str, *, is_artist: bool = False, preserve_literal_trigger: bool = False) -> str:
    """Clean one tag while optionally preserving exact LoRA trigger underscores."""
    cleaned = _WS_RE.sub(" ", tag.strip())
    if not cleaned:
        return ""
    if preserve_literal_trigger:
        if is_banned_quality_tag(cleaned):
            return ""
        return cleaned
    if is_banned_quality_tag(cleaned):
        return ""
    if cleaned.startswith("@") or is_artist:
        body = cleaned.lstrip("@").replace("_", " ")
        body = _WS_RE.sub(" ", body).strip()
        return f"@{body}" if body else ""
    cleaned = cleaned.replace("_", " ")
    return _WS_RE.sub(" ", cleaned).strip()


def sanitize_anima_prompt(
    parts: list[str],
    *,
    literal_triggers: set[str] | None = None,
) -> str:
    """Join comma-separated prompt fragments with deduplication and Anima hygiene."""
    literal_lower = {t.strip().lower() for t in (literal_triggers or set()) if t.strip()}
    seen: set[str] = set()
    out: list[str] = []
    for part in parts:
        if not part:
            continue
        for raw in part.split(","):
            tok = raw.strip()
            if not tok:
                continue
            preserve = tok.lower() in literal_lower
            cleaned = sanitize_anima_tag(tok, preserve_literal_trigger=preserve)
            if not cleaned:
                continue
            key = cleaned.lower()
            if key in seen:
                continue
            seen.add(key)
            out.append(cleaned)
    return ", ".join(out)


def validate_anima_prompt(prompt: str, *, literal_triggers: set[str] | None = None) -> list[str]:
    """Return a list of hygiene violations found in an Anima prompt (empty = clean)."""
    literal_lower = {t.strip().lower() for t in (literal_triggers or set()) if t.strip()}
    issues: list[str] = []
    for raw in prompt.split(","):
        tok = raw.strip()
        if not tok:
            continue
        if is_banned_quality_tag(tok):
            issues.append(f"banned_quality_tag:{tok}")
        elif tok.startswith("@") and "_" in tok and tok.lower() not in literal_lower:
            issues.append(f"artist_underscore:{tok}")
    return issues
