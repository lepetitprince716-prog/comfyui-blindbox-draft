#!/usr/bin/env python3
"""Export an adjudicated SFW-only Anima curated LoRA rack JSON from a catalog index.

Strict NSFW containment guarantee:
- Only entries explicitly adjudicated as rating == "sfw" (and base_model == Anima,
  excluding turbo/tool/nsfw/unknown) are emitted.
- Zero NSFW names, paths, triggers, or metadata enter the exported JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from blindbox_core.lora_scanner import inspect_safetensors_header  # noqa: E402

CATEGORY_TO_ROLE = {
    "style": "style",
    "anime": "style",
    "character": "character",
    "concept": "concept_action",
    "poses": "concept_action",
    "clothing": "outfit",
}

SKIP_CATEGORIES = frozenset({"turbo", "tool"})


def export_curated_sfw_anima_rack(
    source_index: Path,
    out_json: Path,
    *,
    loras_root: Path | None = None,
    expected_blocks: int = 28,
) -> dict:
    raw = json.loads(source_index.read_text(encoding="utf-8"))
    rows = raw.get("loras", []) if isinstance(raw, dict) else raw

    exported = []
    skipped = {
        "non_anima": 0,
        "non_sfw": 0,
        "skip_category": 0,
        "unclassified": 0,
        "missing_file": 0,
        "block_mismatch": 0,
    }

    for row in rows:
        if not isinstance(row, dict):
            continue
        base = str(row.get("base_model") or "").lower()
        if "anima" not in base:
            skipped["non_anima"] += 1
            continue
        rating = str(row.get("content_rating") or row.get("rating") or "").strip().lower()
        if rating != "sfw":
            skipped["non_sfw"] += 1
            continue
        cat = str(row.get("category") or "").strip().lower()
        if cat in SKIP_CATEGORIES:
            skipped["skip_category"] += 1
            continue
        role = CATEGORY_TO_ROLE.get(cat)
        if not role:
            rel_parts = str(row.get("file") or "").replace("\\", "/").lower().split("/")
            for part in rel_parts[:-1]:
                if part in CATEGORY_TO_ROLE:
                    role = CATEGORY_TO_ROLE[part]
                    break
        if not role:
            skipped["unclassified"] += 1
            continue

        blocks = row.get("blocks")
        adapter_family = str(row.get("adapter_family") or "lora")
        if loras_root is not None:
            rel_parts_raw = str(row.get("file") or "").replace("\\", "/").split("/")
            sf_path = loras_root.joinpath(*rel_parts_raw)
            if not sf_path.exists():
                skipped["missing_file"] += 1
                continue
            try:
                hdr = inspect_safetensors_header(sf_path)
                blocks = hdr["blocks"]
                adapter_family = hdr["adapter_family"]
            except Exception:
                skipped["block_mismatch"] += 1
                continue
            if expected_blocks > 0 and blocks != expected_blocks:
                skipped["block_mismatch"] += 1
                continue
        elif expected_blocks > 0 and blocks is not None and int(blocks) != expected_blocks:
            skipped["block_mismatch"] += 1
            continue

        triggers = [
            str(t).strip()
            for t in (row.get("trainedWords") or row.get("triggers") or [])
            if isinstance(t, str) and str(t).strip()
        ]
        exported.append(
            {
                "file": row["file"],
                "name": row.get("name") or Path(row["file"]).stem,
                "base_model": "Anima",
                "role": role,
                "content_rating": "sfw",
                "trainedWords": triggers,
                "strength_default": row.get("strength_default"),
                "blocks": int(blocks) if blocks is not None else None,
                "adapter_family": adapter_family,
                "has_meta": True,
            }
        )

    exported.sort(key=lambda r: (r["role"], r["file"].lower()))
    payload = {
        "schema": "comfyui.blindbox_draft.curated_rack/v1",
        "rating_policy": "sfw_only",
        "base_model": "Anima",
        "expected_blocks": expected_blocks,
        "count": len(exported),
        "loras": exported,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    by_role: dict[str, int] = {}
    for item in exported:
        by_role[item["role"]] = by_role.get(item["role"], 0) + 1
    return {"exported": len(exported), "by_role": by_role, "skipped": skipped, "out": str(out_json)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Export SFW Anima curated rack JSON from an adjudicated catalog")
    parser.add_argument("--source", type=Path, required=True, help="Path to adjudicated LoRA catalog JSON")
    parser.add_argument("--out", type=Path, required=True, help="Output path for exported SFW rack JSON")
    parser.add_argument(
        "--loras-root",
        type=Path,
        default=None,
        help="Optional ComfyUI loras directory to verify real safetensors header block counts",
    )
    parser.add_argument("--expected-blocks", type=int, default=28)
    args = parser.parse_args()
    summary = export_curated_sfw_anima_rack(
        args.source,
        args.out,
        loras_root=args.loras_root,
        expected_blocks=args.expected_blocks,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
