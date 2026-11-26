#!/usr/bin/env python3
"""Generate clean public ComfyUI API (.api.json) and LiteGraph UI (.ui.json) workflows."""

from __future__ import annotations

import json
from pathlib import Path

WORKFLOWS_DIR = Path(__file__).resolve().parents[1] / "workflows"


def _make_ui_workflow(nodes_spec: list[dict], links_spec: list[list], title: str) -> dict:
    last_node_id = max(n["id"] for n in nodes_spec)
    last_link_id = max((lk[0] for lk in links_spec), default=0)
    return {
        "last_node_id": last_node_id,
        "last_link_id": last_link_id,
        "nodes": nodes_spec,
        "links": links_spec,
        "groups": [],
        "config": {},
        "extra": {
            "ds": {"scale": 0.85, "offset": [40, 40]},
            "workflow_title": title,
            "generated_by": "comfyui-blindbox-draft",
        },
        "version": 0.4,
    }


def build_workflow_01() -> tuple[dict, dict]:
    """Workflow 01: Full 32-Card Anima Blind-Box Draft + Dual-Intent Enhance (public zero-private-path)."""
    api = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "anima-base-v1.0.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_06b_base.safetensors", "type": "stable_diffusion", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
        "4": {
            "class_type": "BlindBoxLoRARack",
            "inputs": {
                "rack_source": "folder_autoscan",
                "root_folder": "Anima",
                "rating_filter": "sfw_only",
                "expected_blocks": 28,
                "style_lora_mode": "blindbox_auto",
                "locked_style_lora": "none",
                "locked_style_strength": 0.70,
                "character_lora_mode": "off",
                "locked_char_lora": "none",
                "locked_char_strength": 0.80,
                "concept_lora_mode": "off",
                "locked_concept_lora": "none",
                "locked_concept_strength": 0.70,
                "outfit_lora_mode": "off",
                "locked_outfit_lora": "none",
                "locked_outfit_strength": 0.75,
                "custom_rack_json": "",
                "locked_char_triggers": "",
                "include_filter": "",
                "exclude_filter": "",
                "base_model_filter": "anima",
            },
        },
        "5": {
            "class_type": "BlindBoxPromptDeck",
            "inputs": {
                "subject_prompt": "1girl, anime illustration",
                "chaos": 70,
                "count": 32,
                "box_seed": 20261126,
                "style_source": "lora_and_tags",
                "lock_style": False,
                "lock_character": False,
                "lock_outfit": False,
                "lock_scene": False,
                "lora_rack": ["4", 0],
                "style_override": "",
                "character_override": "",
                "outfit_override": "",
                "scene_override": "",
                "extra_negative": "",
                "lora_groups_override": 0,
                "micro_batch_hint": 4,
            },
        },
        "6": {
            "class_type": "AnimaMultiPromptBatchDraft",
            "inputs": {
                "model": ["1", 0],
                "clip": ["2", 0],
                "vae": ["3", 0],
                "deck": ["5", 0],
                "turbo_lora": "Anima/turbo/AnimaTurboBase11_v1.safetensors",
                "turbo_strength": 0.90,
                "width": 576,
                "height": 768,
                "steps": 6,
                "sampler_name": "er_sde",
                "scheduler": "simple",
                "micro_batch": 4,
                "preview_every_n_steps": 2,
                "wall_decode_mode": "auto_fast_wall",
            },
        },
        "9": {
            "class_type": "BlindBoxPreviewWall",
            "inputs": {
                "bundle": ["6", 1],
                "images": ["6", 0],
                "run_id": ["6", 2],
            },
        },
        "7": {
            "class_type": "DraftPickAndEnhance",
            "inputs": {
                "model_refine": ["1", 0],
                "clip": ["2", 0],
                "vae": ["3", 0],
                "selected_indices": "1",
                "enhance_mode": "strict_quality",
                "target_width": 896,
                "target_height": 1152,
                "denoise": 0.0,
                "steps": 0,
                "cfg": 0.0,
                "variation_count": 1,
                "sampler_name": "er_sde",
                "scheduler": "simple",
                "bundle": ["9", 0],
                "run_id_fallback": "",
                "turbo_lora_for_strict_turbo": "Anima/turbo/AnimaTurboBase11_v1.safetensors",
                "turbo_strength": 0.90,
                "override_style_lora": "keep_draft",
                "override_style_strength": 0.65,
                "char_lora_override": "keep_draft",
                "char_lora_strength": 0.80,
                "char_lora_end_percent": 0.65,
                "extra_prompt_append": "",
                "steppe_hff": 0.65,
            },
        },
        "8": {"class_type": "SaveImage", "inputs": {"images": ["7", 0], "filename_prefix": "blindbox_enhanced"}},
    }

    links = [
        [1, 1, 0, 6, 0, "MODEL"],
        [2, 2, 0, 6, 1, "CLIP"],
        [3, 3, 0, 6, 2, "VAE"],
        [4, 4, 0, 5, 0, "LORA_RACK"],
        [5, 5, 0, 6, 3, "DRAFT_DECK"],
        [6, 1, 0, 7, 0, "MODEL"],
        [7, 2, 0, 7, 1, "CLIP"],
        [8, 3, 0, 7, 2, "VAE"],
        [9, 6, 1, 9, 0, "DRAFT_BUNDLE"],
        [10, 7, 0, 8, 0, "IMAGE"],
        [11, 6, 0, 9, 1, "IMAGE"],
        [12, 6, 2, 9, 2, "STRING"],
        [13, 9, 0, 7, 3, "DRAFT_BUNDLE"],
    ]

    ui_nodes = [
        {
            "id": 1, "type": "UNETLoader", "pos": [40, 60], "size": [320, 82], "flags": {}, "order": 0, "mode": 0,
            "outputs": [{"name": "MODEL", "type": "MODEL", "links": [1, 6], "slot_index": 0}],
            "properties": {"Node name for S&R": "UNETLoader"},
            "widgets_values": ["anima-base-v1.0.safetensors", "default"],
        },
        {
            "id": 2, "type": "CLIPLoader", "pos": [40, 180], "size": [320, 106], "flags": {}, "order": 1, "mode": 0,
            "outputs": [{"name": "CLIP", "type": "CLIP", "links": [2, 7], "slot_index": 0}],
            "properties": {"Node name for S&R": "CLIPLoader"},
            "widgets_values": ["qwen_3_06b_base.safetensors", "stable_diffusion", "default"],
        },
        {
            "id": 3, "type": "VAELoader", "pos": [40, 320], "size": [320, 58], "flags": {}, "order": 2, "mode": 0,
            "outputs": [{"name": "VAE", "type": "VAE", "links": [3, 8], "slot_index": 0}],
            "properties": {"Node name for S&R": "VAELoader"},
            "widgets_values": ["qwen_image_vae.safetensors"],
        },
        {
            "id": 4, "type": "BlindBoxLoRARack", "pos": [40, 420], "size": [340, 520], "flags": {}, "order": 3, "mode": 0,
            "outputs": [
                {"name": "lora_rack", "type": "LORA_RACK", "links": [4], "slot_index": 0},
                {"name": "rack_summary", "type": "STRING", "links": [], "slot_index": 1},
            ],
            "properties": {"Node name for S&R": "BlindBoxLoRARack"},
            "widgets_values": [
                "folder_autoscan", "Anima", "sfw_only", 28,
                "blindbox_auto", "none", 0.70,
                "off", "none", 0.80,
                "off", "none", 0.70,
                "off", "none", 0.75,
                "", "", "", "", "anima",
            ],
        },
        {
            "id": 5, "type": "BlindBoxPromptDeck", "pos": [420, 360], "size": [340, 480], "flags": {}, "order": 4, "mode": 0,
            "inputs": [{"name": "lora_rack", "type": "LORA_RACK", "link": 4}],
            "outputs": [
                {"name": "deck", "type": "DRAFT_DECK", "links": [5], "slot_index": 0},
                {"name": "deck_preview_json", "type": "STRING", "links": [], "slot_index": 1},
            ],
            "properties": {"Node name for S&R": "BlindBoxPromptDeck"},
            "widgets_values": [
                "1girl, anime illustration", 70, 32, 20261126, "lora_and_tags",
                False, False, False, False,
                "", "", "", "", "", 0, 4,
            ],
        },
        {
            "id": 6, "type": "AnimaMultiPromptBatchDraft", "pos": [800, 60], "size": [380, 380], "flags": {}, "order": 5, "mode": 0,
            "inputs": [
                {"name": "model", "type": "MODEL", "link": 1},
                {"name": "clip", "type": "CLIP", "link": 2},
                {"name": "vae", "type": "VAE", "link": 3},
                {"name": "deck", "type": "DRAFT_DECK", "link": 5},
            ],
            "outputs": [
                {"name": "images", "type": "IMAGE", "links": [11], "slot_index": 0},
                {"name": "bundle", "type": "DRAFT_BUNDLE", "links": [9], "slot_index": 1},
                {"name": "run_id", "type": "STRING", "links": [12], "slot_index": 2},
            ],
            "properties": {"Node name for S&R": "AnimaMultiPromptBatchDraft"},
            "widgets_values": [
                "Anima/turbo/AnimaTurboBase11_v1.safetensors", 0.90, 576, 768, 6, "er_sde", "simple", 4, 2, "auto_fast_wall",
            ],
        },
        {
            "id": 9, "type": "BlindBoxPreviewWall", "pos": [1240, 60], "size": [1200, 880], "flags": {}, "order": 6, "mode": 0,
            "inputs": [
                {"name": "bundle", "type": "DRAFT_BUNDLE", "link": 9},
                {"name": "images", "type": "IMAGE", "link": 11},
                {"name": "run_id", "type": "STRING", "link": 12},
            ],
            "outputs": [
                {"name": "bundle", "type": "DRAFT_BUNDLE", "links": [13], "slot_index": 0},
                {"name": "images", "type": "IMAGE", "links": [], "slot_index": 1},
                {"name": "run_id", "type": "STRING", "links": [], "slot_index": 2},
            ],
            "properties": {"Node name for S&R": "BlindBoxPreviewWall"},
            "widgets_values": [],
        },
        {
            "id": 7, "type": "DraftPickAndEnhance", "pos": [2500, 60], "size": [360, 580], "flags": {}, "order": 7, "mode": 0,
            "inputs": [
                {"name": "model_refine", "type": "MODEL", "link": 6},
                {"name": "clip", "type": "CLIP", "link": 7},
                {"name": "vae", "type": "VAE", "link": 8},
                {"name": "bundle", "type": "DRAFT_BUNDLE", "link": 13},
                {"name": "steppe_upscaler", "type": "STEPPE_UPSCALER", "link": None},
            ],
            "outputs": [
                {"name": "enhanced_images", "type": "IMAGE", "links": [10], "slot_index": 0},
                {"name": "selected_dna_json", "type": "STRING", "links": [], "slot_index": 1},
            ],
            "properties": {"Node name for S&R": "DraftPickAndEnhance"},
            "widgets_values": [
                "1", "strict_quality", 896, 1152, 0.0, 0, 0.0, 1, "er_sde", "simple",
                "", "Anima/turbo/AnimaTurboBase11_v1.safetensors", 0.90,
                "keep_draft", 0.65, "keep_draft", 0.80, 0.65, "", 0.65,
            ],
        },
        {
            "id": 8, "type": "SaveImage", "pos": [2920, 60], "size": [380, 460], "flags": {}, "order": 8, "mode": 0,
            "inputs": [{"name": "images", "type": "IMAGE", "link": 10}],
            "properties": {"Node name for S&R": "SaveImage"},
            "widgets_values": ["blindbox_enhanced"],
        },
    ]
    return api, _make_ui_workflow(ui_nodes, links, "01 — Anima Blind-Box 32-Card Draft & Enhance")


def build_workflow_02() -> tuple[dict, dict]:
    """Workflow 02: Locked Character + 8-Group Style LoRA Blind-Box Showdown."""
    api, ui = build_workflow_01()
    api["4"]["inputs"]["character_lora_mode"] = "locked"
    api["4"]["inputs"]["locked_char_lora"] = "Anima/character/YOUR_CHARACTER_LORA.safetensors"
    api["5"]["inputs"]["chaos"] = 75
    api["5"]["inputs"]["count"] = 24
    api["5"]["inputs"]["lock_character"] = True
    api["5"]["inputs"]["character_override"] = "1girl, solo, silver bob hair, amber eyes"
    api["7"]["inputs"]["enhance_mode"] = "creative_reimagine"
    api["7"]["inputs"]["variation_count"] = 2

    # Mirror edits in LiteGraph UI widgets
    ui["extra"]["workflow_title"] = "02 — Anima Character Lock × Style LoRA Blind-Box Showdown"
    for n in ui["nodes"]:
        if n["id"] == 4:
            n["widgets_values"][7] = "locked"
            n["widgets_values"][8] = "Anima/character/YOUR_CHARACTER_LORA.safetensors"
        elif n["id"] == 5:
            n["widgets_values"][1] = 75
            n["widgets_values"][2] = 24
            n["widgets_values"][6] = True
            n["widgets_values"][10] = "1girl, solo, silver bob hair, amber eyes"
        elif n["id"] == 7:
            n["widgets_values"][1] = "creative_reimagine"
            n["widgets_values"][7] = 2
    return api, ui


def main() -> int:
    WORKFLOWS_DIR.mkdir(parents=True, exist_ok=True)
    for stem, builder in (
        ("01_anima_blindbox_32_draft_and_enhance", build_workflow_01),
        ("02_anima_char_lock_style_lora_showdown", build_workflow_02),
    ):
        api, ui = builder()
        (WORKFLOWS_DIR / f"{stem}.api.json").write_text(json.dumps(api, indent=2, ensure_ascii=False), encoding="utf-8")
        (WORKFLOWS_DIR / f"{stem}.ui.json").write_text(json.dumps(ui, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote 4 workflow files into {WORKFLOWS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
