"""ComfyUI node definitions for comfyui-blindbox-draft (4 focused nodes)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .blindbox_core.dealer import deal_box, validate_deck_preflight
from .blindbox_core.lora_scanner import (
    fingerprint_curated_rack_json,
    fingerprint_lora_folder,
    load_curated_rack_json,
    scan_lora_folder,
)
from .blindbox_core.schema import LoRARack, LoRASlotSpec, SlotLocks

from .comfy_runtime.anima_batch import execute_blindbox_draft
from .comfy_runtime.enhance_runner import execute_pick_and_enhance

CATEGORY = "BlindBox Draft"


def _list_loras_safe(include_keep_draft: bool = False) -> list[str]:
    prefix = ["keep_draft", "none"] if include_keep_draft else ["none"]
    try:
        import folder_paths  # type: ignore

        return prefix + list(folder_paths.get_filename_list("loras"))
    except Exception:
        return prefix


def _list_samplers_safe() -> list[str]:
    try:
        import comfy.samplers  # type: ignore

        return list(comfy.samplers.KSampler.SAMPLERS)
    except Exception:
        return ["er_sde", "euler", "euler_ancestral", "dpmpp_2m", "res_multistep"]


def _list_schedulers_safe() -> list[str]:
    try:
        import comfy.samplers  # type: ignore

        return list(comfy.samplers.KSampler.SCHEDULERS)
    except Exception:
        return ["simple", "normal", "karras", "sgm_uniform", "beta"]


def _default_loras_roots() -> list[Path] | None:
    try:
        import folder_paths  # type: ignore

        paths = [Path(p) for p in folder_paths.get_folder_paths("loras") if Path(p).exists()]
        if paths:
            return paths
    except Exception:
        pass
    return None


def _parse_triggers_csv(text: str) -> tuple[str, ...]:
    return tuple(t.strip() for t in (text or "").split(",") if t.strip())


class BlindBoxLoRARack:
    """Node 1: Unified 4-role LoRA rack with fail-closed SFW default & 28-block guard."""

    CATEGORY = CATEGORY
    FUNCTION = "build_rack"
    RETURN_TYPES = ("LORA_RACK", "STRING")
    RETURN_NAMES = ("lora_rack", "rack_summary")

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        lora_choices = _list_loras_safe(include_keep_draft=False)
        return {
            "required": {
                "rack_source": (["folder_autoscan", "curated_json"], {"default": "folder_autoscan"}),
                "root_folder": ("STRING", {"default": "Anima", "multiline": False}),
                "rating_filter": (["sfw_only", "all"], {"default": "sfw_only"}),
                "expected_blocks": ("INT", {"default": 28, "min": 0, "max": 64, "step": 1}),
                "style_lora_mode": (["blindbox_auto", "locked", "off"], {"default": "blindbox_auto"}),
                "locked_style_lora": (lora_choices, {"default": "none"}),
                "locked_style_strength": ("FLOAT", {"default": 0.70, "min": 0.0, "max": 1.5, "step": 0.05}),
                "character_lora_mode": (["off", "locked", "blindbox_auto"], {"default": "off"}),
                "locked_char_lora": (lora_choices, {"default": "none"}),
                "locked_char_strength": ("FLOAT", {"default": 0.80, "min": 0.0, "max": 1.5, "step": 0.05}),
                "concept_lora_mode": (["blindbox_auto", "locked", "off"], {"default": "blindbox_auto"}),
                "locked_concept_lora": (lora_choices, {"default": "none"}),
                "locked_concept_strength": ("FLOAT", {"default": 0.70, "min": 0.0, "max": 1.5, "step": 0.05}),
                "outfit_lora_mode": (["off", "locked", "blindbox_auto"], {"default": "off"}),
                "locked_outfit_lora": (lora_choices, {"default": "none"}),
                "locked_outfit_strength": ("FLOAT", {"default": 0.75, "min": 0.0, "max": 1.5, "step": 0.05}),
            },
            "optional": {
                "custom_rack_json": ("STRING", {"default": "", "multiline": False}),
                "locked_char_triggers": ("STRING", {"default": "", "multiline": False}),
                "include_filter": ("STRING", {"default": "", "multiline": False}),
                "exclude_filter": ("STRING", {"default": "", "multiline": False}),
                "base_model_filter": ("STRING", {"default": "anima", "multiline": False}),
            },
        }

    @classmethod
    def _assemble_specs(
        cls,
        style_lora_mode: str,
        locked_style_lora: str,
        locked_style_strength: float,
        character_lora_mode: str,
        locked_char_lora: str,
        locked_char_strength: float,
        locked_char_triggers: str,
        concept_lora_mode: str,
        locked_concept_lora: str,
        locked_concept_strength: float,
        outfit_lora_mode: str,
        locked_outfit_lora: str,
        locked_outfit_strength: float,
    ) -> dict[str, LoRASlotSpec]:
        return {
            "style": LoRASlotSpec(
                mode=style_lora_mode,
                locked_file="" if locked_style_lora == "none" else locked_style_lora,
                locked_strength=float(locked_style_strength),
            ),
            "character": LoRASlotSpec(
                mode=character_lora_mode,
                locked_file="" if locked_char_lora == "none" else locked_char_lora,
                locked_strength=float(locked_char_strength),
                locked_triggers=_parse_triggers_csv(locked_char_triggers),
            ),
            "concept_action": LoRASlotSpec(
                mode=concept_lora_mode,
                locked_file="" if locked_concept_lora == "none" else locked_concept_lora,
                locked_strength=float(locked_concept_strength),
            ),
            "outfit": LoRASlotSpec(
                mode=outfit_lora_mode,
                locked_file="" if locked_outfit_lora == "none" else locked_outfit_lora,
                locked_strength=float(locked_outfit_strength),
            ),
        }

    def _load(
        self,
        *,
        rack_source: str,
        root_folder: str,
        rating_filter: str,
        expected_blocks: int,
        role_specs: dict[str, LoRASlotSpec],
        custom_rack_json: str,
        include_filter: str,
        exclude_filter: str,
        base_model_filter: str,
        loras_root_override: Path | None = None,
    ) -> LoRARack:
        loras_roots: Path | list[Path] | None = (
            loras_root_override if loras_root_override is not None else _default_loras_roots()
        )
        if rack_source == "curated_json" or (custom_rack_json and custom_rack_json.strip()):
            if not custom_rack_json or not custom_rack_json.strip():
                raise ValueError("rack_source='curated_json' requires a non-empty custom_rack_json path or JSON string.")
            return load_curated_rack_json(
                custom_rack_json.strip(),
                base_model_filter=base_model_filter,
                rating_filter=rating_filter,
                expected_blocks=int(expected_blocks),
                role_specs=role_specs,
                include_filter=include_filter,
                exclude_filter=exclude_filter,
                loras_root=loras_roots,
            )

        return scan_lora_folder(
            loras_roots or Path("."),
            subfolder=root_folder.strip(),
            rating_filter=rating_filter,
            expected_blocks=int(expected_blocks),
            role_specs=role_specs,
            include_filter=include_filter,
            exclude_filter=exclude_filter,
            inspect_headers=True,
        )

    @classmethod
    def IS_CHANGED(cls, **kwargs: Any) -> str:
        # Digest safetensors + adjacent .metadata.json mtimes / curated JSON mtime via
        # stat-only fingerprinting so queue validation never opens .safetensors files.
        try:
            rack_source = kwargs.get("rack_source", "folder_autoscan")
            root_folder = kwargs.get("root_folder", "Anima")
            rating_filter = kwargs.get("rating_filter", "sfw_only")
            expected_blocks = int(kwargs.get("expected_blocks", 28))
            custom_rack_json = kwargs.get("custom_rack_json", "")
            include_filter = kwargs.get("include_filter", "")
            exclude_filter = kwargs.get("exclude_filter", "")
            base_model_filter = kwargs.get("base_model_filter", "anima")
            loras_roots = _default_loras_roots()

            if rack_source == "curated_json" or (custom_rack_json and custom_rack_json.strip()):
                if not custom_rack_json or not custom_rack_json.strip():
                    raise ValueError(
                        "rack_source='curated_json' requires a non-empty custom_rack_json path or JSON string."
                    )
                return fingerprint_curated_rack_json(
                    custom_rack_json.strip(),
                    base_model_filter=base_model_filter,
                    rating_filter=rating_filter,
                    expected_blocks=expected_blocks,
                    include_filter=include_filter,
                    exclude_filter=exclude_filter,
                    loras_root=loras_roots,
                )

            return fingerprint_lora_folder(
                loras_roots or Path("."),
                subfolder=root_folder.strip(),
                rating_filter=rating_filter,
                expected_blocks=expected_blocks,
                include_filter=include_filter,
                exclude_filter=exclude_filter,
            )
        except Exception:
            return "error"

    def build_rack(
        self,
        rack_source: str,
        root_folder: str,
        rating_filter: str,
        expected_blocks: int,
        style_lora_mode: str,
        locked_style_lora: str,
        locked_style_strength: float,
        character_lora_mode: str,
        locked_char_lora: str,
        locked_char_strength: float,
        concept_lora_mode: str,
        locked_concept_lora: str,
        locked_concept_strength: float,
        outfit_lora_mode: str,
        locked_outfit_lora: str,
        locked_outfit_strength: float,
        custom_rack_json: str = "",
        locked_char_triggers: str = "",
        include_filter: str = "",
        exclude_filter: str = "",
        base_model_filter: str = "anima",
    ) -> tuple[LoRARack, str]:
        specs = self._assemble_specs(
            style_lora_mode,
            locked_style_lora,
            locked_style_strength,
            character_lora_mode,
            locked_char_lora,
            locked_char_strength,
            locked_char_triggers,
            concept_lora_mode,
            locked_concept_lora,
            locked_concept_strength,
            outfit_lora_mode,
            locked_outfit_lora,
            locked_outfit_strength,
        )
        rack = self._load(
            rack_source=rack_source,
            root_folder=root_folder,
            rating_filter=rating_filter,
            expected_blocks=expected_blocks,
            role_specs=specs,
            custom_rack_json=custom_rack_json,
            include_filter=include_filter,
            exclude_filter=exclude_filter,
            base_model_filter=base_model_filter,
        )
        summary = json.dumps(
            {
                "source": rack.source,
                "rating_filter": rack.rating_filter,
                "expected_blocks": rack.expected_blocks,
                "pool_counts": {k: len(v) for k, v in rack.pools.items()},
                "exclusion_stats": rack.exclusion_stats,
                "fingerprint": rack.fingerprint,
            },
            indent=2,
            ensure_ascii=False,
        )
        return rack, summary


class BlindBoxPromptDeck:
    """Node 2: Single-knob (0-100 chaos) deterministic blind-box dealer."""

    CATEGORY = CATEGORY
    FUNCTION = "deal"
    RETURN_TYPES = ("DRAFT_DECK", "STRING")
    RETURN_NAMES = ("deck", "deck_preview_json")

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "subject_prompt": ("STRING", {"default": "1girl, anime illustration", "multiline": True}),
                "chaos": ("INT", {"default": 65, "min": 0, "max": 100, "step": 1}),
                "count": ("INT", {"default": 32, "min": 4, "max": 32, "step": 4}),
                "box_seed": ("INT", {"default": 42, "min": 0, "max": 2147483647}),
                "style_source": (["lora_and_tags", "lora_only", "tags_only"], {"default": "lora_and_tags"}),
                "lock_style": ("BOOLEAN", {"default": False}),
                "lock_character": ("BOOLEAN", {"default": False}),
                "lock_outfit": ("BOOLEAN", {"default": False}),
                "lock_scene": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "lora_rack": ("LORA_RACK",),
                "style_override": ("STRING", {"default": "", "multiline": False}),
                "character_override": ("STRING", {"default": "", "multiline": False}),
                "outfit_override": ("STRING", {"default": "", "multiline": False}),
                "scene_override": ("STRING", {"default": "", "multiline": False}),
                "extra_negative": ("STRING", {"default": "", "multiline": False}),
                "lora_groups_override": ("INT", {"default": 0, "min": 0, "max": 16, "step": 1}),
                "micro_batch_hint": ("INT", {"default": 4, "min": 1, "max": 8, "step": 1}),
            },
        }

    def deal(
        self,
        subject_prompt: str,
        chaos: int,
        count: int,
        box_seed: int,
        style_source: str,
        lock_style: bool,
        lock_character: bool,
        lock_outfit: bool,
        lock_scene: bool,
        lora_rack: LoRARack | None = None,
        style_override: str = "",
        character_override: str = "",
        outfit_override: str = "",
        scene_override: str = "",
        extra_negative: str = "",
        lora_groups_override: int = 0,
        micro_batch_hint: int = 4,
    ) -> tuple[Any, str]:
        locks = SlotLocks(
            lock_style=bool(lock_style),
            style_override=style_override or "",
            lock_character=bool(lock_character),
            character_override=character_override or "",
            lock_outfit=bool(lock_outfit),
            outfit_override=outfit_override or "",
            lock_scene=bool(lock_scene),
            scene_override=scene_override or "",
        )
        deck = deal_box(
            subject_prompt=subject_prompt,
            chaos=int(chaos),
            count=int(count),
            box_seed=int(box_seed),
            locks=locks,
            style_source=style_source,
            lora_rack=lora_rack,
            micro_batch=int(micro_batch_hint),
            lora_groups_override=int(lora_groups_override),
            extra_negative=extra_negative or "",
        )
        validate_deck_preflight(deck)
        preview = {
            "chaos": deck.chaos,
            "count": deck.count,
            "groups": [{"id": g.group_id, "label": g.label, "cards": len(g.card_indices)} for g in deck.groups],
            "unique_dynamic_loras": len(deck.unique_dynamic_lora_files),
            "warnings": list(deck.warnings),
            "sample_cards": [
                {
                    "tile": c.slot_idx + 1,
                    "rarity": c.rarity_bucket,
                    "wildcard": c.is_wildcard,
                    "prompt": c.prompt,
                }
                for c in sorted(deck.cards, key=lambda x: x.slot_idx)[:4]
            ],
        }
        return deck, json.dumps(preview, indent=2, ensure_ascii=False)


class AnimaMultiPromptBatchDraft:
    """Node 3: True multi-prompt micro_batch=4 draft executor with 32-tile live UI wall."""

    CATEGORY = CATEGORY
    FUNCTION = "generate_drafts"
    OUTPUT_NODE = True
    RETURN_TYPES = ("IMAGE", "DRAFT_BUNDLE", "STRING")
    RETURN_NAMES = ("images", "bundle", "run_id")

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        lora_choices = _list_loras_safe(include_keep_draft=False)
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "deck": ("DRAFT_DECK",),
                "turbo_lora": (lora_choices, {"default": "none"}),
                "turbo_strength": ("FLOAT", {"default": 0.90, "min": 0.0, "max": 1.5, "step": 0.05}),
                "width": ("INT", {"default": 576, "min": 256, "max": 1536, "step": 64}),
                "height": ("INT", {"default": 768, "min": 256, "max": 1536, "step": 64}),
                "steps": ("INT", {"default": 6, "min": 4, "max": 30, "step": 1}),
                "sampler_name": (_list_samplers_safe(), {"default": "er_sde"}),
                "scheduler": (_list_schedulers_safe(), {"default": "simple"}),
                "micro_batch": ("INT", {"default": 4, "min": 1, "max": 8, "step": 1}),
                "preview_every_n_steps": ("INT", {"default": 2, "min": 0, "max": 6, "step": 1}),
            },
            "optional": {
                "wall_decode_mode": (
                    ["auto_fast_wall", "fast_latent_wall", "full_vae_each_batch"],
                    {"default": "auto_fast_wall"},
                ),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
            },
        }

    def generate_drafts(
        self,
        model: Any,
        clip: Any,
        vae: Any,
        deck: Any,
        turbo_lora: str,
        turbo_strength: float,
        width: int,
        height: int,
        steps: int,
        sampler_name: str,
        scheduler: str,
        micro_batch: int,
        preview_every_n_steps: int,
        wall_decode_mode: str = "auto_fast_wall",
        unique_id: str | None = None,
    ) -> dict[str, Any]:
        images, bundle, run_id = execute_blindbox_draft(
            model=model,
            clip=clip,
            vae=vae,
            deck=deck,
            turbo_lora=turbo_lora,
            turbo_strength=float(turbo_strength),
            width=int(width),
            height=int(height),
            steps=int(steps),
            sampler_name=sampler_name,
            scheduler=scheduler,
            micro_batch=int(micro_batch),
            preview_every_n_steps=int(preview_every_n_steps),
            wall_decode_mode=wall_decode_mode,
            node_id=unique_id,
        )
        return {
            "ui": {
                "run_id": [run_id],
                "count": [deck.count],
                "elapsed_s": [bundle["metrics"]["elapsed_s"]],
            },
            "result": (images, bundle, run_id),
        }


class BlindBoxPreviewWall:
    """Dedicated pure-visual 32-tile progressive preview wall (decoupled from parameters)."""

    CATEGORY = CATEGORY
    FUNCTION = "passthrough"
    OUTPUT_NODE = True
    RETURN_TYPES = ("DRAFT_BUNDLE", "IMAGE", "STRING")
    RETURN_NAMES = ("bundle", "images", "run_id")

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {},
            "optional": {
                "bundle": ("DRAFT_BUNDLE",),
                "images": ("IMAGE",),
                "run_id": ("STRING", {"forceInput": True}),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
            },
        }

    def passthrough(
        self,
        bundle: Any = None,
        images: Any = None,
        run_id: str = "",
        unique_id: str | None = None,
    ) -> dict[str, Any]:
        resolved_run_id = run_id or (bundle.get("run_id", "") if isinstance(bundle, dict) else "")
        count = 0
        elapsed_s = 0.0
        if isinstance(bundle, dict):
            deck = bundle.get("deck")
            count = getattr(deck, "count", 0)
            elapsed_s = float((bundle.get("metrics") or {}).get("elapsed_s", 0.0))
        return {
            "ui": {
                "run_id": [resolved_run_id],
                "count": [count],
                "elapsed_s": [elapsed_s],
            },
            "result": (bundle, images, resolved_run_id),
        }


class DraftPickAndEnhance:
    """Node 4: Pick tile(s) from live bundle OR post-abort run_id and Enhance (Strict / Creative)."""

    CATEGORY = CATEGORY
    FUNCTION = "enhance"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("enhanced_images", "selected_dna_json")

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        lora_override_choices = _list_loras_safe(include_keep_draft=True)
        turbo_choices = _list_loras_safe(include_keep_draft=False)
        return {
            "required": {
                "model_refine": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "selected_indices": ("STRING", {"default": "1", "multiline": False}),
                "enhance_mode": (
                    ["strict_quality", "strict_turbo", "creative_reimagine", "steppe_instant_2x"],
                    {"default": "strict_quality"},
                ),
                "target_width": ("INT", {"default": 896, "min": 512, "max": 2048, "step": 64}),
                "target_height": ("INT", {"default": 1152, "min": 512, "max": 2048, "step": 64}),
                "denoise": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.02}),
                "steps": ("INT", {"default": 0, "min": 0, "max": 50, "step": 1}),
                "cfg": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 12.0, "step": 0.25}),
                "variation_count": ("INT", {"default": 1, "min": 1, "max": 4, "step": 1}),
                "sampler_name": (_list_samplers_safe(), {"default": "er_sde"}),
                "scheduler": (_list_schedulers_safe(), {"default": "simple"}),
            },
            "optional": {
                "bundle": ("DRAFT_BUNDLE",),
                "run_id_fallback": ("STRING", {"default": "", "multiline": False}),
                "turbo_lora_for_strict_turbo": (turbo_choices, {"default": "none"}),
                "turbo_strength": ("FLOAT", {"default": 0.90, "min": 0.0, "max": 1.5, "step": 0.05}),
                "override_style_lora": (lora_override_choices, {"default": "keep_draft"}),
                "override_style_strength": ("FLOAT", {"default": 0.65, "min": 0.0, "max": 1.5, "step": 0.05}),
                "char_lora_override": (lora_override_choices, {"default": "keep_draft"}),
                "char_lora_strength": ("FLOAT", {"default": 0.80, "min": 0.0, "max": 1.5, "step": 0.05}),
                "char_lora_end_percent": ("FLOAT", {"default": 0.65, "min": 0.1, "max": 1.0, "step": 0.05}),
                "extra_prompt_append": ("STRING", {"default": "", "multiline": True}),
                "steppe_upscaler": ("STEPPE_UPSCALER",),
                "steppe_hff": ("FLOAT", {"default": 0.65, "min": 0.0, "max": 1.0, "step": 0.05}),
            },
        }

    def enhance(
        self,
        model_refine: Any,
        clip: Any,
        vae: Any,
        selected_indices: str,
        enhance_mode: str,
        target_width: int,
        target_height: int,
        denoise: float,
        steps: int,
        cfg: float,
        variation_count: int,
        sampler_name: str,
        scheduler: str,
        bundle: dict[str, Any] | None = None,
        run_id_fallback: str = "",
        turbo_lora_for_strict_turbo: str = "none",
        turbo_strength: float = 0.90,
        override_style_lora: str = "keep_draft",
        override_style_strength: float = 0.65,
        char_lora_override: str = "keep_draft",
        char_lora_strength: float = 0.80,
        char_lora_end_percent: float = 0.65,
        extra_prompt_append: str = "",
        steppe_upscaler: Any = None,
        steppe_hff: float = 0.65,
    ) -> tuple[Any, str]:
        return execute_pick_and_enhance(
            selected_indices=selected_indices,
            model_refine=model_refine,
            clip=clip,
            vae=vae,
            bundle=bundle,
            run_id_fallback=run_id_fallback,
            enhance_mode=enhance_mode,
            target_width=int(target_width),
            target_height=int(target_height),
            denoise=float(denoise),
            steps=int(steps),
            cfg=float(cfg),
            variation_count=int(variation_count),
            sampler_name=sampler_name,
            scheduler=scheduler,
            turbo_lora_for_strict_turbo=turbo_lora_for_strict_turbo,
            turbo_strength=float(turbo_strength),
            override_style_lora=override_style_lora,
            override_style_strength=float(override_style_strength),
            char_lora_override=char_lora_override,
            char_lora_strength=float(char_lora_strength),
            char_lora_end_percent=float(char_lora_end_percent),
            extra_prompt_append=extra_prompt_append,
            steppe_upscaler=steppe_upscaler,
            steppe_hff=float(steppe_hff),
        )


NODE_CLASS_MAPPINGS = {
    "BlindBoxLoRARack": BlindBoxLoRARack,
    "BlindBoxPromptDeck": BlindBoxPromptDeck,
    "AnimaMultiPromptBatchDraft": AnimaMultiPromptBatchDraft,
    "BlindBoxPreviewWall": BlindBoxPreviewWall,
    "DraftPickAndEnhance": DraftPickAndEnhance,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BlindBoxLoRARack": "BlindBox LoRA Rack (4-Role)",
    "BlindBoxPromptDeck": "BlindBox Prompt Deck (0-100 Chaos)",
    "AnimaMultiPromptBatchDraft": "Anima BlindBox Batch Draft (Sampler)",
    "BlindBoxPreviewWall": "BlindBox 32-Tile Preview Wall",
    "DraftPickAndEnhance": "Draft Pick & Enhance (Strict / Creative)",
}
