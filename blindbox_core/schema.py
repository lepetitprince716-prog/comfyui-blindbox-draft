"""Typed data structures for comfyui-blindbox-draft.

Pure standard-library dataclasses so the core blind-box dealer, LoRA rack
scanner, and unit tests run anywhere without PyTorch or ComfyUI installed.
"""

from __future__ import annotations

import base64
import json
from dataclasses import asdict, dataclass, field
from typing import Any

LORA_ROLES = ("style", "character", "concept_action", "outfit")
RARITY_TIERS = ("N", "R", "SR", "SSR")
VISUAL_AXES = (
    "finish_family",
    "framing_camera",
    "lighting_palette",
    "pose_silhouette",
    "character_silhouette",
)


@dataclass(frozen=True)
class VocabCard:
    """Single prompt fragment annotated with macroscopic visual coordinates."""

    id: str
    slot: str  # "style" | "character" | "outfit" | "scene"
    prompt: str
    rarity: str  # "N" | "R" | "SR" | "SSR"
    axes: dict[str, str] = field(default_factory=dict)
    conflicts: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    weight: float = 1.0


@dataclass(frozen=True)
class LoRAEntry:
    """Normalized LoRA asset record produced by curated JSON or folder scan."""

    file: str  # ComfyUI-relative LoRA path (e.g. "Anima\\style\\foo.safetensors")
    name: str
    role: str  # "style" | "character" | "concept_action" | "outfit" | "unclassified"
    triggers: tuple[str, ...] = ()
    strength_default: float = 0.75
    rating: str = "unknown"  # "sfw" | "nsfw" | "unknown"
    blocks: int | None = None  # 28 | 40 | 52 | None
    adapter_family: str = "lora"  # "lora" | "lokr" | "loha" | "oft" | "boft"
    finish_family: str | None = None
    favorite: bool = False
    exclude: bool = False
    has_metadata: bool = False


@dataclass(frozen=True)
class LoRASlotSpec:
    """Per-role user configuration on BlindBoxLoRARack."""

    mode: str = "off"  # "off" | "locked" | "blindbox_auto"
    locked_file: str = ""
    locked_strength: float = 0.75
    locked_triggers: tuple[str, ...] = ()


@dataclass(frozen=True)
class LoRARack:
    """Validated multi-role LoRA rack ready for the blind-box dealer."""

    source: str  # "curated_json" | "folder_autoscan"
    rating_filter: str  # "sfw_only" | "all"
    expected_blocks: int
    role_specs: dict[str, LoRASlotSpec]
    pools: dict[str, tuple[LoRAEntry, ...]]
    exclusion_stats: dict[str, int] = field(default_factory=dict)
    fingerprint: str = ""


@dataclass(frozen=True)
class MountedLoRA:
    """Concrete LoRA mounted on a card/group after weight-budget normalization."""

    file: str
    name: str
    role: str
    raw_strength: float
    effective_strength: float
    locked: bool = False
    triggers: tuple[str, ...] = ()


@dataclass(frozen=True)
class SlotLocks:
    """Per-slot lock switches and optional explicit override fragments."""

    lock_style: bool = False
    style_override: str = ""
    lock_character: bool = False
    character_override: str = ""
    lock_outfit: bool = False
    outfit_override: str = ""
    lock_scene: bool = False
    scene_override: str = ""


@dataclass(frozen=True)
class ChaosProfile:
    """Resolved internal parameters mapped deterministically from chaos 0..100."""

    chaos: int
    rarity_weights: dict[str, float]
    lora_groups: int
    concept_lora_prob: float
    dual_style_hybrid_prob: float
    repulsion_lambda: float
    wildcard_count: int
    shift_min: float
    shift_max: float


@dataclass(frozen=True)
class DraftCardSpec:
    """Complete deterministic specification of one card inside a blind-box run."""

    card_idx: int  # Generation index 0..N-1
    slot_idx: int  # Interleaved visual display slot 0..N-1 on the UI wall
    group_id: int  # LoRA co-group index 0..G-1
    seed: int
    prompt: str
    negative: str
    shift: float
    rarity_bucket: str
    is_wildcard: bool
    axes: dict[str, str]
    slot_fragments: dict[str, str]
    frozen_loras: tuple[MountedLoRA, ...]
    dynamic_loras: tuple[MountedLoRA, ...]
    warnings: tuple[str, ...] = ()

    @property
    def all_loras(self) -> tuple[MountedLoRA, ...]:
        return self.frozen_loras + self.dynamic_loras

    def to_dna_dict(self, *, box_seed: int, chaos: int, dialect: str = "anima") -> dict[str, Any]:
        return {
            "v": 1,
            "dialect": dialect,
            "box_seed": box_seed,
            "chaos": chaos,
            "card_idx": self.card_idx,
            "slot_idx": self.slot_idx,
            "group_id": self.group_id,
            "seed": self.seed,
            "shift": self.shift,
            "rarity": self.rarity_bucket,
            "wildcard": self.is_wildcard,
            "axes": dict(self.axes),
            "slots": dict(self.slot_fragments),
            "prompt": self.prompt,
            "negative": self.negative,
            "loras": [asdict(m) for m in self.all_loras],
        }

    def encode_dna_token(self, *, box_seed: int, chaos: int, dialect: str = "anima") -> str:
        raw = json.dumps(
            self.to_dna_dict(box_seed=box_seed, chaos=chaos, dialect=dialect),
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        return "BBD1:" + base64.urlsafe_b64encode(raw).decode("ascii")


@dataclass(frozen=True)
class LoRAGroupSchedule:
    """One execution group sharing an identical dynamic LoRA stack."""

    group_id: int
    stack_key: str
    dynamic_loras: tuple[MountedLoRA, ...]
    card_indices: tuple[int, ...]
    label: str


@dataclass(frozen=True)
class DraftDeck:
    """Full 4..32 card box produced by BlindBoxPromptDeck."""

    dialect: str  # "anima" | "moss"
    subject_prompt: str
    chaos: int
    count: int
    box_seed: int
    locks: SlotLocks
    profile: ChaosProfile
    frozen_loras: tuple[MountedLoRA, ...]
    groups: tuple[LoRAGroupSchedule, ...]
    cards: tuple[DraftCardSpec, ...]
    unique_dynamic_lora_files: tuple[str, ...]
    warnings: tuple[str, ...] = ()

    def to_manifest_dict(self) -> dict[str, Any]:
        return {
            "schema": "comfyui.blindbox_draft.deck/v1",
            "dialect": self.dialect,
            "subject_prompt": self.subject_prompt,
            "chaos": self.chaos,
            "count": self.count,
            "box_seed": self.box_seed,
            "locks": asdict(self.locks),
            "profile": asdict(self.profile),
            "frozen_loras": [asdict(m) for m in self.frozen_loras],
            "unique_dynamic_lora_files": list(self.unique_dynamic_lora_files),
            "groups": [
                {
                    "group_id": g.group_id,
                    "stack_key": g.stack_key,
                    "label": g.label,
                    "dynamic_loras": [asdict(m) for m in g.dynamic_loras],
                    "card_indices": list(g.card_indices),
                }
                for g in self.groups
            ],
            "cards": [
                c.to_dna_dict(box_seed=self.box_seed, chaos=self.chaos, dialect=self.dialect)
                for c in self.cards
            ],
            "warnings": list(self.warnings),
        }

    def card_by_slot(self, slot_idx: int) -> DraftCardSpec:
        for c in self.cards:
            if c.slot_idx == slot_idx:
                return c
        raise KeyError(f"slot_idx {slot_idx} not found in deck")


def decode_dna_token(token: str) -> dict[str, Any]:
    """Decode a compact BBD1:... token back into its recipe dict."""
    if not token.startswith("BBD1:"):
        raise ValueError("Unsupported Box DNA token prefix (expected BBD1:)")
    raw = base64.urlsafe_b64decode(token[5:].encode("ascii"))
    return json.loads(raw.decode("utf-8"))
