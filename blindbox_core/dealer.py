"""0-100 Single-Knob Blind-Box Divergence Engine.

Turns one simple user prompt + a single chaos knob (0..100) + 4 independent
slot locks + an optional multi-role LoRA rack into a 4..32 card box with:
- Smooth continuous chaos curves (rarity weights, repulsion lambda, shift
  jitter, concept/hybrid LoRA probabilities) and explicit discrete group tiers.
- 5-axis macroscopic visual stratification + greedy farthest-point repulsion so
  32 thumbnails occupy distinct aesthetic, lighting, framing, pose, and
  character quadrants (eliminating birthday-paradox clustering).
- Anti-collapse budget transfer when a slot (especially Style) is locked.
- Co-grouped multi-role LoRA scheduling with visually interleaved wall slots
  and automatic weight-budget normalization.
- Mandatory preflight invariant validator (Gate 1 hard constraint).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from pathlib import Path
from typing import Any

from .lora_scanner import normalize_lora_stack
from .prompt_hygiene import sanitize_anima_prompt
from .schema import (
    LORA_ROLES,
    RARITY_TIERS,
    VISUAL_AXES,
    ChaosProfile,
    DraftCardSpec,
    DraftDeck,
    LoRAEntry,
    LoRAGroupSchedule,
    LoRARack,
    MountedLoRA,
    SlotLocks,
    VocabCard,
)

POOLS_DIR = Path(__file__).resolve().parent / "pools"

AXIS_BASE_WEIGHTS = {
    "finish_family": 0.26,
    "lighting_palette": 0.22,
    "framing_camera": 0.22,
    "pose_silhouette": 0.16,
    "character_silhouette": 0.14,
}

DEFAULT_NEGATIVE = (
    "lowres, bad anatomy, bad hands, extra fingers, fused fingers, "
    "missing fingers, jpeg artifacts, signature, watermark"
)

_LORA_MARKUP_RE = re.compile(r"<lora:[^>]+>", re.IGNORECASE)


class DealerPreflightError(ValueError):
    """Raised before any GPU work when rack/deck invariants fail."""


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * max(0.0, min(1.0, t))


def resolve_chaos_profile(
    chaos: int,
    *,
    count: int = 32,
    micro_batch: int = 4,
    lora_groups_override: int = 0,
) -> ChaosProfile:
    """Map single knob chaos ∈ [0, 100] deterministically to engine controls.

    Continuous columns interpolate linearly across band boundaries; discrete
    columns (lora_groups, wildcard_count) use explicit step tiers.
    """
    c = max(0, min(100, int(chaos)))

    # Continuous rarity weights anchored at chaos = 0, 20, 50, 80, 100
    anchors = [
        (0, (0.92, 0.08, 0.00, 0.00), 0.15, 0.00, 0.00, 1.73, 1.73),
        (20, (0.85, 0.15, 0.00, 0.00), 0.25, 0.00, 0.00, 1.73, 1.73),
        (50, (0.45, 0.45, 0.10, 0.00), 0.60, 0.30, 0.00, 1.55, 2.05),
        (80, (0.15, 0.40, 0.35, 0.10), 0.85, 0.60, 0.35, 1.40, 2.35),
        (100, (0.05, 0.20, 0.40, 0.35), 1.00, 0.80, 0.55, 1.25, 2.75),
    ]
    lo = anchors[0]
    hi = anchors[-1]
    for idx in range(len(anchors) - 1):
        if anchors[idx][0] <= c <= anchors[idx + 1][0]:
            lo = anchors[idx]
            hi = anchors[idx + 1]
            break
    span = max(1, hi[0] - lo[0])
    t = (c - lo[0]) / span

    raw_r = [_lerp(lo[1][i], hi[1][i], t) for i in range(4)]
    r_sum = sum(raw_r) or 1.0
    rarity_weights = {tier: round(raw_r[i] / r_sum, 4) for i, tier in enumerate(RARITY_TIERS)}
    repulsion_lambda = round(_lerp(lo[2], hi[2], t), 4)
    concept_prob = round(_lerp(lo[3], hi[3], t), 4)
    hybrid_prob = round(_lerp(lo[4], hi[4], t), 4)
    shift_min = round(_lerp(lo[5], hi[5], t), 3)
    shift_max = round(_lerp(lo[6], hi[6], t), 3)

    # Explicit discrete tiers for group count G and wildcard pity
    if lora_groups_override > 0:
        groups = min(count, int(lora_groups_override))
    elif c <= 20:
        groups = 1
    elif c <= 50:
        groups = min(count, 4)
    elif c <= 80:
        groups = min(count, 8)
    else:
        groups = min(count, 16 if micro_batch <= 2 else 8)

    if c < 35:
        wildcards = 0
    elif c < 45:
        wildcards = max(1, count // 32)
    elif c <= 50:
        wildcards = max(1, round(count * 2 / 32))
    elif c <= 80:
        wildcards = max(1, round(count * 3 / 32))
    else:
        wildcards = max(1, round(count * 4 / 32))
    wildcards = min(wildcards, count // 2)

    return ChaosProfile(
        chaos=c,
        rarity_weights=rarity_weights,
        lora_groups=max(1, groups),
        concept_lora_prob=concept_prob,
        dual_style_hybrid_prob=hybrid_prob,
        repulsion_lambda=repulsion_lambda,
        wildcard_count=wildcards,
        shift_min=shift_min,
        shift_max=shift_max,
    )


def load_vocab_pools(pools_dir: Path = POOLS_DIR) -> tuple[dict[str, tuple[VocabCard, ...]], set[frozenset[str]]]:
    """Load curated 4-slot pools and hard conflict pairs."""
    slot_files = {
        "style": pools_dir / "anima_styles.json",
        "character": pools_dir / "characters.json",
        "outfit": pools_dir / "outfits.json",
        "scene": pools_dir / "scenes_comp.json",
    }
    pools: dict[str, tuple[VocabCard, ...]] = {}
    for slot, path in slot_files.items():
        data = json.loads(path.read_text(encoding="utf-8"))
        cards = []
        for row in data.get("cards", []):
            cards.append(
                VocabCard(
                    id=row["id"],
                    slot=slot,
                    prompt=row["prompt"],
                    rarity=row.get("rarity", "N"),
                    axes=dict(row.get("axes", {})),
                    conflicts=tuple(row.get("conflicts", ())),
                    tags=tuple(row.get("tags", ())),
                    weight=float(row.get("weight", 1.0)),
                )
            )
        pools[slot] = tuple(cards)

    conflict_path = pools_dir / "conflicts.json"
    conflict_pairs: set[frozenset[str]] = set()
    if conflict_path.exists():
        cdata = json.loads(conflict_path.read_text(encoding="utf-8"))
        for pair in cdata.get("forbidden_tag_pairs", []):
            if len(pair) == 2:
                conflict_pairs.add(frozenset((str(pair[0]), str(pair[1]))))
    return pools, conflict_pairs


def _clean_lora_triggers(triggers: tuple[str, ...]) -> tuple[str, ...]:
    """Strip stray <lora:...> markup from scraped Civitai trainedWords."""
    out: list[str] = []
    for raw in triggers:
        cleaned = _LORA_MARKUP_RE.sub("", raw).strip().strip(",").strip()
        if cleaned:
            out.append(cleaned)
    return tuple(out)


def _derive_card_seed(box_seed: int, card_idx: int) -> int:
    digest = hashlib.blake2b(f"bbd-v1:{box_seed}:{card_idx}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") & 0x7FFFFFFF


def _has_conflict(selected: list[VocabCard], conflict_pairs: set[frozenset[str]]) -> bool:
    all_tags: set[str] = set()
    all_conflicts: set[str] = set()
    for card in selected:
        all_tags.update(card.tags)
        all_conflicts.update(card.conflicts)
    if all_tags & all_conflicts:
        return True
    for pair in conflict_pairs:
        if pair.issubset(all_tags):
            return True
    return False


def _visual_distance(a: dict[str, str], b: dict[str, str], weights: dict[str, float]) -> float:
    dist = 0.0
    for axis, w in weights.items():
        if w <= 0.0:
            continue
        va = a.get(axis)
        vb = b.get(axis)
        if va != vb or (va is None and vb is None):
            dist += w
    return dist


def _pick_weighted_card(
    pool: tuple[VocabCard, ...],
    rng: random.Random,
    rarity_weights: dict[str, float],
    *,
    force_min_rarity: str | None = None,
    prefer_axis: tuple[str, str] | None = None,
) -> VocabCard:
    allowed_order = {"N": 0, "R": 1, "SR": 2, "SSR": 3}
    min_rank = allowed_order.get(force_min_rarity or "N", 0)

    candidates = [c for c in pool if allowed_order.get(c.rarity, 0) >= min_rank]
    if not candidates:
        candidates = list(pool)

    weights = []
    for card in candidates:
        base_w = max(0.01, rarity_weights.get(card.rarity, 0.05)) * card.weight
        if force_min_rarity and allowed_order.get(card.rarity, 0) >= min_rank:
            base_w = max(base_w, 0.35)
        if prefer_axis and card.axes.get(prefer_axis[0]) == prefer_axis[1]:
            base_w *= 3.0
        weights.append(base_w)

    return rng.choices(candidates, weights=weights, k=1)[0]


def _interleave_slots(group_card_lists: list[list[int]]) -> dict[int, int]:
    """Assign display slot_idx so cards from the same LoRA group spread evenly across the wall."""
    slot_map: dict[int, int] = {}
    slot = 0
    max_len = max((len(g) for g in group_card_lists), default=0)
    for pos in range(max_len):
        for g_cards in group_card_lists:
            if pos < len(g_cards):
                slot_map[g_cards[pos]] = slot
                slot += 1
    return slot_map


def _plan_lora_groups(
    *,
    rack: LoRARack | None,
    profile: ChaosProfile,
    count: int,
    style_source: str,
    locks: SlotLocks,
    rng: random.Random,
) -> tuple[tuple[MountedLoRA, ...], list[tuple[str, tuple[MountedLoRA, ...], str]], list[str]]:
    """Resolve frozen base LoRAs and per-group dynamic LoRA stacks.

    Enforces Gate 1 preflight guard: if a role is configured as blindbox_auto
    and style_source uses LoRAs, an empty post-guard pool fails loudly rather
    than silently degrading to identical outputs.
    """
    warnings: list[str] = []
    if rack is None:
        return (), [("none", (), "Tags Only")], warnings

    frozen_raw: list[MountedLoRA] = []
    auto_roles: list[str] = []

    for role in LORA_ROLES:
        spec = rack.role_specs.get(role)
        if spec is None or spec.mode == "off":
            continue
        if role == "style" and style_source == "tags_only":
            continue
        if role == "style" and locks.lock_style and spec.mode == "blindbox_auto":
            # Respect user's style lock: pick 1 deterministic favorite/first style LoRA as frozen
            pool = rack.pools.get("style", ())
            if not pool:
                raise DealerPreflightError(
                    f"Style LoRA auto-pool is empty after guard ({rack.exclusion_stats}); "
                    f"switch style_source='tags_only' or adjust rating/block filters."
                )
            favs = [e for e in pool if e.favorite]
            chosen = rng.choice(favs if favs else list(pool))
            frozen_raw.append(
                MountedLoRA(
                    file=chosen.file,
                    name=chosen.name,
                    role="style",
                    raw_strength=chosen.strength_default,
                    effective_strength=chosen.strength_default,
                    locked=True,
                    triggers=_clean_lora_triggers(chosen.triggers),
                )
            )
            continue
        if spec.mode == "locked":
            if not spec.locked_file:
                raise DealerPreflightError(f"LoRA role {role!r} is set to 'locked' but locked_file is empty.")
            # Lookup triggers from rack pools if not explicitly supplied
            trigs = _clean_lora_triggers(spec.locked_triggers)
            if not trigs:
                for p_entries in rack.pools.values():
                    for ent in p_entries:
                        if ent.file.lower() == spec.locked_file.lower():
                            trigs = _clean_lora_triggers(ent.triggers)
                            break
            frozen_raw.append(
                MountedLoRA(
                    file=spec.locked_file,
                    name=Path(spec.locked_file).stem,
                    role=role,
                    raw_strength=spec.locked_strength,
                    effective_strength=spec.locked_strength,
                    locked=True,
                    triggers=trigs,
                )
            )
        elif spec.mode == "blindbox_auto":
            pool = rack.pools.get(role, ())
            if not pool:
                raise DealerPreflightError(
                    f"LoRA role {role!r} is set to 'blindbox_auto' but pool collapsed to 0 after "
                    f"rating={rack.rating_filter!r} & blocks={rack.expected_blocks} guard "
                    f"(stats={rack.exclusion_stats})."
                )
            auto_roles.append(role)

    frozen_norm, f_warn = normalize_lora_stack(frozen_raw)
    warnings.extend(f_warn)

    if not auto_roles:
        lbl = "+".join(m.name[:16] for m in frozen_norm) if frozen_norm else "Base"
        return frozen_norm, [("frozen_only", (), lbl)], warnings

    n_groups = max(1, min(count, profile.lora_groups))

    # Build round-robin shuffled decks per auto role so groups maximize distinct LoRAs
    role_decks: dict[str, list[LoRAEntry]] = {}
    for role in auto_roles:
        entries = list(rack.pools[role])
        rng.shuffle(entries)
        role_decks[role] = entries

    group_specs: list[tuple[str, tuple[MountedLoRA, ...], str]] = []
    used_style_pairs: set[frozenset[str]] = set()

    for g in range(n_groups):
        dyn_raw: list[MountedLoRA] = []
        label_parts: list[str] = []

        if "style" in auto_roles:
            deck = role_decks["style"]
            primary = deck[g % len(deck)]
            want_hybrid = (
                len(deck) >= 2
                and profile.dual_style_hybrid_prob > 0.0
                and rng.random() < profile.dual_style_hybrid_prob
            )
            if want_hybrid:
                partner = None
                for offset in range(1, len(deck)):
                    cand = deck[(g + offset) % len(deck)]
                    if cand.file == primary.file:
                        continue
                    pair_key = frozenset((primary.file, cand.file))
                    if pair_key not in used_style_pairs:
                        partner = cand
                        used_style_pairs.add(pair_key)
                        break
                if partner is not None:
                    dyn_raw.append(
                        MountedLoRA(
                            file=primary.file,
                            name=primary.name,
                            role="style",
                            raw_strength=min(primary.strength_default, 0.58),
                            effective_strength=min(primary.strength_default, 0.58),
                            locked=False,
                            triggers=_clean_lora_triggers(primary.triggers),
                        )
                    )
                    dyn_raw.append(
                        MountedLoRA(
                            file=partner.file,
                            name=partner.name,
                            role="style",
                            raw_strength=min(partner.strength_default, 0.47),
                            effective_strength=min(partner.strength_default, 0.47),
                            locked=False,
                            triggers=_clean_lora_triggers(partner.triggers),
                        )
                    )
                    label_parts.append(f"{primary.name[:11]}×{partner.name[:11]}")
                else:
                    dyn_raw.append(
                        MountedLoRA(
                            file=primary.file,
                            name=primary.name,
                            role="style",
                            raw_strength=primary.strength_default,
                            effective_strength=primary.strength_default,
                            locked=False,
                            triggers=_clean_lora_triggers(primary.triggers),
                        )
                    )
                    label_parts.append(primary.name[:18])
            else:
                dyn_raw.append(
                    MountedLoRA(
                        file=primary.file,
                        name=primary.name,
                        role="style",
                        raw_strength=primary.strength_default,
                        effective_strength=primary.strength_default,
                        locked=False,
                        triggers=_clean_lora_triggers(primary.triggers),
                    )
                )
                label_parts.append(primary.name[:18])

        if "character" in auto_roles:
            c_deck = role_decks["character"]
            ch = c_deck[g % len(c_deck)]
            dyn_raw.append(
                MountedLoRA(
                    file=ch.file,
                    name=ch.name,
                    role="character",
                    raw_strength=ch.strength_default,
                    effective_strength=ch.strength_default,
                    locked=False,
                    triggers=_clean_lora_triggers(ch.triggers),
                )
            )
            label_parts.append(ch.name[:12])

        if "concept_action" in auto_roles and rng.random() < profile.concept_lora_prob:
            co_deck = role_decks["concept_action"]
            co = co_deck[g % len(co_deck)]
            dyn_raw.append(
                MountedLoRA(
                    file=co.file,
                    name=co.name,
                    role="concept_action",
                    raw_strength=co.strength_default,
                    effective_strength=co.strength_default,
                    locked=False,
                    triggers=_clean_lora_triggers(co.triggers),
                )
            )
            label_parts.append(f"+{co.name[:10]}")

        if "outfit" in auto_roles and rng.random() < max(0.35, profile.concept_lora_prob):
            of_deck = role_decks["outfit"]
            of = of_deck[g % len(of_deck)]
            dyn_raw.append(
                MountedLoRA(
                    file=of.file,
                    name=of.name,
                    role="outfit",
                    raw_strength=of.strength_default,
                    effective_strength=of.strength_default,
                    locked=False,
                    triggers=_clean_lora_triggers(of.triggers),
                )
            )
            label_parts.append(f"+{of.name[:10]}")

        # Normalize combined (frozen + dynamic) stack; keep frozen untouched if possible
        combined_norm, g_warn = normalize_lora_stack(list(frozen_norm) + dyn_raw)
        warnings.extend(g_warn)
        frozen_files = {m.file.lower() for m in frozen_norm}
        dyn_norm = tuple(m for m in combined_norm if m.file.lower() not in frozen_files)
        skey = "|".join(sorted(f"{m.role}:{m.file}:{m.effective_strength:.3f}" for m in dyn_norm)) or "none"
        label = " ".join(label_parts) if label_parts else "Base"
        group_specs.append((skey, dyn_norm, label))

    return frozen_norm, group_specs, warnings


def validate_deck_preflight(deck: DraftDeck) -> None:
    """Gate 1 hard preflight invariant assertion before any GPU work."""
    if deck.count <= 0:
        raise DealerPreflightError("Deck count must be > 0.")
    if len(deck.cards) != deck.count:
        raise DealerPreflightError(f"Card count mismatch: expected {deck.count}, got {len(deck.cards)}.")
    if not deck.groups:
        raise DealerPreflightError("Deck must contain at least one LoRA execution group.")

    assigned: list[int] = []
    for g in deck.groups:
        if not g.card_indices:
            raise DealerPreflightError(f"Empty LoRA group {g.group_id} detected.")
        assigned.extend(g.card_indices)
    if sorted(assigned) != list(range(deck.count)):
        raise DealerPreflightError(
            f"Group assignment invariant violated: assigned={sorted(assigned)} != 0..{deck.count - 1}"
        )
    slots = sorted(c.slot_idx for c in deck.cards)
    if slots != list(range(deck.count)):
        raise DealerPreflightError(f"Display slot_idx bijection violated: {slots}")


def deal_box(
    *,
    subject_prompt: str,
    chaos: int = 65,
    count: int = 32,
    box_seed: int = 42,
    locks: SlotLocks | None = None,
    style_source: str = "lora_and_tags",
    lora_rack: LoRARack | None = None,
    micro_batch: int = 4,
    lora_groups_override: int = 0,
    extra_negative: str = "",
    dialect: str = "anima",
    pools_dir: Path = POOLS_DIR,
) -> DraftDeck:
    """Deal a complete deterministic, maximally divergent blind-box deck."""
    if count < 1 or count > 64:
        raise ValueError(f"count must be in 1..64, got {count}")
    if style_source not in ("lora_and_tags", "lora_only", "tags_only"):
        raise ValueError(f"Invalid style_source: {style_source!r}")

    locks = locks or SlotLocks()
    rng = random.Random(box_seed * 1000003 + int(chaos) * 9176 + count * 131)
    profile = resolve_chaos_profile(
        chaos,
        count=count,
        micro_batch=micro_batch,
        lora_groups_override=lora_groups_override,
    )
    pools, conflict_pairs = load_vocab_pools(pools_dir)

    frozen_loras, group_specs, warnings = _plan_lora_groups(
        rack=lora_rack,
        profile=profile,
        count=count,
        style_source=style_source,
        locks=locks,
        rng=rng,
    )

    # Distribute card indices evenly across groups: sum(n_g) == count
    n_groups = len(group_specs)
    base_per = count // n_groups
    rem = count % n_groups
    group_card_lists: list[list[int]] = []
    cursor = 0
    for g in range(n_groups):
        size_g = base_per + (1 if g < rem else 0)
        group_card_lists.append(list(range(cursor, cursor + size_g)))
        cursor += size_g

    slot_map = _interleave_slots(group_card_lists)

    # Active visual-axis distance weights (zero locked axes and re-normalize)
    active_weights = dict(AXIS_BASE_WEIGHTS)
    if locks.lock_style:
        active_weights["finish_family"] = 0.0
    if locks.lock_character and locks.lock_outfit:
        active_weights["character_silhouette"] = 0.0
    if locks.lock_scene:
        active_weights["framing_camera"] = 0.0
        active_weights["lighting_palette"] = 0.0
        active_weights["pose_silhouette"] = 0.0
    w_sum = sum(active_weights.values())
    if w_sum > 0:
        active_weights = {k: v / w_sum for k, v in active_weights.items()}

    # Anti-collapse boost when Style is locked: push character & scene repulsion harder
    effective_lambda = min(1.0, profile.repulsion_lambda + (0.20 if locks.lock_style else 0.0))

    # Pick locked-slot anchors ONCE so locked slots stay 100% consistent across all N cards
    locked_cards: dict[str, VocabCard | None] = {}
    for slot, is_locked, override in (
        ("style", locks.lock_style, locks.style_override),
        ("character", locks.lock_character, locks.character_override),
        ("outfit", locks.lock_outfit, locks.outfit_override),
        ("scene", locks.lock_scene, locks.scene_override),
    ):
        if is_locked:
            if override.strip():
                locked_cards[slot] = VocabCard(
                    id=f"locked_{slot}_override",
                    slot=slot,
                    prompt=override.strip(),
                    rarity="N",
                    axes={},
                )
            else:
                locked_cards[slot] = _pick_weighted_card(pools[slot], rng, profile.rarity_weights)
        else:
            locked_cards[slot] = None

    # Stratification quotas for unlocked framing & lighting buckets
    framing_buckets = sorted({c.axes["framing_camera"] for c in pools["scene"] if "framing_camera" in c.axes})
    lighting_buckets = sorted({c.axes["lighting_palette"] for c in pools["scene"] if "lighting_palette" in c.axes})
    finish_buckets = sorted({c.axes["finish_family"] for c in pools["style"] if "finish_family" in c.axes})
    rng.shuffle(framing_buckets)
    rng.shuffle(lighting_buckets)
    rng.shuffle(finish_buckets)

    # Choose wildcard card indices deterministically (spread across the box)
    wildcard_indices: set[int] = set()
    if profile.wildcard_count > 0:
        stride = max(1, count // profile.wildcard_count)
        for k in range(profile.wildcard_count):
            wildcard_indices.add((k * stride + rng.randrange(0, stride)) % count)

    negative_final = sanitize_anima_prompt([DEFAULT_NEGATIVE, extra_negative]) if extra_negative else DEFAULT_NEGATIVE

    dealt_axes: list[dict[str, str]] = []
    cooldown_counts: dict[tuple[str, str], int] = {}
    cards_out: list[DraftCardSpec] = []

    card_to_group: dict[int, int] = {}
    for g_idx, c_list in enumerate(group_card_lists):
        for cid in c_list:
            card_to_group[cid] = g_idx

    for card_idx in range(count):
        g_idx = card_to_group[card_idx]
        _, dyn_loras, _ = group_specs[g_idx]
        is_wc = card_idx in wildcard_indices
        min_rarity = ("SSR" if profile.chaos >= 70 else "SR") if is_wc else None

        # Target strata for this card when chaos >= 25
        pref_finish = ("finish_family", finish_buckets[card_idx % len(finish_buckets)]) if (profile.chaos >= 25 and not locks.lock_style and finish_buckets) else None
        pref_frame = ("framing_camera", framing_buckets[card_idx % len(framing_buckets)]) if (profile.chaos >= 25 and not locks.lock_scene and framing_buckets) else None

        best_choice: tuple[dict[str, VocabCard], dict[str, str]] | None = None
        best_score = -1e9
        k_trials = 20 if profile.chaos >= 20 else 6

        for _ in range(k_trials):
            picked: dict[str, VocabCard] = {}
            for slot in ("style", "character", "outfit", "scene"):
                if locked_cards[slot] is not None:
                    picked[slot] = locked_cards[slot]  # type: ignore[assignment]
                else:
                    pref = pref_finish if slot == "style" else (pref_frame if slot == "scene" else None)
                    picked[slot] = _pick_weighted_card(
                        pools[slot],
                        rng,
                        profile.rarity_weights,
                        force_min_rarity=min_rarity if slot in ("style", "scene") else None,
                        prefer_axis=pref,
                    )
            if _has_conflict(list(picked.values()), conflict_pairs):
                continue

            axes: dict[str, str] = {}
            for vc in picked.values():
                axes.update(vc.axes)
            # Tag group LoRA style into finish_family differentiation if lora_only
            if dyn_loras:
                axes["lora_group"] = str(g_idx)

            if not dealt_axes:
                score = 1.0
            else:
                dists = [_visual_distance(axes, prev, active_weights) for prev in dealt_axes]
                min_d = min(dists)
                mean_d = sum(dists) / len(dists)
                cool_pen = 0.0
                for ax, val in axes.items():
                    if ax in active_weights and active_weights[ax] > 0:
                        cool_pen += 0.06 * active_weights[ax] * cooldown_counts.get((ax, val), 0)
                score = effective_lambda * min_d + (1.0 - effective_lambda) * mean_d - cool_pen

            if score > best_score:
                best_score = score
                best_choice = (picked, axes)

        if best_choice is None:
            # Guaranteed conflict-free fallback using N-tier defaults
            picked = {
                slot: (locked_cards[slot] if locked_cards[slot] is not None else pools[slot][0])
                for slot in ("style", "character", "outfit", "scene")
            }
            axes = {}
            for vc in picked.values():
                axes.update(vc.axes)
            best_choice = (picked, axes)

        picked_map, chosen_axes = best_choice
        dealt_axes.append(chosen_axes)
        for ax, val in chosen_axes.items():
            if ax in VISUAL_AXES:
                cooldown_counts[(ax, val)] = cooldown_counts.get((ax, val), 0) + 1

        # Assemble triggers in optimal Anima order: style -> character -> concept_action -> outfit
        all_card_loras = list(frozen_loras) + list(dyn_loras)
        ordered_triggers: list[str] = []
        literal_triggers: set[str] = set()
        for role in ("style", "character", "concept_action", "outfit"):
            for m in all_card_loras:
                if m.role == role:
                    for trig in m.triggers:
                        ordered_triggers.append(trig)
                        for sub in trig.split(","):
                            if sub.strip():
                                literal_triggers.add(sub.strip())

        style_text = "" if (style_source == "lora_only" and any(m.role == "style" for m in all_card_loras)) else picked_map["style"].prompt
        char_text = picked_map["character"].prompt
        outfit_text = picked_map["outfit"].prompt
        scene_text = picked_map["scene"].prompt

        prompt_parts = [
            *ordered_triggers,
            style_text,
            subject_prompt,
            char_text,
            outfit_text,
            scene_text,
        ]
        final_prompt = sanitize_anima_prompt(prompt_parts, literal_triggers=literal_triggers)

        shift = round(rng.uniform(profile.shift_min, profile.shift_max), 3) if profile.shift_max > profile.shift_min else profile.shift_min
        rarities_order = {"N": 0, "R": 1, "SR": 2, "SSR": 3}
        top_rarity = max((vc.rarity for vc in picked_map.values()), key=lambda r: rarities_order.get(r, 0))

        cards_out.append(
            DraftCardSpec(
                card_idx=card_idx,
                slot_idx=slot_map[card_idx],
                group_id=g_idx,
                seed=_derive_card_seed(box_seed, card_idx),
                prompt=final_prompt,
                negative=negative_final,
                shift=shift,
                rarity_bucket=top_rarity,
                is_wildcard=is_wc,
                axes=chosen_axes,
                slot_fragments={
                    "style": style_text,
                    "character": char_text,
                    "outfit": outfit_text,
                    "scene": scene_text,
                },
                frozen_loras=frozen_loras,
                dynamic_loras=dyn_loras,
            )
        )

    groups_out = tuple(
        LoRAGroupSchedule(
            group_id=g_idx,
            stack_key=group_specs[g_idx][0],
            dynamic_loras=group_specs[g_idx][1],
            card_indices=tuple(group_card_lists[g_idx]),
            label=group_specs[g_idx][2],
        )
        for g_idx in range(n_groups)
    )

    unique_dyn = tuple(
        sorted({m.file for g in groups_out for m in g.dynamic_loras})
    )

    deck = DraftDeck(
        dialect=dialect,
        subject_prompt=subject_prompt,
        chaos=profile.chaos,
        count=count,
        box_seed=box_seed,
        locks=locks,
        profile=profile,
        frozen_loras=frozen_loras,
        groups=groups_out,
        cards=tuple(cards_out),
        unique_dynamic_lora_files=unique_dyn,
        warnings=tuple(dict.fromkeys(warnings)),
    )
    validate_deck_preflight(deck)
    return deck
