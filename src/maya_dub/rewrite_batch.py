"""Offline contracts for experimental two-candidate rewriting.

Character-based token estimates are planning heuristics, not tokenizer limits.
The caller must verify provider limits and review candidate fidelity and timing.
"""

import json
import math
import unicodedata
from dataclasses import dataclass
from typing import Protocol

from maya_dub.languages import LANG_REGISTRY
from maya_dub.tts_text_hygiene import (
    TextHygieneResult,
    check_script_purity,
    count_spoken_units,
    normalize_english_ages,
    sanitize_for_tts,
    strip_inline_tags,
)


@dataclass(frozen=True)
class RewriteInput:
    segment_id: str
    source: str
    draft: str
    target_language: str
    active_speech_s: float | None = None


@dataclass(frozen=True)
class RewriteCandidates:
    segment_id: str
    primary: str
    compact: str
    expanded: str | None = None


@dataclass(frozen=True)
class WordBudget:
    active_speech_s: float
    units_per_sec: float
    target_units: float
    primary_units_range: tuple[int, int]
    compact_units_range: tuple[int, int]
    primary_words_range: tuple[int, int]
    compact_words_range: tuple[int, int]
    primary_target_words: int
    compact_target_words: int
    expanded_units_range: tuple[int, int] = (0, 0)
    expanded_words_range: tuple[int, int] = (0, 0)
    expanded_target_words: int = 0
    underfill_predicted: bool = False


@dataclass(frozen=True)
class RewriteResult:
    segment_id: str
    primary: str
    compact: str
    expanded: str | None = None
    budget: WordBudget | None = None
    primary_fallback: bool = False
    compact_fallback: bool = False
    expanded_fallback: bool = False
    primary_hygiene: TextHygieneResult | None = None
    compact_hygiene: TextHygieneResult | None = None
    expanded_hygiene: TextHygieneResult | None = None
    notes: tuple[str, ...] = ()

    @property
    def requires_review(self) -> bool:
        return bool(
            (self.primary_hygiene and self.primary_hygiene.requires_review)
            or (self.compact_hygiene and self.compact_hygiene.requires_review)
            or (self.expanded_hygiene and self.expanded_hygiene.requires_review)
        )


class RewriteClient(Protocol):
    def complete_rewrite(self, system_prompt: str, user_payload: str) -> str: ...


class EmaRateTracker:
    """Calibrate target speaking rate online via EMA over accepted Maya segments."""

    def __init__(self, target_language: str, *, alpha: float = 0.3) -> None:
        if target_language not in LANG_REGISTRY:
            raise ValueError(f"unsupported language: {target_language!r}")
        if not math.isfinite(alpha) or not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be finite and in (0, 1]")
        self.target_language = target_language
        self.alpha = alpha
        self.units_per_sec: float = LANG_REGISTRY[target_language].baseline_units_per_sec
        self.observations: int = 0

    def update(self, spoken_units: int, trimmed_raw_dur: float) -> float:
        if isinstance(spoken_units, bool) or spoken_units <= 0:
            raise ValueError("spoken_units must be a positive integer")
        if not math.isfinite(trimmed_raw_dur) or trimmed_raw_dur <= 0:
            raise ValueError("trimmed_raw_dur must be positive")
        observed_rate = spoken_units / trimmed_raw_dur
        self.units_per_sec = (1.0 - self.alpha) * self.units_per_sec + self.alpha * observed_rate
        self.observations += 1
        return self.units_per_sec

    def update_from_text(self, text: str, trimmed_raw_dur: float) -> float:
        units = count_spoken_units(text, self.target_language)
        return self.update(units, trimmed_raw_dur)

    def budget_for(self, active_speech_s: float, draft: str = "") -> WordBudget:
        if not math.isfinite(active_speech_s) or active_speech_s <= 0:
            raise ValueError("active_speech_s must be positive")
        target_units = active_speech_s * self.units_per_sec
        draft_words = len(draft.split())
        draft_units = count_spoken_units(draft, self.target_language) if draft.strip() else 0
        if draft_words > 0 and draft_units > 0:
            units_per_word = draft_units / draft_words
        else:
            units_per_word = 1.5 if self.target_language == "en" else 2.2
        ideal_words = target_units / units_per_word

        primary_units_low = max(1, round(target_units * 0.90))
        primary_units_high = max(primary_units_low, round(target_units * 1.05))
        compact_units_low = max(1, round(target_units * 0.75))
        compact_units_high = max(compact_units_low, round(target_units * 0.85))

        primary_words_low = max(1, math.floor(ideal_words * 0.90))
        primary_words_high = max(primary_words_low, math.ceil(ideal_words * 1.05))
        primary_target_words = max(
            primary_words_low, min(primary_words_high, round(ideal_words * 0.975))
        )

        compact_words_low = max(1, math.floor(ideal_words * 0.75))
        compact_words_high = max(compact_words_low, math.ceil(ideal_words * 0.85))
        compact_target_words = max(
            compact_words_low, min(compact_words_high, round(ideal_words * 0.80))
        )
        compact_target_words = min(compact_target_words, primary_target_words)

        expanded_units_low = max(primary_units_high, round(target_units * 1.15))
        expanded_units_high = max(expanded_units_low, round(target_units * 1.25))
        expanded_words_low = max(primary_words_high, math.floor(ideal_words * 1.15))
        expanded_words_high = max(expanded_words_low, math.ceil(ideal_words * 1.25))
        expanded_target_words = max(
            expanded_words_low, min(expanded_words_high, round(ideal_words * 1.20))
        )
        estimated_tts_s = draft_units / self.units_per_sec if draft_units > 0 else active_speech_s
        underfill_predicted = draft_units > 0 and estimated_tts_s < 0.82 * active_speech_s

        return WordBudget(
            active_speech_s=active_speech_s,
            units_per_sec=self.units_per_sec,
            target_units=target_units,
            primary_units_range=(primary_units_low, primary_units_high),
            compact_units_range=(compact_units_low, compact_units_high),
            primary_words_range=(primary_words_low, primary_words_high),
            compact_words_range=(compact_words_low, compact_words_high),
            primary_target_words=primary_target_words,
            compact_target_words=compact_target_words,
            expanded_units_range=(expanded_units_low, expanded_units_high),
            expanded_words_range=(expanded_words_low, expanded_words_high),
            expanded_target_words=expanded_target_words,
            underfill_predicted=underfill_predicted,
        )


class SpeakerRateRegistry:
    """Track per-(speaker_id, target_language) EMA speaking rates across clips."""

    def __init__(self, *, alpha: float = 0.3) -> None:
        self.alpha = alpha
        self._trackers: dict[tuple[str, str], EmaRateTracker] = {}

    def for_speaker(self, speaker_id: str, target_language: str) -> EmaRateTracker:
        key = (speaker_id, target_language)
        if key not in self._trackers:
            self._trackers[key] = EmaRateTracker(target_language, alpha=self.alpha)
        return self._trackers[key]


def estimate_tokens(text: str) -> int:
    """Estimate input tokens by character script, without claiming a hard limit."""
    total = 0
    for char in text:
        code = ord(char)
        if 0x0A00 <= code <= 0x0A7F or 0x0B00 <= code <= 0x0D7F:
            total += 25
        elif 0x0900 <= code <= 0x0AFF:
            total += 14
        elif code < 128 or "LATIN" in unicodedata.name(char, ""):
            total += 4
        else:
            # Unknown scripts are budgeted at the most conservative known rate.
            total += 25
    return (total + 9) // 10


def _payload(segments: list[RewriteInput]) -> str:
    return json.dumps(
        {
            "segments": [
                {
                    "id": s.segment_id,
                    "source": s.source,
                    "draft": s.draft,
                    "target_language": s.target_language,
                }
                for s in segments
            ]
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


def batch_rewrite_inputs(
    segments: list[RewriteInput], *, token_limit: int = 1800, prompt_tokens: int = 0
) -> list[list[RewriteInput]]:
    """Group in order using estimated payload plus caller-provided prompt cost.

    Oversized single inputs raise instead of being sent or silently truncated.
    Token estimates must not replace the provider's actual token counter.
    """
    if token_limit <= 0 or prompt_tokens < 0 or prompt_tokens >= token_limit:
        raise ValueError("invalid estimated token budget")
    seen: set[str] = set()
    batches: list[list[RewriteInput]] = []
    current: list[RewriteInput] = []
    for item in segments:
        if not all(
            isinstance(x, str) and x.strip()
            for x in (item.segment_id, item.source, item.draft, item.target_language)
        ):
            raise ValueError("rewrite input fields must be nonempty strings")
        if item.segment_id in seen:
            raise ValueError(f"duplicate segment id: {item.segment_id}")
        seen.add(item.segment_id)
        if prompt_tokens + estimate_tokens(_payload([item])) > token_limit:
            raise ValueError(f"segment exceeds estimated token budget: {item.segment_id}")
        proposed = current + [item]
        if current and prompt_tokens + estimate_tokens(_payload(proposed)) > token_limit:
            batches.append(current)
            current = [item]
        else:
            current = proposed
    if current:
        batches.append(current)
    return batches


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def parse_rewrite_response(raw: str, expected_ids: list[str]) -> list[RewriteCandidates]:
    """Parse exact IDs and text fields; candidates still require fidelity review."""
    if len(set(expected_ids)) != len(expected_ids) or any(not x for x in expected_ids):
        raise ValueError("expected IDs must be unique and nonempty")
    try:
        obj = json.loads(raw, object_pairs_hook=_unique_object)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("invalid JSON response") from exc
    if (
        not isinstance(obj, dict)
        or set(obj) != {"segments"}
        or not isinstance(obj["segments"], list)
    ):
        raise ValueError("invalid response envelope")
    parsed: dict[str, RewriteCandidates] = {}
    for row in obj["segments"]:
        if not isinstance(row, dict):
            raise ValueError("invalid candidate record")
        keys = set(row)
        if keys not in ({"id", "primary", "compact"}, {"id", "primary", "compact", "expanded"}):
            raise ValueError("invalid candidate record")
        required = ("id", "primary", "compact") + (("expanded",) if "expanded" in keys else ())
        if not all(isinstance(row[k], str) and row[k].strip() for k in required):
            raise ValueError("candidate fields must be nonempty strings")
        key = row["id"]
        if key in parsed:
            raise ValueError(f"duplicate segment id: {key}")
        parsed[key] = RewriteCandidates(
            key,
            row["primary"],
            row["compact"],
            row["expanded"] if "expanded" in keys else None,
        )
    if set(parsed) != set(expected_ids):
        raise ValueError("response segment IDs do not match request")
    return [parsed[key] for key in expected_ids]


def build_rewrite_system_prompt(target_language: str, *, include_expanded: bool = False) -> str:
    """Build the single-pass multi-candidate JSON prompt for a target language."""
    if target_language not in LANG_REGISTRY:
        raise ValueError(f"unsupported language: {target_language!r}")
    lang = LANG_REGISTRY[target_language]
    schema = (
        '{"segments":[{"id":"...","primary":"...","compact":"...","expanded":"..."}]}'
        if include_expanded
        else '{"segments":[{"id":"...","primary":"...","compact":"..."}]}'
    )
    lines = [
        f"Return strict JSON only: {schema}.",
        "Preserve surrounding context, facts, numbers, and negation across segments.",
        "primary targets 90%-105% of primary_target_words; "
        "compact targets 75%-85% (compact_target_words) without losing intent.",
    ]
    if include_expanded:
        lines.append(
            "When underfill_predicted is true (or expanded_target_words is provided), "
            "expanded targets 115%-125% (expanded_target_words) without filler words "
            '("basically", "actually", "you know"): spell out contractions, preserve '
            "explicit kinship/cultural descriptors, and use fuller natural phrasing."
        )
    lines.extend(
        [
            'Eliminate parentheticals and stage directions (e.g. "Sathia (Sixty)" -> '
            '"Sathia, which means sixty"); strip [...] and (...) except valid inline '
            "tags like [pause 0.4s].",
            "Favor natural spoken rhythm (contractions, clause commas, em-dashes).",
        ]
    )
    if target_language != "en":
        lines.append(
            f"Act as a minimal spoken-rhythm editor on the {lang.name} draft: preserve "
            f"{lang.name} ({lang.script} script) and regional pronouns; do not "
            "free-translate from scratch. Transliterate English names/loanwords "
            f"phonetically into {lang.script} script."
        )
    return " ".join(lines)


def build_rewrite_user_payload(
    batch: list[RewriteInput],
    *,
    budgets: dict[str, WordBudget] | None = None,
    context_before: RewriteInput | None = None,
    context_after: RewriteInput | None = None,
) -> str:
    """Serialize a batch with optional word budgets and surrounding-segment context."""
    rows: list[dict[str, object]] = []
    for item in batch:
        row: dict[str, object] = {
            "id": item.segment_id,
            "source": item.source,
            "draft": item.draft,
            "target_language": item.target_language,
        }
        budget = budgets.get(item.segment_id) if budgets else None
        if budget is not None:
            row["active_speech_s"] = round(budget.active_speech_s, 3)
            row["primary_target_words"] = budget.primary_target_words
            row["primary_words_range"] = list(budget.primary_words_range)
            row["compact_target_words"] = budget.compact_target_words
            row["compact_words_range"] = list(budget.compact_words_range)
            if budget.underfill_predicted:
                row["underfill_predicted"] = True
                row["expanded_target_words"] = budget.expanded_target_words
                row["expanded_words_range"] = list(budget.expanded_words_range)
        rows.append(row)

    payload: dict[str, object] = {"segments": rows}
    if context_before is not None:
        payload["context_before"] = {
            "id": context_before.segment_id,
            "source": context_before.source,
            "draft": context_before.draft,
        }
    if context_after is not None:
        payload["context_after"] = {
            "id": context_after.segment_id,
            "source": context_after.source,
            "draft": context_after.draft,
        }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _guard_candidate(
    label: str,
    text: str,
    draft: str,
    target_language: str,
    *,
    max_foreign_ratio: float,
    expand_parentheticals: bool,
) -> tuple[str, TextHygieneResult, bool, list[str]]:
    expand_flag = expand_parentheticals and target_language == "en"
    if target_language == "en":
        text = normalize_english_ages(text)
        draft = normalize_english_ages(draft)
    hygiene = sanitize_for_tts(text, expand_parentheticals=expand_flag)
    notes: list[str] = []

    if not hygiene.text.strip():
        fallback_hygiene = sanitize_for_tts(draft, expand_parentheticals=expand_flag)
        notes.append(f"{label} empty after hygiene; fell back to draft")
        return fallback_hygiene.text, fallback_hygiene, True, notes

    if target_language != "en":
        purity_text = strip_inline_tags(hygiene.text)
        _, foreign_ratio = check_script_purity(purity_text, target_language)
        if foreign_ratio > max_foreign_ratio:
            fallback_hygiene = sanitize_for_tts(draft, expand_parentheticals=False)
            notes.append(
                f"{label} rejected by script purity "
                f"(foreign_ratio={foreign_ratio:.3f} > {max_foreign_ratio:.2f}); "
                "fell back to draft"
            )
            return fallback_hygiene.text, fallback_hygiene, True, notes

    return hygiene.text, hygiene, False, notes


def run_rewrite_batches(
    segments: list[RewriteInput],
    client: RewriteClient,
    *,
    tracker: EmaRateTracker | None = None,
    token_limit: int = 1800,
    prompt_tokens: int | None = None,
    max_foreign_ratio: float = 0.10,
    expand_parentheticals: bool = True,
    context_before: RewriteInput | None = None,
    context_after: RewriteInput | None = None,
) -> list[RewriteResult]:
    """Batch segments within estimated token budget, rewrite dual candidates, and guard output."""
    if not segments:
        return []
    if not math.isfinite(max_foreign_ratio) or not 0.0 <= max_foreign_ratio <= 1.0:
        raise ValueError("max_foreign_ratio must be finite and in [0, 1]")

    languages = {s.target_language for s in segments}
    if len(languages) != 1:
        raise ValueError("all segments in a rewrite batch run must share one target_language")
    target_language = next(iter(languages))
    if target_language not in LANG_REGISTRY:
        raise ValueError(f"unsupported language: {target_language!r}")
    if tracker is not None and tracker.target_language != target_language:
        raise ValueError(
            f"tracker target_language {tracker.target_language!r} does not match "
            f"segments target_language {target_language!r}"
        )

    effective_tracker = tracker
    if effective_tracker is None and any(s.active_speech_s is not None for s in segments):
        effective_tracker = EmaRateTracker(target_language)

    budgets: dict[str, WordBudget] = {}
    if effective_tracker is not None:
        for seg in segments:
            if seg.active_speech_s is not None:
                budgets[seg.segment_id] = effective_tracker.budget_for(
                    seg.active_speech_s, draft=seg.draft
                )

    include_expanded = any(b.underfill_predicted for b in budgets.values())
    system_prompt = build_rewrite_system_prompt(target_language, include_expanded=include_expanded)
    effective_prompt_tokens = (
        estimate_tokens(system_prompt) if prompt_tokens is None else prompt_tokens
    )
    if include_expanded and effective_prompt_tokens >= token_limit:
        include_expanded = False
        system_prompt = build_rewrite_system_prompt(target_language, include_expanded=False)
        effective_prompt_tokens = (
            estimate_tokens(system_prompt) if prompt_tokens is None else prompt_tokens
        )
    batches = batch_rewrite_inputs(
        segments, token_limit=token_limit, prompt_tokens=effective_prompt_tokens
    )

    results: list[RewriteResult] = []
    offset = 0
    for batch in batches:
        before = segments[offset - 1] if offset > 0 else context_before
        next_index = offset + len(batch)
        after = segments[next_index] if next_index < len(segments) else context_after
        offset = next_index

        user_payload = build_rewrite_user_payload(
            batch,
            budgets=budgets or None,
            context_before=before,
            context_after=after,
        )
        raw = client.complete_rewrite(system_prompt, user_payload)
        parsed = parse_rewrite_response(raw, [s.segment_id for s in batch])

        for seg, cand in zip(batch, parsed, strict=True):
            primary_text, primary_hygiene, primary_fb, primary_notes = _guard_candidate(
                "primary",
                cand.primary,
                seg.draft,
                target_language,
                max_foreign_ratio=max_foreign_ratio,
                expand_parentheticals=expand_parentheticals,
            )
            compact_text, compact_hygiene, compact_fb, compact_notes = _guard_candidate(
                "compact",
                cand.compact,
                seg.draft,
                target_language,
                max_foreign_ratio=max_foreign_ratio,
                expand_parentheticals=expand_parentheticals,
            )
            expanded_text: str | None = None
            expanded_hygiene: TextHygieneResult | None = None
            expanded_fb = False
            expanded_notes: list[str] = []
            if cand.expanded is not None:
                expanded_text, expanded_hygiene, expanded_fb, expanded_notes = _guard_candidate(
                    "expanded",
                    cand.expanded,
                    seg.draft,
                    target_language,
                    max_foreign_ratio=max_foreign_ratio,
                    expand_parentheticals=expand_parentheticals,
                )
            results.append(
                RewriteResult(
                    segment_id=seg.segment_id,
                    primary=primary_text,
                    compact=compact_text,
                    expanded=expanded_text,
                    budget=budgets.get(seg.segment_id),
                    primary_fallback=primary_fb,
                    compact_fallback=compact_fb,
                    expanded_fallback=expanded_fb,
                    primary_hygiene=primary_hygiene,
                    compact_hygiene=compact_hygiene,
                    expanded_hygiene=expanded_hygiene,
                    notes=(*primary_notes, *compact_notes, *expanded_notes),
                )
            )
    return results
