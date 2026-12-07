"""Translation routing, text checks, and severe-artifact screening.

The direct-routing functions below support diagnostic workflows. The local
pipeline's default Indic-to-Indic route uses the English pivot in
``auto_translate``. Direct routing selects these IndicTrans2 model families:

- ``indic-indic``: ``ai4bharat/indictrans2-indic-indic-1B`` (``src != "en"``, ``tgt != "en"``)
- ``indic-en``: ``ai4bharat/indictrans2-indic-en-1B`` (``src != "en"``, ``tgt == "en"``)
- ``en-indic``: ``ai4bharat/indictrans2-en-indic-1B`` (``src == "en"``, ``tgt != "en"``)"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

from maya_dub.contracts import Contract, Text
from maya_dub.duration_model import DurationPolicy, PassageDuration, passage_duration
from maya_dub.languages import LANG_REGISTRY
from maya_dub.rewrite_batch import (
    EmaRateTracker,
    RewriteClient,
    RewriteInput,
    WordBudget,
    run_rewrite_batches,
)
from maya_dub.translation_draft import TranslationProvenance
from maya_dub.tts_text_hygiene import check_script_purity, sanitize_for_tts, strip_inline_tags

if TYPE_CHECKING:
    from maya_dub.auto_translate import Glossary, PassageInput, Translator
    from maya_dub.timing_rewrite import OpenAICompatibleProvider

TranslationDirection = Literal["indic-indic", "indic-en", "en-indic"]

_DIRECTION_MODELS: dict[TranslationDirection, str] = {
    "indic-indic": "ai4bharat/indictrans2-indic-indic-1B",
    "indic-en": "ai4bharat/indictrans2-indic-en-1B",
    "en-indic": "ai4bharat/indictrans2-en-indic-1B",
}


@dataclass(frozen=True)
class TranslationRoute:
    """Resolved direct translation route with FLORES-200 language codes."""

    direction: TranslationDirection
    model_id: str
    src_lang: str
    tgt_lang: str
    src_flores_code: str
    tgt_flores_code: str
    uses_english_pivot: bool = False


@dataclass(frozen=True)
class RoutedSegmentInput:
    """One source segment to translate and optionally edit for spoken rhythm."""

    segment_id: str
    source_text: str
    active_speech_s: float | None = None


@dataclass(frozen=True)
class RoutedSegmentResult:
    """Translated and guarded dual-candidate output for one segment."""

    segment_id: str
    source_text: str
    draft_text: str
    primary: str
    compact: str
    primary_fallback: bool = False
    compact_fallback: bool = False
    primary_foreign_ratio: float = 0.0
    compact_foreign_ratio: float = 0.0
    budget: WordBudget | None = None
    notes: tuple[str, ...] = ()
    review_required: bool = True


@dataclass(frozen=True)
class RoutedTranslationResult:
    """Complete routed translation output with route and FLORES-200 provenance."""

    route: TranslationRoute
    provenance: TranslationProvenance
    segments: tuple[RoutedSegmentResult, ...]
    tracker: EmaRateTracker | None = None


class DirectTranslator(Protocol):
    """Pluggable direct translator accepting FLORES-200 source and target codes."""

    def provenance(self) -> TranslationProvenance: ...

    def translate(self, text: str, src_flores_code: str, tgt_flores_code: str) -> str: ...


def select_translation_direction(src_lang: str, tgt_lang: str) -> TranslationRoute:
    """Select the direct IndicTrans2 direction and FLORES-200 codes for a pair."""
    if src_lang not in LANG_REGISTRY:
        raise ValueError(f"unsupported source language: {src_lang!r}")
    if tgt_lang not in LANG_REGISTRY:
        raise ValueError(f"unsupported target language: {tgt_lang!r}")
    if src_lang == tgt_lang:
        raise ValueError(f"source and target languages must differ: {src_lang!r}")

    if src_lang != "en" and tgt_lang != "en":
        direction: TranslationDirection = "indic-indic"
    elif src_lang != "en" and tgt_lang == "en":
        direction = "indic-en"
    else:
        direction = "en-indic"

    return TranslationRoute(
        direction=direction,
        model_id=_DIRECTION_MODELS[direction],
        src_lang=src_lang,
        tgt_lang=tgt_lang,
        src_flores_code=LANG_REGISTRY[src_lang].flores_code,
        tgt_flores_code=LANG_REGISTRY[tgt_lang].flores_code,
        uses_english_pivot=False,
    )


def _foreign_ratio(text: str, tgt_lang: str) -> float:
    if tgt_lang == "en":
        return 0.0
    _, ratio = check_script_purity(strip_inline_tags(text), tgt_lang)
    return ratio


def detect_translation_anomaly(
    source_text: str,
    target_text: str,
    *,
    max_length_ratio: float = 2.5,
    max_ngram_repeat: int = 3,
) -> tuple[str, ...]:
    """Flag IndicTrans2 looping or abnormal expansion before TTS synthesis."""
    reasons: list[str] = []
    src_words = source_text.strip().split()
    tgt_words = strip_inline_tags(target_text).strip().split()
    for n in (2, 3, 4):
        if len(tgt_words) >= n * max_ngram_repeat:
            counts: dict[tuple[str, ...], int] = {}
            for i in range(len(tgt_words) - n + 1):
                gram = tuple(tgt_words[i : i + n])
                counts[gram] = counts.get(gram, 0) + 1
                if counts[gram] >= max_ngram_repeat:
                    reasons.append("mt_ngram_repetition")
                    break
        if "mt_ngram_repetition" in reasons:
            break
    if (len(tgt_words) >= 12 and len(tgt_words) / max(1, len(src_words)) > max_length_ratio) or (
        len(target_text.strip()) >= 40
        and len(target_text.strip()) / max(1, len(source_text.strip())) > max_length_ratio
    ):
        reasons.append("mt_length_ratio_exceeded")
    return tuple(reasons)


def _enrich_provenance(
    prov: TranslationProvenance, route: TranslationRoute
) -> TranslationProvenance:
    merged_settings = dict(prov.settings)
    merged_settings.setdefault("direction", route.direction)
    merged_settings.setdefault("src_flores_code", route.src_flores_code)
    merged_settings.setdefault("tgt_flores_code", route.tgt_flores_code)
    merged_settings.setdefault("uses_english_pivot", route.uses_english_pivot)
    return prov.model_copy(update={"settings": merged_settings})


def route_and_translate(
    segments: list[RoutedSegmentInput],
    src_lang: str,
    tgt_lang: str,
    translator: DirectTranslator,
    *,
    editor: RewriteClient | None = None,
    tracker: EmaRateTracker | None = None,
    token_limit: int = 1800,
    max_foreign_ratio: float = 0.10,
    expand_parentheticals: bool = True,
) -> RoutedTranslationResult:
    """Translate segments directly via 3-way routing and optional constrained editing.

    Every result is an unapproved proposal requiring source-fidelity review.
    When ``tgt_lang != "en"`` and ``editor`` is provided, the editor runs as a
    minimal spoken-rhythm editor preserving target script and phonetic
    transliterations. Any candidate whose ``foreign_ratio > max_foreign_ratio``
    (default ``0.10``) automatically falls back to the clean IndicTrans2 draft.
    """
    route = select_translation_direction(src_lang, tgt_lang)
    if tracker is not None and tracker.target_language != tgt_lang:
        raise ValueError(
            f"tracker target_language {tracker.target_language!r} does not match "
            f"tgt_lang {tgt_lang!r}"
        )

    prov = translator.provenance()
    if not isinstance(prov, TranslationProvenance):
        raise ValueError("translator must provide typed TranslationProvenance")
    if prov.source_language != src_lang or prov.target_language != tgt_lang:
        raise ValueError(
            f"translator provenance ({prov.source_language}->{prov.target_language}) "
            f"does not match route ({src_lang}->{tgt_lang})"
        )

    if not segments:
        return RoutedTranslationResult(
            route=route,
            provenance=_enrich_provenance(prov, route),
            segments=(),
            tracker=tracker,
        )

    seen: set[str] = set()
    drafts: list[str] = []
    for seg in segments:
        if not seg.segment_id.strip() or not seg.source_text.strip():
            raise ValueError("segment_id and source_text must be nonempty strings")
        if seg.segment_id in seen:
            raise ValueError(f"duplicate segment_id: {seg.segment_id!r}")
        seen.add(seg.segment_id)

        draft = translator.translate(seg.source_text, route.src_flores_code, route.tgt_flores_code)
        if not isinstance(draft, str) or not draft.strip():
            raise ValueError(f"translator returned empty output for {seg.segment_id!r}")
        drafts.append(draft.strip())

    if translator.provenance() != prov:
        raise ValueError("translator provenance changed during translation")

    enriched_prov = _enrich_provenance(prov, route)

    if editor is None:
        expand_flag = expand_parentheticals and tgt_lang == "en"
        results: list[RoutedSegmentResult] = []
        for seg, draft in zip(segments, drafts, strict=True):
            hygiene = sanitize_for_tts(draft, expand_parentheticals=expand_flag)
            clean_text = hygiene.text.strip() or draft
            ratio = _foreign_ratio(clean_text, tgt_lang)
            anomalies = detect_translation_anomaly(seg.source_text, clean_text)
            draft_anomalies = detect_translation_anomaly(seg.source_text, draft)
            notes = list(anomalies)
            notes.extend(f"draft:{item}" for item in draft_anomalies)
            notes.extend(
                screen_cross_language_quantities(seg.source_text, src_lang, clean_text, tgt_lang)
            )
            if ratio > max_foreign_ratio:
                notes.append(f"draft:foreign_ratio_exceeded:{ratio:.3f}")
            if hygiene.requires_review:
                notes.append("draft:tts_hygiene_review")
            budget = (
                tracker.budget_for(seg.active_speech_s, draft=draft)
                if tracker is not None and seg.active_speech_s is not None
                else None
            )
            results.append(
                RoutedSegmentResult(
                    segment_id=seg.segment_id,
                    source_text=seg.source_text,
                    draft_text=draft,
                    primary=clean_text,
                    compact=clean_text,
                    primary_foreign_ratio=ratio,
                    compact_foreign_ratio=ratio,
                    budget=budget,
                    notes=tuple(notes),
                    review_required=True,
                )
            )
        return RoutedTranslationResult(
            route=route,
            provenance=enriched_prov,
            segments=tuple(results),
            tracker=tracker,
        )

    rewrite_inputs = [
        RewriteInput(
            segment_id=seg.segment_id,
            source=seg.source_text,
            draft=draft,
            target_language=tgt_lang,
            active_speech_s=seg.active_speech_s,
        )
        for seg, draft in zip(segments, drafts, strict=True)
    ]
    rewritten = run_rewrite_batches(
        rewrite_inputs,
        editor,
        tracker=tracker,
        token_limit=token_limit,
        max_foreign_ratio=max_foreign_ratio,
        expand_parentheticals=expand_parentheticals,
    )

    routed_results = []
    for seg, draft, rw in zip(segments, drafts, rewritten, strict=True):
        anomalies = detect_translation_anomaly(seg.source_text, rw.primary)
        draft_anomalies = detect_translation_anomaly(seg.source_text, draft)
        compact_anomalies = detect_translation_anomaly(seg.source_text, rw.compact)
        notes = [*rw.notes, *anomalies]
        notes.extend(f"draft:{item}" for item in draft_anomalies)
        notes.extend(f"compact:{item}" for item in compact_anomalies)
        notes.extend(
            screen_cross_language_quantities(seg.source_text, src_lang, rw.primary, tgt_lang)
        )
        notes.extend(
            f"draft:{item}"
            for item in screen_cross_language_quantities(seg.source_text, src_lang, draft, tgt_lang)
        )
        notes.extend(
            f"compact:{item}"
            for item in screen_cross_language_quantities(
                seg.source_text, src_lang, rw.compact, tgt_lang
            )
        )
        draft_ratio = _foreign_ratio(draft, tgt_lang)
        if draft_ratio > max_foreign_ratio:
            notes.append(f"draft:foreign_ratio_exceeded:{draft_ratio:.3f}")
        if sanitize_for_tts(draft).requires_review:
            notes.append("draft:tts_hygiene_review")
        if rw.requires_review:
            notes.append("rewrite:tts_hygiene_review")
        if rw.primary_fallback or rw.compact_fallback:
            notes.append("rewrite:fallback_requires_review")
        routed_results.append(
            RoutedSegmentResult(
                segment_id=seg.segment_id,
                source_text=seg.source_text,
                draft_text=draft,
                primary=rw.primary,
                compact=rw.compact,
                primary_fallback=rw.primary_fallback,
                compact_fallback=rw.compact_fallback,
                primary_foreign_ratio=_foreign_ratio(rw.primary, tgt_lang),
                compact_foreign_ratio=_foreign_ratio(rw.compact, tgt_lang),
                budget=rw.budget,
                notes=tuple(notes),
                review_required=True,
            )
        )
    return RoutedTranslationResult(
        route=route,
        provenance=enriched_prov,
        segments=tuple(routed_results),
        tracker=tracker,
    )


# Stop severe translation artifacts before speech synthesis.
#: Extreme anomaly names emitted by translation_router.detect_translation_anomaly.
#: Ordinary ``mt_ngram_repetition`` also fires on faithful repeated speech, so
#: it is only blocking when the target text itself shows an extreme run.
SEVERE_FLAGS = ("mt_length_ratio_exceeded",)
EXTREME_REPEAT_COUNT = 12
_STRIP = ".,!?;:।॥…\"'()[]{}"


class Passaged(Protocol):
    """Translation fields needed to screen a passage before synthesis."""

    segment_id: str
    notes: Sequence[str]
    target_text: str


@dataclass(frozen=True)
class BlockedPassage:
    """Severe translation flags retained for the review and failure receipt."""

    segment_id: str
    flags: tuple[str, ...]
    notes: tuple[str, ...]


def _tokens(text: str) -> Iterator[str]:
    for raw in text.split():
        token = raw.strip(_STRIP).casefold()
        if token:
            yield token


def has_extreme_repetition(text: str, *, minimum_repeats: int = EXTREME_REPEAT_COUNT) -> bool:
    """Return whether one token repeats consecutively at least ``minimum_repeats`` times."""
    if minimum_repeats < 2:
        raise ValueError("minimum_repeats must be at least 2")
    run_token = None
    run_length = 0
    for token in _tokens(text):
        if token == run_token:
            run_length += 1
        else:
            run_token = token
            run_length = 1
        if run_length >= minimum_repeats:
            return True
    return False


def severe_flags(notes: Iterable[str], target_text: str = "") -> tuple[str, ...]:
    """Return blocking anomaly flags for one passage."""
    flags = [flag for flag in SEVERE_FLAGS if any(flag in note for note in notes)]
    if "mt_ngram_repetition" in " ".join(notes) and has_extreme_repetition(target_text):
        flags.append("mt_ngram_repetition")
    return tuple(flags)


def blocked_passages(passages: Iterable[Passaged]) -> tuple[BlockedPassage, ...]:
    """Return passages that must be corrected before synthesis."""
    blocked = []
    for passage in passages:
        notes = getattr(passage, "notes", ()) or ()
        flags = severe_flags(notes, getattr(passage, "target_text", "") or "")
        if flags:
            blocked.append(
                BlockedPassage(
                    segment_id=passage.segment_id,
                    flags=flags,
                    notes=tuple(str(note) for note in notes),
                )
            )
    return tuple(blocked)


def synthesis_block_message(blocked: Sequence[BlockedPassage]) -> str:
    details = "; ".join(f"{item.segment_id} ({', '.join(item.flags)})" for item in blocked)
    return (
        "severe translation content flags block synthesis: "
        f"{details}. Correct the target text in review before retrying; "
        "no speech was generated for the blocked passage(s)."
    )


def require_synthesis_safe(passages: Iterable[Passaged]) -> None:
    """Raise before synthesis when a passage has a severe translation artifact."""
    blocked = blocked_passages(passages)
    if blocked:
        raise ValueError(synthesis_block_message(blocked))


# Experimental direct-translation timing edits for a single reviewed passage.
class TargetFitEditor(Protocol):
    """Revise the translated wording against its target-language slot."""

    def revise(
        self,
        source: str,
        target: str,
        language: str,
        duration: PassageDuration,
        glossary: dict[str, str],
        feedback: str,
    ) -> str: ...


class OpenAITargetFitEditor:
    """Request one target-language timing revision from a chat endpoint."""

    def __init__(self, client: OpenAICompatibleProvider):
        self.client = client

    def revise(
        self,
        source: str,
        target: str,
        language: str,
        duration: PassageDuration,
        glossary: dict[str, str],
        feedback: str,
    ) -> str:
        payload = {
            "model": self.client.model,
            "temperature": 0,
            "max_tokens": 3000,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Revise the target-language dubbing text for the available slot. "
                        "Preserve the source's facts, names, counts, negation and rankings. "
                        "Preserve contradictions as spoken. Do not invent details. "
                        "If you cannot revise faithfully, return the original text. "
                        'Return JSON only as {"segments": {"candidate": "text"}}.'
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "source": source,
                            "target": target,
                            "target_language": language,
                            "slot_seconds": duration.slot_seconds,
                            "predicted_seconds": duration.predicted_seconds,
                            "verdict": duration.verdict,
                            "suggested_words": duration.target_words,
                            "glossary": glossary,
                            "feedback": feedback,
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
        }
        return self.client._complete(payload)["candidate"]


class DirectCandidate(Contract):
    """One direct-translation candidate with estimated duration and notes."""

    text: Text
    duration: PassageDuration
    notes: list[Text] = []


class DirectFitPassage(Contract):
    """All direct candidates for a passage and the current review selection."""

    segment_id: str
    source: Text
    candidates: list[DirectCandidate]
    selected: int
    review_required: Literal[True] = True
    notes: list[Text] = []


def plan_direct_passage(
    passage: PassageInput,
    source_language: str,
    target_language: str,
    translator: Translator,
    *,
    editor: TargetFitEditor | None = None,
    glossary: Glossary | None = None,
    policy: DurationPolicy | None = None,
    max_attempts: int = 2,
) -> DirectFitPassage:
    """Plan one direct translation and retain all candidate wording for review."""
    from maya_dub.auto_translate import (
        Glossary,
        normalize_target_glossary,
        repair_target_glossary,
        strip_crosstalk,
    )

    info = translator.provenance()
    if info.source_language != source_language or info.target_language != target_language:
        raise ValueError("direct translation adapter has the wrong direction")
    if not 0 <= max_attempts <= 3:
        raise ValueError("max_attempts must be between zero and three")
    source = strip_crosstalk(passage.translation_source or passage.source_text)
    if not source:
        raise ValueError("no primary-speaker text after crosstalk removal")
    policy = policy or DurationPolicy()
    terms = (glossary or Glossary()).relevant(source)
    anchors = tamil_ordinal_anchors(source) if source_language == "ta" else {}

    def candidate(text: str) -> DirectCandidate:
        text = repair_target_glossary(normalize_target_glossary(text, terms), terms)
        if not text.strip():
            raise ValueError("translation produced empty text")
        duration = passage_duration(
            passage.segment_id, text, target_language, passage.slot_seconds, policy
        )
        notes = [
            f"missing source ordinal: {rank}"
            for rank in missing_target_ordinals(text, target_language, anchors)
        ]
        if source_language == "ta":
            notes.extend(
                f"missing source cardinal: {number}"
                for number in missing_tamil_cardinals(source, text, target_language)
            )
        notes.extend(
            f"missing glossary term: {term.target}" for term in terms if term.target not in text
        )
        return DirectCandidate(text=text, duration=duration, notes=notes)

    baseline = candidate(translator.translate(source, source_language))
    candidates = [baseline]
    selected = 0
    feedback = ""
    for _ in range(max_attempts):
        current = candidates[selected]
        if editor is None or current.duration.verdict == "fits":
            break
        try:
            revised = editor.revise(
                source,
                current.text,
                target_language,
                current.duration,
                {
                    spelling: term.target
                    for term in terms
                    for spelling in term.source_terms
                    if spelling in source
                },
                feedback,
            )
        except (ValueError, OSError, KeyError) as error:
            feedback = f"Editor request failed: {error}"
            break
        proposal = candidate(revised)
        reasons = list(proposal.notes)
        fidelity_notes = screen_target_revision(current.text, proposal.text, target_language)
        reasons.extend(
            note for note in fidelity_notes if note.startswith("cardinal quantities changed")
        )
        if proposal.duration.verdict == "too_long":
            reasons.append("predicted duration exceeds speed cap")
        old_error = max(
            0,
            passage.slot_seconds
            - policy.max_gap_seconds
            - current.duration.predicted_seconds / policy.min_speed,
            current.duration.predicted_seconds - policy.max_speed * passage.slot_seconds,
        )
        new_error = max(
            0,
            passage.slot_seconds
            - policy.max_gap_seconds
            - proposal.duration.predicted_seconds / policy.min_speed,
            proposal.duration.predicted_seconds - policy.max_speed * passage.slot_seconds,
        )
        if new_error >= old_error:
            reasons.append("predicted fit did not improve")
        # Semantic fidelity needs independent review, even if timing improves.
        proposal = proposal.model_copy(
            update={"notes": [*reasons, *[note for note in fidelity_notes if note not in reasons]]}
        )
        candidates.append(proposal)
        if not reasons:
            selected = len(candidates) - 1
        feedback = "; ".join(reasons) or "Candidate retained for source review."
    if translator.provenance() != info:
        raise ValueError("direct translator provenance changed")
    return DirectFitPassage(
        segment_id=passage.segment_id,
        source=passage.source_text,
        candidates=candidates,
        selected=selected,
        notes=[
            *passage.source_review_notes,
            *([feedback] if feedback.startswith("Editor request failed:") else []),
            "Source and target wording require bilingual review.",
        ],
    )


# Conservative checks for target-language timing revisions

# Cardinal words are deliberately limited to unambiguous standalone forms.
_CARDINALS = {
    "en": {
        "zero": 0,
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
        "ten": 10,
        "sixty": 60,
    },
    "ta": {
        "ஒன்று": 1,
        "இரண்டு": 2,
        "மூன்று": 3,
        "நான்கு": 4,
        "ஐந்து": 5,
        "ஆறு": 6,
        "ஏழு": 7,
        "எட்டு": 8,
        "ஒன்பது": 9,
        "பத்து": 10,
        "அறுபது": 60,
    },
    "gu": {
        "શૂન્ય": 0,
        "એક": 1,
        "બે": 2,
        "ત્રણ": 3,
        "ચાર": 4,
        "પાંચ": 5,
        "છ": 6,
        "સાત": 7,
        "આઠ": 8,
        "નવ": 9,
        "દસ": 10,
        "સાઠ": 60,
    },
    "te": {
        "సున్నా": 0,
        "ఒకటి": 1,
        "రెండు": 2,
        "మూడు": 3,
        "నాలుగు": 4,
        "ఐదు": 5,
        "ఆరు": 6,
        "ఏడు": 7,
        "ఎనిమిది": 8,
        "తొమ్మిది": 9,
        "పది": 10,
        "అరవై": 60,
    },
    "mr": {
        "एक": 1,
        "दोन": 2,
        "तीन": 3,
        "चार": 4,
        "पाच": 5,
        "सहा": 6,
        "सात": 7,
        "आठ": 8,
        "नऊ": 9,
        "दहा": 10,
        "साठ": 60,
    },
}


def _tokens(text: str) -> list[str]:
    # Combining vowel signs are part of Indic words, but punctuation such as
    # danda must terminate a token just as Latin punctuation does.
    tokens: list[str] = []
    current: list[str] = []
    for char in unicodedata.normalize("NFC", text).casefold():
        if unicodedata.category(char)[0] in {"L", "M", "N"}:
            current.append(char)
        elif current:
            tokens.append("".join(current))
            current = []
    if current:
        tokens.append("".join(current))
    return tokens


def cardinal_counts(text: str, language: str) -> Counter[int]:
    """Count standalone cardinal words and decimal digits in a target draft."""
    words = _CARDINALS.get(language, {})
    result: Counter[int] = Counter()
    for token in _tokens(text):
        if token.isdecimal():
            result[int(token)] += 1
        elif token in words:
            result[words[token]] += 1
    return result


def screen_target_revision(before: str, after: str, language: str) -> list[str]:
    """Flag changed quantities and surface new words for human source review."""
    notes = []
    original = cardinal_counts(before, language)
    revised = cardinal_counts(after, language)
    if original != revised:
        notes.append(f"cardinal quantities changed: {dict(original)} to {dict(revised)}")
    added = sorted(set(_tokens(after)) - set(_tokens(before)))
    if added:
        notes.append("new target wording requires source review: " + ", ".join(added))
    return notes


def screen_cross_language_quantities(
    source: str, source_language: str, target: str, target_language: str
) -> tuple[str, ...]:
    """Flag detectable number changes; no result implies full semantic coverage.

    Only a small standalone-cardinal vocabulary and decimal digits are covered.
    Ambiguous words, inflections, compound numbers and names can produce false
    alarms or be missed. An absent recognized word on either side requires
    review; it does not prove an omission.
    """
    original = cardinal_counts(source, source_language)
    translated = cardinal_counts(target, target_language)
    if not original and not translated:
        return ()
    if original != translated:
        return ("explicit_quantity_mismatch_review",)
    return ()


def missing_tamil_cardinals(source: str, target: str, language: str) -> list[int]:
    """Screen explicit standalone Tamil cardinal words for a target equivalent."""
    expected = set(cardinal_counts(source, "ta"))
    present = cardinal_counts(target, language)
    if language not in _CARDINALS:
        return []
    return sorted(expected - present.keys())


# Source ordinal anchors used by translation fidelity review.
# Restrict matches to unambiguous ordinal forms. Bare முதல் also means "from".
_ORDINALS = (
    ("முதலாவது", "முதலாவதாக", "first", "1st"),
    ("இரண்டாவது", "இரண்டாவதாக", "second", "2nd"),
    ("மூன்றாவது", "மூன்றாவதாக", "third", "3rd"),
    ("நான்காவது", "நான்காவதாக", "fourth", "4th"),
    ("ஐந்தாவது", "ஐந்தாவதாக", "fifth", "5th"),
    ("ஆறாவது", "ஆறாவதாக", "sixth", "6th"),
    ("ஏழாவது", "ஏழாவதாக", "seventh", "7th"),
    ("எட்டாவது", "எட்டாவதாக", "eighth", "8th"),
    ("ஒன்பதாவது", "ஒன்பதாவதாக", "ninth", "9th"),
    ("பத்தாவது", "பத்தாவதாக", "tenth", "10th"),
)
_TAMIL_ORDINALS = {form: word for noun, adverb, word, _ in _ORDINALS for form in (noun, adverb)}
_ENGLISH_ORDINALS = {word: number for _, _, word, number in _ORDINALS}
_ENGLISH_FORMS = {
    form: word for word, number in _ENGLISH_ORDINALS.items() for form in (word, word + "ly", number)
}
_TOKEN = re.compile(r"[\w\u0B80-\u0BFF]+")
_COMPOUND_ORDINAL = re.compile(
    r"\b(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)[ ‐‑-]+"
    r"(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth)\b",
    re.IGNORECASE,
)
_ENGLISH_TOKEN = re.compile(rf"{_COMPOUND_ORDINAL.pattern}|\w+", re.IGNORECASE)

# Whole-token matches keep a longer word or number from satisfying a rank.
# Cases and postpositions are included only for the two benchmark target languages.
_TARGET_TOKEN = re.compile(r"[\w\u0A80-\u0AFF\u0C00-\u0C7F]+")
_TARGET_ORDINALS = {
    "gu": {
        "third": re.compile(r"(?:ત્રીજ|3જ)(?:ો|ી|ું|ા|ાં|ે|ામાં|ાને)|3rd"),
        "fourth": re.compile(r"(?:ચોથ|4થ)(?:ો|ી|ું|ા|ાં|ે|ામાં|ાને)|4th"),
    },
    "te": {
        "third": re.compile(r"(?:మూడవ|మూడో|3వ)(?:ది|దిగా|దైన|గా|ది(?:కి|లో))?|3rd"),
        "fourth": re.compile(r"(?:నాలుగవ|నాల్గవ|నాలుగో|నాల్గో|4వ)(?:ది|దిగా|దైన|గా|ది(?:కి|లో))?|4th"),
    },
}


def tamil_ordinal_anchors(source_text: str) -> dict[str, str]:
    """Return recognized standalone Tamil spellings and the ranks they express."""
    anchors = {}
    for token in _TOKEN.findall(source_text):
        ordinal = _TAMIL_ORDINALS.get(unicodedata.normalize("NFC", token))
        if ordinal:
            anchors[token] = ordinal
    return anchors


def missing_english_ordinals(english: str, anchors: dict[str, str]) -> list[str]:
    """List source ranks with no explicit English counterpart in source order.

    This lexical screen checks presence. It cannot verify which entity holds a rank.
    """
    present = {_ENGLISH_FORMS.get(token.casefold()) for token in _ENGLISH_TOKEN.findall(english)}
    return [word for word in dict.fromkeys(anchors.values()) if word not in present]


def normalize_anchored_english_ordinals(text: str, anchors: dict[str, str]) -> str:
    """Canonicalize equivalent ranks in a comparison copy of an English candidate."""
    ranks = set(anchors.values())

    def replace(match: re.Match[str]) -> str:
        token = match.group()
        word = _ENGLISH_FORMS.get(token.casefold())
        return word if word is not None and word in ranks else token

    return _ENGLISH_TOKEN.sub(replace, text)


def missing_target_ordinals(text: str, language: str, anchors: dict[str, str]) -> list[str]:
    """List missing *checked* ranks. Other ranks and languages need linguistic review."""
    if language == "en":
        return missing_english_ordinals(text, anchors)
    patterns = _TARGET_ORDINALS.get(language, {})
    checked = [word for word in dict.fromkeys(anchors.values()) if word in patterns]
    if not checked:
        return []
    normalized = unicodedata.normalize("NFC", text.casefold())
    normalized = "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in normalized)
    tokens = _TARGET_TOKEN.findall(normalized)
    return [
        word for word in checked if not any(patterns[word].fullmatch(token) for token in tokens)
    ]
