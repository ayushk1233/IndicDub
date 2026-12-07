"""Run one target-language translation through a validated English pivot.

The path is deliberately linear and checkable:

    source passage -> English -> edited English -> target passage

Every model edit is followed by deterministic checks before the text can move on.
The English edit is the only place a small local LLM is used; the final Indic text
comes from the translation model, not from the editor. When a target passage is
predicted too long, the editor shortens the *English pivot* and the pivot is
re-translated, because editing the Indic text directly is harder to validate.

Duration estimates guide wording proposals only; measured audio determines fit.
"""

import difflib
import math
import re
import unicodedata
from hashlib import sha256
from typing import Annotated, Literal, Protocol

from pydantic import Field

from maya_dub.contracts import (
    Contract,
    Identifier,
    Language,
    PositiveSeconds,
    SegmentsRecord,
    Sha256,
    SourceRecord,
    Text,
    TranscriptRecord,
    TranslationItem,
    TranslationRecord,
    Versioned,
    digest,
)
from maya_dub.duration_model import DurationPolicy, PassageDuration, passage_duration
from maya_dub.groq_rewrite import PolishTarget, validate_polish
from maya_dub.timing_rewrite import LLMRateLimitError, _negated
from maya_dub.translation_draft import (
    TranslationDraft,
    TranslationProvenance,
    normalize_english_numbers,
)
from maya_dub.translation_router import (
    cardinal_counts,
    detect_translation_anomaly,
    missing_english_ordinals,
    missing_target_ordinals,
    normalize_anchored_english_ordinals,
    screen_cross_language_quantities,
    tamil_ordinal_anchors,
)
from maya_dub.tts_text_hygiene import check_script_purity, normalize_english_ages, strip_inline_tags

_DIGITS = re.compile(r"\d+")
_ENGLISH_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_EDIT_FUNCTION_WORDS = frozenset(
    "a an and are as at be been being but by did do does for from had has have "
    "i in is it its me my of on or our that the their there these they this those "
    "to was we were which who will with you your am very truly really specifically "
    "especially also both all about then than so just well can should would".split()
)


class GlossaryTerm(Contract):
    """One proper name, with the spellings each model may produce.

    `source_terms` are spellings that can appear in the source transcript;
    `english_variants` are spellings the source->English model is known to produce.
    `target_variants` are spellings either translation model is known to produce.
    The canonical `english` and `target` spellings are the only ones that may
    survive into the delivered text.
    """

    source_terms: list[Text] = []
    english: Text
    english_variants: list[Text] = []
    target: Text
    target_variants: list[Text] = []


class Glossary(Contract):
    terms: list[GlossaryTerm] = []

    def relevant(self, text: str) -> list[GlossaryTerm]:
        return [
            term
            for term in self.terms
            if any(value in text for value in term.source_terms)
            or any(value in text for value in term.english_variants)
            or term.english in text
        ]


class AutoTranslatePolicy(Contract):
    # Estimates guide proposals; measured audio determines the actual fit.
    duration: DurationPolicy = DurationPolicy(min_speed=1.0, max_speed=1.18, max_gap_seconds=1.0)
    maximum_shorten_attempts: Annotated[int, Field(ge=0, le=3)] = 2
    maximum_expand_attempts: Annotated[int, Field(ge=0, le=3)] = 1


class PassageInput(Contract):
    segment_id: Identifier
    source_text: Text
    slot_seconds: PositiveSeconds
    translation_source: Text | None = None
    source_review_notes: list[Text] = []


class TranslationCandidate(Contract):
    operation: Literal["baseline", "edit", "expand", "shorten"]
    english: str | None = None
    target_text: Text | None = None
    duration: PassageDuration | None = None
    reasons: list[Text] = []


class PassageTranslation(Contract):
    segment_id: Identifier
    source_text: Text
    raw_english: Text | None = None
    candidates: list[TranslationCandidate] = []
    selected_candidate: int | None = None
    english: Text
    target_text: Text
    verdict: Literal["fits", "too_long", "too_short"]
    predicted_seconds: float
    predicted_speed: float
    target_words: int
    shorten_attempts: Annotated[int, Field(ge=0)]
    expand_attempts: Annotated[int, Field(ge=0)] = 0
    flagged: bool
    notes: list[Text]
    editor_status: Literal["applied", "rejected", "rate_limited", "not_needed"] = "not_needed"


class AutoTranslationReport(Versioned):
    record_type: Literal["maya_auto_translation"] = "maya_auto_translation"
    source_language: Language
    target_language: Language
    provider: Text
    policy: AutoTranslatePolicy
    passages: list[PassageTranslation]
    fits: int
    too_long: int
    too_short: int
    flagged: int
    notes: list[Text]
    editor_rate_limited: bool = False
    editor_applied: int = 0
    editor_rejected: int = 0
    editor_not_needed: int = 0
    raw_mt_passages: int = 0


class Translator(Protocol):
    def provenance(self): ...

    def translate(self, text: str, source_language: str) -> str: ...


class EnglishEditor(Protocol):
    def method(self) -> str: ...

    def polish(self, targets: list[PolishTarget]) -> dict[str, str]: ...

    def shorten(self, target: PolishTarget) -> str: ...

    def lengthen(self, target: PolishTarget) -> str: ...


def _numbers(text: str) -> set[str]:
    return set(_DIGITS.findall(text))


_CROSSTALK = re.compile(
    r"[\(\[]\s*(?:இன்னொரு குரல்|மற்றொரு குரல்|another voice|other voice)"
    r"\s*:[^\)\]]*[\)\]]",
    re.IGNORECASE,
)


def strip_crosstalk(text: str) -> str:
    """Remove a marked second-speaker aside before translation.

    The review transcript can contain crosstalk that is not part of the speaker's
    intended line. Translating it overflows short slots, so only the explicitly
    marked aside is removed; ordinary parentheses are kept.
    """
    return " ".join(_CROSSTALK.sub(" ", text).split())


def _normalize_aliases(text: str, mapping: dict[str, str]) -> str:
    """Replace known name variants with one spelling, longest variant first.

    Indic names take case/postposition suffixes, so a multi-letter alias may be
    followed by another letter (``કેમેરોન હાઇલેન્ડઝમાં``). Short aliases still
    require a right boundary to avoid replacing inside unrelated words.
    """
    canonicals = set(mapping.values())
    for alias in sorted(mapping, key=len, reverse=True):
        canonical = mapping[alias]
        if not alias or alias == canonical:
            continue
        if any(alias != value and alias in value for value in canonicals):
            continue
        boundary = r"(?!\w)" if len(alias) < 4 else ""
        text = re.sub(
            rf"(?<!\w){re.escape(alias)}{boundary}",
            lambda _match, value=canonical: value,
            text,
        )
    return " ".join(text.split())


def normalize_english_glossary(text: str, terms: list[GlossaryTerm]) -> str:
    # Match complete English names once so an existing canonical spelling protects
    # itself and a shorter variant elsewhere in the same sentence can still be fixed.
    mapping = {alias: term.english for term in terms for alias in term.english_variants}
    mapping.update({term.english: term.english for term in terms})
    if mapping:
        names = "|".join(re.escape(name) for name in sorted(mapping, key=len, reverse=True))
        text = re.sub(rf"(?<!\w)(?:{names})(?!\w)", lambda match: mapping[match[0]], text)
    return " ".join(text.split())


def normalize_target_glossary(text: str, terms: list[GlossaryTerm]) -> str:
    mapping = {}
    for term in terms:
        variants = term.target_variants
        if term.target in text:
            variants = [variant for variant in variants if variant not in term.target]
        for variant in variants:
            mapping[variant] = term.target
        mapping[term.english] = term.target
    return _normalize_aliases(text, mapping)


def _skeleton(value: str) -> str:
    """Drop Indic combining marks so vowel-sign spelling differences compare equal."""
    return "".join(char for char in value if unicodedata.category(char) not in ("Mn", "Mc"))


def _similarity(left: str, right: str) -> float:
    return difflib.SequenceMatcher(None, _skeleton(left), _skeleton(right)).ratio()


def _affixes(token: str) -> tuple[str, str, str]:
    """Split punctuation from a token without treating Indic vowel signs as punctuation."""
    match = re.match(r"^([^\w\u0900-\u0DFF]*)(.*?)([^\w\u0900-\u0DFF]*)$", token, re.S)
    assert match is not None
    return match.group(1), match.group(2), match.group(3)


def _token_match(core: str, canonical: str) -> tuple[float, str] | None:
    """Match one name token, allowing a short case/postposition suffix.

    Returns the similarity and the suffix to reattach, or `None` when the token is
    too different. The split point stays near the canonical length so a long
    trailing word cannot be swallowed as a suffix.
    """
    if not core:
        return None
    low = max(1, len(canonical) - 1)
    high = min(len(core), len(canonical) + 3)
    best = None
    for cut in range(low, high + 1):
        suffix = core[cut:]
        if len(suffix) > 6:
            continue
        score = _similarity(core[:cut], canonical) - 0.05 * abs(cut - len(canonical))
        if best is None or score > best[0]:
            best = (score, suffix)
    return best


def repair_target_glossary(text: str, terms: list[GlossaryTerm]) -> str:
    """Repair an unlisted transliteration of a known name.

    Translation models invent new spellings (``કેમરૂન હાઇલેન્ડઝમાં``) that no
    finite alias list can cover. For each name that is absent, compare consonant
    skeletons and allow one short suffix, then restore the canonical spelling
    while keeping that suffix. The check is deliberately conservative: every
    token of a multi-word name must match, so ordinary words are left alone.
    """
    tokens = text.split()
    for term in terms:
        if term.target in text:
            continue
        canonical = term.target.split()
        if not canonical:
            continue
        cores = [_affixes(token) for token in tokens]
        index = 0
        while index <= len(tokens) - len(canonical):
            window = cores[index : index + len(canonical)]
            matched = True
            for position, (_, core, _) in enumerate(window[:-1]):
                if _similarity(core, canonical[position]) < 0.8:
                    matched = False
                    break
            if not matched:
                index += 1
                continue
            last = _token_match(window[-1][1], canonical[-1])
            if last is None or last[0] < 0.75:
                index += 1
                continue
            _, suffix = last
            replacement = list(canonical)
            replacement[-1] = canonical[-1] + suffix
            leading = window[0][0]
            trailing = window[-1][2]
            replacement[0] = leading + replacement[0]
            replacement[-1] = replacement[-1] + trailing
            tokens[index : index + len(canonical)] = replacement
            cores = [_affixes(token) for token in tokens]
            index += len(canonical)
    return " ".join(tokens)


def _english_budget(english_words: int, target_words: int, current_target_words: int) -> int:
    """Translate the target-language word budget into an English word budget."""
    if english_words <= 1 or current_target_words <= 0:
        return 0
    scaled = math.floor(english_words * target_words / current_target_words)
    return max(1, min(english_words - 1, scaled))


def _expand_budget(english_words: int, target_words: int, current_target_words: int) -> int:
    """English word budget for filling a slot that is currently too short."""
    if english_words <= 0 or current_target_words <= 0:
        return 0
    if target_words <= current_target_words:
        return 0
    scaled = math.ceil(english_words * target_words / current_target_words)
    return max(english_words + 1, scaled)


def _content_words(text: str) -> set[str]:
    return {word.casefold() for word in _ENGLISH_WORD.findall(text)} - _EDIT_FUNCTION_WORDS


def _editor_candidate(
    editor: EnglishEditor,
    target: PolishTarget,
    mode: Literal["edit", "expand", "shorten"],
    terms: list[GlossaryTerm],
) -> TranslationCandidate:
    proposal = None
    try:
        if mode == "edit":
            proposal = editor.polish([target])[target.segment_id]
        elif mode == "shorten":
            proposal = editor.shorten(target)
        else:
            proposal = editor.lengthen(target)
        # Word counts guide the editor. Only the translated duration establishes fit.
        edited = normalize_english_glossary(proposal, terms)
        baseline = normalize_anchored_english_ordinals(target.draft, target.source_anchors)
        comparison = normalize_anchored_english_ordinals(edited, target.source_anchors)
        validate_polish(
            target.model_copy(update={"target_words": 0, "draft": baseline}), comparison
        )
    except LLMRateLimitError:
        raise
    except (KeyError, ValueError, OSError) as error:
        return TranslationCandidate(
            operation=mode, english=proposal, reasons=[f"English edit rejected ({error})"]
        )
    candidate = TranslationCandidate(operation=mode, english=normalize_english_numbers(edited))
    before = _content_words(baseline)
    after = _content_words(normalize_english_numbers(comparison))
    added = sorted(after - before - set(target.source_anchors.values()))
    removed = sorted(before - after)
    if added:
        candidate.reasons.append("added words requiring source review: " + ", ".join(added))
    if removed:
        candidate.reasons.append("omitted words requiring source review: " + ", ".join(removed))
    return candidate


def _check_passage(
    english: str,
    target_text: str,
    terms: list[GlossaryTerm],
    target_language: str,
    anchors: dict[str, str],
) -> list[str]:
    """Hard and soft checks that need no model, run before a passage can ship."""
    notes = [
        f"English pivot missing source ordinal: {rank}"
        for rank in missing_english_ordinals(english, anchors)
    ]
    notes.extend(
        f"target missing source ordinal: {rank}"
        for rank in missing_target_ordinals(target_text, target_language, anchors)
    )
    if _numbers(english) != _numbers(target_text):
        notes.append("target digits differ from the English pivot")
    if target_language != "en" and cardinal_counts(english, "en"):
        notes.extend(
            "English-to-target: " + warning
            for warning in screen_cross_language_quantities(
                english, "en", target_text, target_language
            )
        )
    if target_language != "en":
        _, foreign_ratio = check_script_purity(strip_inline_tags(target_text), target_language)
        if foreign_ratio > 0.10:
            notes.append(f"target script purity: foreign ratio {foreign_ratio:.3f} exceeds 0.10")
        notes.extend(
            "target: " + warning for warning in detect_translation_anomaly(english, target_text)
        )
    for term in terms:
        if term.target not in target_text:
            notes.append(f"glossary spelling {term.target!r} is missing from the target")
    if _negated(english, "en") and not _negated(target_text, target_language):
        notes.append("English negation marker did not survive translation")
    return notes


def _evaluate_candidate(
    candidate: TranslationCandidate,
    passage: PassageInput,
    terms: list[GlossaryTerm],
    target_language: str,
    english_to_target: Translator | None,
    policy: DurationPolicy,
) -> TranslationCandidate:
    pivot = candidate.english
    assert pivot
    if target_language == "en":
        pivot = normalize_english_ages(pivot)
        candidate = candidate.model_copy(update={"english": pivot})
    text = pivot if english_to_target is None else english_to_target.translate(pivot, "en")
    if not text.strip():
        raise ValueError(
            f"{passage.segment_id}: {candidate.operation} produced an empty translation"
        )
    text = normalize_target_glossary(text, terms)
    if target_language != "en":
        text = repair_target_glossary(text, terms)
    duration = passage_duration(
        passage.segment_id, text, target_language, passage.slot_seconds, policy
    )
    return candidate.model_copy(update={"target_text": text, "duration": duration})


def _fit_error(duration: PassageDuration, slot: float, policy: DurationPolicy) -> float:
    return max(
        0.0,
        slot - policy.max_gap_seconds - duration.predicted_seconds / policy.min_speed,
        duration.predicted_seconds - slot * policy.max_speed,
    )


def translate_passages(
    passages: list[PassageInput],
    source_language: str,
    target_language: str,
    source_to_english: Translator | None,
    english_to_target: Translator | None,
    *,
    editor: EnglishEditor | None = None,
    glossary: Glossary | None = None,
    policy: AutoTranslatePolicy | None = None,
) -> AutoTranslationReport:
    """Keep the baseline and evaluate bounded English edits against each target slot."""
    if not passages:
        raise ValueError("auto translation needs at least one passage")
    policy = policy or AutoTranslatePolicy()
    glossary = glossary or Glossary()
    seen: set[str] = set()
    for passage in passages:
        if passage.segment_id in seen:
            raise ValueError(f"duplicate passage id {passage.segment_id!r}")
        seen.add(passage.segment_id)

    if source_language == "en":
        if source_to_english is not None:
            raise ValueError("English source must not supply a source->English adapter")
    else:
        if source_to_english is None:
            raise ValueError(f"{source_language}->en adapter is required")
        source_info = source_to_english.provenance()
        if source_info.source_language != source_language or source_info.target_language != "en":
            raise ValueError("source->English adapter has the wrong direction")
    if target_language == "en":
        if english_to_target is not None:
            raise ValueError("English target must not supply an English->target adapter")
    else:
        if english_to_target is None:
            raise ValueError(f"en->{target_language} adapter is required")
        target_info = english_to_target.provenance()
        if target_info.source_language != "en" or target_info.target_language != target_language:
            raise ValueError("English->target adapter has the wrong direction")

    results: list[PassageTranslation] = []
    editor_rate_limited = False
    for passage_index, passage in enumerate(passages):
        source_notes: list[str] = []
        source_for_translation = passage.translation_source or passage.source_text
        cleaned = strip_crosstalk(source_for_translation)
        if not cleaned:
            raise ValueError(
                f"{passage.segment_id}: no primary-speaker text after crosstalk removal"
            )
        if cleaned != source_for_translation:
            source_notes.append("second-speaker crosstalk removed before translation")
            source_for_translation = cleaned
        terms = glossary.relevant(source_for_translation)
        if source_language == "en":
            english = source_for_translation
        else:
            english = source_to_english.translate(source_for_translation, source_language)
        if not english.strip():
            raise ValueError(f"{passage.segment_id}: source->English produced empty text")

        raw_english = english
        anchors = tamil_ordinal_anchors(source_for_translation) if source_language == "ta" else {}
        spellings = {
            spelling: term.english
            for term in terms
            for spelling in term.source_terms
            if spelling in source_for_translation
        }

        baseline = TranslationCandidate(
            operation="baseline",
            english=normalize_english_numbers(normalize_english_glossary(raw_english, terms)),
        )
        baseline = _evaluate_candidate(
            baseline, passage, terms, target_language, english_to_target, policy.duration
        )
        candidates = [baseline]
        selected = 0
        attempts = {"expand": 0, "shorten": 0}
        operation = "edit"
        feedback = ""
        initial_rejection = []
        while editor is not None and not editor_rate_limited:
            current = candidates[selected]
            duration = current.duration
            assert duration and current.english and current.target_text
            budget = 0
            if operation != "edit":
                if duration.verdict == "fits":
                    break
                operation = "expand" if duration.verdict == "too_short" else "shorten"
                limit = (
                    policy.maximum_expand_attempts
                    if operation == "expand"
                    else policy.maximum_shorten_attempts
                )
                if attempts[operation] >= limit:
                    break
                budget_fn = _expand_budget if operation == "expand" else _english_budget
                target_words = duration.target_words
                if operation == "expand":
                    # The duration model and word-count heuristic can disagree:
                    # a predicted underfill still needs an opportunity to propose
                    # a faithful expansion when their word target is smaller.
                    target_words = max(target_words, duration.current_words + 1)
                budget = budget_fn(
                    len(current.english.split()), target_words, duration.current_words
                )
                if budget <= 0:
                    break
                attempts[operation] += 1
            target = PolishTarget(
                segment_id=passage.segment_id,
                source=source_for_translation,
                draft=current.english,
                target_language="en",
                glossary=spellings,
                target_words=budget,
                source_anchors=anchors,
                retry_feedback=feedback,
                previous_source=(passages[passage_index - 1].source_text if passage_index else ""),
                next_source=(
                    passages[passage_index + 1].source_text
                    if passage_index + 1 < len(passages)
                    else ""
                ),
            )
            try:
                option = _editor_candidate(editor, target, operation, terms)
            except LLMRateLimitError as error:
                editor_rate_limited = True
                candidates.append(
                    TranslationCandidate(operation=operation, reasons=[f"LLM rate limit: {error}"])
                )
                break
            if not option.reasons and option.english == current.english:
                option.reasons.append("wording unchanged")
            if not option.reasons:
                option = _evaluate_candidate(
                    option, passage, terms, target_language, english_to_target, policy.duration
                )
                assert option.duration and option.target_text and option.english
                old_checks = _check_passage(
                    current.english, current.target_text, terms, target_language, anchors
                )
                new_checks = _check_passage(
                    option.english, option.target_text, terms, target_language, anchors
                )
                option.reasons.extend(sorted(set(new_checks) - set(old_checks)))
                previous_error = _fit_error(duration, passage.slot_seconds, policy.duration)
                next_error = _fit_error(option.duration, passage.slot_seconds, policy.duration)
                if option.duration.verdict == "too_long" and duration.verdict != "too_long":
                    option.reasons.append("would exceed the speed cap")
                elif (
                    (duration.verdict == "fits" and option.duration.verdict != "fits")
                    or next_error > previous_error
                    or (operation != "edit" and next_error >= previous_error)
                ):
                    option.reasons.append("translated wording did not improve the predicted fit")
            candidates.append(option)
            if not option.reasons:
                selected = len(candidates) - 1
                feedback = ""
            else:
                feedback = (
                    "Previous proposal: " + repr(option.english) + ". " + ". ".join(option.reasons)
                )
                if operation == "edit" and option.reasons != ["wording unchanged"]:
                    initial_rejection = [
                        "Initial English edit rejected: " + ". ".join(option.reasons)
                    ]
            operation = "fit"

        final = candidates[selected]
        english, target_text, duration = final.english, final.target_text, final.duration
        assert english and target_text and duration
        if selected > 0:
            editor_status = "applied"
        elif initial_rejection:
            # An editor proposal was rejected by validation and the baseline was kept.
            editor_status = "rejected"
        elif editor is not None and editor_rate_limited:
            # Quota unavailability is not a fidelity concern; the baseline is raw MT.
            editor_status = "rate_limited"
        else:
            editor_status = "not_needed"
        quality = list(passage.source_review_notes)
        quality.extend(_check_passage(english, target_text, terms, target_language, anchors))
        if source_language != "en" and cardinal_counts(source_for_translation, source_language):
            quality.extend(
                "source-to-raw-English: " + warning
                for warning in screen_cross_language_quantities(
                    source_for_translation, source_language, raw_english, "en"
                )
            )
            quality.extend(
                "source-to-final-English: " + warning
                for warning in screen_cross_language_quantities(
                    source_for_translation, source_language, english, "en"
                )
            )
        if selected == 0:
            quality.extend(initial_rejection)
        timing_notes = []
        if duration.verdict == "too_long":
            timing_notes.append(
                f"predicted overflow at the speed cap for the {passage.slot_seconds:.2f}s slot; "
                "measure generated audio"
            )
        if duration.verdict == "too_short":
            timing_notes.append(
                f"predicted underfill: {duration.predicted_gap_seconds:.3f}s unused; "
                "natural silence is allowed"
            )
        results.append(
            PassageTranslation(
                segment_id=passage.segment_id,
                source_text=passage.source_text,
                raw_english=raw_english,
                english=english,
                target_text=target_text,
                verdict=duration.verdict,
                predicted_seconds=duration.predicted_seconds,
                predicted_speed=duration.predicted_speed,
                target_words=duration.target_words,
                candidates=candidates,
                selected_candidate=selected,
                shorten_attempts=attempts["shorten"],
                expand_attempts=attempts["expand"],
                flagged=bool(quality),
                notes=[*source_notes, *quality, *timing_notes],
                editor_status=editor_status,
            )
        )

    if source_language != "en":
        if source_to_english.provenance() != source_info:
            raise ValueError("source->English adapter provenance changed during translation")
    if target_language != "en":
        if english_to_target.provenance() != target_info:
            raise ValueError("English->target adapter provenance changed during translation")

    engines = []
    if source_language != "en":
        engines.append(source_info.engine)
    if target_language != "en":
        engines.append(target_info.engine)
    if editor is not None:
        engines.append(editor.method())
    counts = {
        "fits": sum(item.verdict == "fits" for item in results),
        "too_long": sum(item.verdict == "too_long" for item in results),
        "too_short": sum(item.verdict == "too_short" for item in results),
    }
    raw_mt_passages = sum(
        1
        for item in results
        if item.selected_candidate == 0 and (editor is None or item.editor_status == "rate_limited")
    )
    return AutoTranslationReport(
        schema_version="1.0",
        source_language=source_language,
        target_language=target_language,
        provider="; ".join(engines) or "identity",
        policy=policy,
        passages=results,
        fits=counts["fits"],
        too_long=counts["too_long"],
        too_short=counts["too_short"],
        flagged=sum(item.flagged for item in results),
        notes=[
            "The English pivot is checked before English->target translation.",
            "Target digits and glossary spellings are checked after translation.",
            "Duration estimates are advisory; measured audio determines timing fit.",
            "A flagged passage needs correction before synthesis; it is not silently shipped.",
            "Editor quota skips are not fidelity flags; editor_status records whether an edit "
            "was applied, rejected, skipped for quota, or not needed, and raw_mt_passages "
            "counts baseline-final passages when the editor was unavailable.",
        ]
        + (
            ["LLM rate limited; later editor requests were skipped (not a fidelity flag)"]
            if editor_rate_limited
            else []
        ),
        editor_rate_limited=editor_rate_limited,
        editor_applied=sum(item.editor_status == "applied" for item in results),
        editor_rejected=sum(item.editor_status == "rejected" for item in results),
        editor_not_needed=sum(item.editor_status == "not_needed" for item in results),
        raw_mt_passages=raw_mt_passages,
    )


def build_translation_record(
    report: AutoTranslationReport,
    *,
    job_id: Identifier,
    source_sha256: Sha256,
    method: str,
    allow_flagged: bool = False,
) -> TranslationRecord:
    """Convert a report after explicit consent for flagged, unreviewed drafts.

    A translation record cannot carry per-segment warnings. Preserve a digest
    and review marker in its method; the full warnings belong in the report and
    draft provenance. Explicit allowance does not approve the translation.
    """
    if type(allow_flagged) is not bool:
        raise ValueError("allow_flagged must be a boolean")
    flagged_ids = [item.segment_id for item in report.passages if item.flagged]
    if report.flagged != len(flagged_ids):
        raise ValueError("report flagged count differs from passage flags")
    if flagged_ids and not allow_flagged:
        raise ValueError("flagged translation requires explicit allow_flagged and review")
    method += f"; auto-report-sha256={digest(report)}"
    if flagged_ids:
        method += f"; flagged segments {','.join(flagged_ids)} require review"
    return TranslationRecord(
        schema_version="1.0",
        job_id=job_id,
        source_sha256=source_sha256,
        source_language=report.source_language,
        target_language=report.target_language,
        translations=[
            TranslationItem(segment_id=item.segment_id, text=item.target_text)
            for item in report.passages
        ],
        method=method,
    )


def build_provenance(
    source_language: str,
    target_language: str,
    source_info: TranslationProvenance | None,
    target_info: TranslationProvenance | None,
    *,
    editor_method: str | None = None,
) -> TranslationProvenance:
    """Describe the whole two-model path as one provenance record."""
    if source_language == "en":
        if source_info is not None:
            raise ValueError("English source has no source->English model")
    elif (
        source_info is None
        or source_info.source_language != source_language
        or source_info.target_language != "en"
    ):
        raise ValueError("source->English provenance has the wrong direction")
    if target_language == "en":
        if target_info is not None:
            raise ValueError("English target has no English->target model")
    elif (
        target_info is None
        or target_info.source_language != "en"
        or target_info.target_language != target_language
    ):
        raise ValueError("English->target provenance has the wrong direction")
    parts = [info for info in (source_info, target_info) if info is not None]
    combined = sha256(
        "".join(f"{info.model_files_sha256}:{info.model_revision}" for info in parts).encode(
            "ascii"
        )
    ).hexdigest()
    return TranslationProvenance(
        engine="auto-english-pivot",
        engine_version="+".join(info.engine_version for info in parts) or "identity",
        model_id=" -> ".join(info.model_id for info in parts) or "identity",
        model_revision=parts[-1].model_revision if parts else "0" * 40,
        model_files_sha256=combined,
        source_language=source_language,
        target_language=target_language,
        settings={
            "device": "cpu",
            "pivot_language": "en",
            "editor": editor_method or "none",
            "source_model_id": source_info.model_id if source_info else "none",
            "target_model_id": target_info.model_id if target_info else "none",
            "local_files_only": True,
        },
    )


def build_translation_draft(
    report: AutoTranslationReport,
    source: SourceRecord,
    transcript: TranscriptRecord,
    segments: SegmentsRecord,
    provenance: TranslationProvenance,
    *,
    allow_flagged: bool = False,
) -> TranslationDraft:
    """Bind the report to the same immutable transcript and segment identities."""
    if (
        transcript.job_id != source.job_id
        or segments.job_id != source.job_id
        or transcript.source_sha256 != source.source_sha256
        or segments.source_sha256 != source.source_sha256
        or transcript.language != source.source_language
    ):
        raise ValueError("translation source, transcript and segment identities differ")
    if provenance.source_language != report.source_language:
        raise ValueError("provenance source language differs from the report")
    if provenance.target_language != report.target_language:
        raise ValueError("provenance target language differs from the report")
    if provenance.settings.get("device") != "cpu":
        raise ValueError("translation provenance must explicitly use CPU")
    if len(transcript.passages) != len(segments.segments):
        raise ValueError("each translation segment must match one transcript passage")
    if len(report.passages) != len(segments.segments):
        raise ValueError("report must cover every segment exactly")
    for passage, segment, result in zip(
        transcript.passages, segments.segments, report.passages, strict=True
    ):
        if (
            result.segment_id != segment.segment_id
            or passage.text != result.source_text
            or passage.start_seconds != segment.start_seconds
            or passage.end_seconds != segment.end_seconds
        ):
            raise ValueError("report passage differs from transcript or segment boundaries")
        if (
            segment.start_seconds < source.excerpt.start_seconds
            or segment.slot_end_seconds > source.excerpt.end_seconds
        ):
            raise ValueError("segment slot is outside the source excerpt")
    translation = build_translation_record(
        report,
        job_id=source.job_id,
        source_sha256=source.source_sha256,
        method=f"Automatic {provenance.engine}; {provenance.model_id}",
        allow_flagged=allow_flagged,
    )
    flagged = {item.segment_id: list(item.notes) for item in report.passages if item.flagged}
    if flagged:
        reserved = {"auto_translation_report_sha256", "auto_translation_review_flags"}
        if reserved & provenance.settings.keys():
            raise ValueError("provenance contains reserved auto-translation fields")
        provenance = provenance.model_copy(
            update={
                "settings": {
                    **provenance.settings,
                    "auto_translation_report_sha256": digest(report),
                    "auto_translation_review_flags": flagged,
                }
            }
        )
    return TranslationDraft(
        schema_version="1.0",
        source_digest=digest(source),
        transcript_digest=digest(transcript),
        segments_digest=digest(segments),
        source_texts={item.segment_id: item.source_text for item in report.passages},
        provenance=provenance,
        translation=translation,
    )
