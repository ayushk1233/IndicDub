"""Prepare review revisions that lengthen or shorten predicted speech.

Coverage estimates guide which passages need a new draft. The edit checks preserve
numbers, and shortening also screens for obvious negation loss. Applying a proposal
creates an unapproved revision without generating audio.
"""

import json
import math
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Annotated, Literal, Protocol

from pydantic import Field

from maya_dub.bundles.io import read_record
from maya_dub.contracts import (
    Contract,
    ReviewInputs,
    TranslationItem,
    TranslationRecord,
    Versioned,
)
from maya_dub.duration_model import (
    DurationPolicy,
    estimate_seconds,
    plan_durations,
    target_word_count,
)
from maya_dub.review import load_snapshot, prepare_review

_DIGITS = re.compile(r"\d+")


class LLMRateLimitError(ValueError):
    """The provider could not serve the request within bounded retries."""


class ExpansionPolicy(Contract):
    """Timing limits for drafting longer translations of short passages."""

    words_per_second: Annotated[float, Field(gt=0, le=10)] = 2.38
    duration_model: Literal["words-per-second", "maya-prior"] = "words-per-second"
    threshold_seconds: Annotated[float, Field(ge=0, le=10)] = 1.0
    target_gap_seconds: Annotated[float, Field(ge=0, lt=1.0)] = 0.5
    maximum_overshoot: Annotated[float, Field(ge=0, le=1)] = 0.25


class ExpansionTarget(Contract):
    """Underfilled passage with an estimated word budget."""

    segment_id: str
    slot_seconds: float
    current_words: int
    target_words: int
    estimated_current_seconds: float
    estimated_gap_seconds: float


class TimingExpansionReport(Versioned):
    """Review evidence for an expansion revision and its proposed edits."""

    record_type: Literal["maya_timing_expansion"] = "maya_timing_expansion"
    job_id: str
    base_inputs_digest: str
    policy: ExpansionPolicy
    targets: list[ExpansionTarget]
    applied: list[str]
    provider: str
    notes: list[str]


class ExpansionProvider(Protocol):
    def method(self) -> str: ...

    def propose(self, targets: list[ExpansionTarget], inputs: ReviewInputs) -> dict[str, str]: ...


def plan_expansion(inputs: ReviewInputs, policy: ExpansionPolicy) -> list[ExpansionTarget]:
    """Name the passages whose estimated speech is more than the threshold short."""
    texts = {row.segment_id: row.text for row in inputs.translation.translations}
    language = inputs.translation.target_language
    targets = []
    for segment in inputs.segments.segments:
        slot = segment.slot_end_seconds - segment.start_seconds
        text = texts[segment.segment_id]
        words = len(text.split())
        if policy.duration_model == "maya-prior":
            estimated = estimate_seconds(text, language)
            target_words = target_word_count(
                text,
                language,
                slot,
                DurationPolicy(
                    max_gap_seconds=policy.threshold_seconds,
                    target_gap_seconds=policy.target_gap_seconds,
                ),
            )
        else:
            estimated = words / policy.words_per_second
            target_words = max(
                words + 1, math.ceil((slot - policy.target_gap_seconds) * policy.words_per_second)
            )
        gap = slot - estimated
        if gap <= policy.threshold_seconds:
            continue
        targets.append(
            ExpansionTarget(
                segment_id=segment.segment_id,
                slot_seconds=round(slot, 3),
                current_words=words,
                target_words=target_words,
                estimated_current_seconds=round(estimated, 3),
                estimated_gap_seconds=round(gap, 3),
            )
        )
    return targets


def load_expansion_proposals(path: Path) -> dict[str, str]:
    """Read an expansion proposal file as strict JSON."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "segments" in data:
        data = data["segments"]
    if not isinstance(data, dict) or not all(
        isinstance(key, str) and isinstance(value, str) for key, value in data.items()
    ):
        raise ValueError("proposals must be a JSON object of segment_id to English text")
    return data


def _numbers(text: str) -> set[str]:
    return set(_DIGITS.findall(text))


def validate_proposal(target: ExpansionTarget, original: str, proposed: str, policy) -> str:
    proposed = " ".join(proposed.split())
    if not proposed:
        raise ValueError(f"{target.segment_id}: proposed text is empty")
    if proposed == original:
        raise ValueError(f"{target.segment_id}: proposed text did not change")
    words = len(proposed.split())
    if words < target.current_words:
        raise ValueError(f"{target.segment_id}: proposal drops words")
    if words > math.ceil(target.target_words * (1 + policy.maximum_overshoot)):
        raise ValueError(
            f"{target.segment_id}: {words} words exceeds the "
            f"{target.target_words}-word target by more than {policy.maximum_overshoot:.0%}"
        )
    if _numbers(proposed) != _numbers(original):
        raise ValueError(f"{target.segment_id}: numbers changed or were invented")
    return proposed


def apply_expansion(
    job: Path,
    revision: Path,
    proposals: dict[str, str],
    *,
    policy: ExpansionPolicy | None = None,
    provider: str = "proposals file",
    report_path: Path | None = None,
) -> Path:
    """Create an unapproved revision with validated timing expansions."""
    policy = policy or ExpansionPolicy()
    snapshot = load_snapshot(job, revision)
    inputs = snapshot.inputs
    targets = plan_expansion(inputs, policy)
    if not targets:
        raise ValueError("no passage exceeds the underrun threshold")
    target_by_id = {target.segment_id: target for target in targets}
    unknown = set(proposals) - set(target_by_id)
    if unknown:
        raise ValueError(
            "proposals include passages that do not need expansion: " + ", ".join(sorted(unknown))
        )
    missing = set(target_by_id) - set(proposals)
    if missing:
        raise ValueError("proposals missing passages: " + ", ".join(sorted(missing)))
    texts = {row.segment_id: row.text for row in inputs.translation.translations}
    expanded = {
        segment_id: validate_proposal(target_by_id[segment_id], texts[segment_id], text, policy)
        for segment_id, text in proposals.items()
    }
    translation = TranslationRecord.model_validate(
        {
            **inputs.translation.model_dump(mode="json"),
            "method": f"timing expansion ({provider})",
            "translations": [
                TranslationItem(
                    segment_id=row.segment_id,
                    text=expanded.get(row.segment_id, row.text),
                ).model_dump(mode="json")
                for row in inputs.translation.translations
            ],
        }
    )
    updated = ReviewInputs.model_validate(
        {**inputs.model_dump(mode="json"), "translation": translation.model_dump(mode="json")}
    )
    issues = [
        f"{target.segment_id}: extended from {target.current_words} to "
        f"{len(expanded[target.segment_id].split())} words for a "
        f"{target.slot_seconds:.2f} s slot. Original: {texts[target.segment_id]}"
        for target in targets
    ]
    new_revision = prepare_review(
        job,
        updated,
        issues=["Timing expansion; meaning and numbers preserved."] + issues,
        notes=[
            f"Provider: {provider}",
            f"Duration model: {policy.duration_model}; not measured audio.",
            "This revision is unapproved and has not generated audio.",
            f"Base inputs digest: {snapshot.inputs_digest}",
        ],
    )
    report = TimingExpansionReport(
        schema_version="1.0",
        job_id=inputs.job_id,
        base_inputs_digest=snapshot.inputs_digest,
        policy=policy,
        targets=targets,
        applied=sorted(expanded),
        provider=provider,
        notes=[
            "Numbers must match the original exactly.",
            "Speech duration is still estimated; remeasure after synthesis.",
            "Review and approve the new revision before export.",
        ],
    )
    if report_path is not None:
        report_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return new_revision


class OpenAICompatibleProvider:
    """Call a local or explicitly authorized OpenAI-compatible chat endpoint."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        allow_external: bool = False,
        timeout: float = 120.0,
    ):
        parsed = urllib.parse.urlparse(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("LLM base URL must be an http(s) URL")
        local = parsed.hostname in {"127.0.0.1", "localhost", "::1"}
        if not local and not allow_external:
            raise ValueError(
                "refusing external LLM call without explicit authorization; "
                "pass allow_external after reviewing what text will be sent"
            )
        if not model.strip():
            raise ValueError("LLM model name is required")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def method(self) -> str:
        host = urllib.parse.urlparse(self.base_url).hostname
        return f"openai-compatible {self.model} at {host}"

    def propose(self, targets: list[ExpansionTarget], inputs: ReviewInputs) -> dict[str, str]:
        texts = {row.segment_id: row.text for row in inputs.translation.translations}
        payload = {
            "model": self.model,
            "temperature": 0.2,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You extend English dubbing lines to fit a time slot. Preserve meaning, "
                        "names, numbers and facts exactly. Add natural connective or descriptive "
                        "words only; never invent new facts and never shorten. Return JSON only: "
                        '{"segments": {"id": "expanded text"}} with every requested id.'
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "passages": [
                                {
                                    "id": target.segment_id,
                                    "current": texts[target.segment_id],
                                    "current_words": target.current_words,
                                    "target_words": target.target_words,
                                    "slot_seconds": target.slot_seconds,
                                }
                                for target in targets
                            ]
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
        }
        return self._complete(payload)

    def _complete(self, payload: dict) -> dict[str, str]:
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": "maya-dub/0.1"},
            method="POST",
        )
        if self.api_key:
            request.add_header("Authorization", f"Bearer {self.api_key}")
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    body = json.loads(response.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as error:
                if error.code != 429:
                    raise ValueError(f"LLM request failed: {error}") from error
                if attempt == 2:
                    raise LLMRateLimitError("LLM rate limit persisted after retries") from None
                retry_after = error.headers.get("Retry-After", "") if error.headers else ""
                try:
                    delay = float(retry_after)
                except ValueError:
                    delay = 5.0 * (attempt + 1)
                if not math.isfinite(delay) or delay < 0 or delay > 30:
                    raise LLMRateLimitError("LLM rate-limit retry exceeds 30 seconds") from None
                time.sleep(delay)
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
                raise ValueError(f"LLM request failed: {error}") from error
        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise ValueError("LLM response did not contain a chat completion") from error
        return load_proposals_text(content)


def load_proposals_text(text: str) -> dict[str, str]:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    if not text.startswith("{"):
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    try:
        data, _ = json.JSONDecoder().raw_decode(text)
    except json.JSONDecodeError as error:
        raise ValueError("LLM did not return JSON proposals") from error
    if isinstance(data, dict) and "segments" in data:
        data = data["segments"]
    if not isinstance(data, dict) or not all(
        isinstance(key, str) and isinstance(value, str) for key, value in data.items()
    ):
        raise ValueError("LLM proposals must map segment IDs to text")
    return data


def read_expansion_report(path: Path) -> TimingExpansionReport:
    return read_record(path, TimingExpansionReport)


# Shortening follows the same review workflow as expansion.
NEGATION = {
    "en": ("not", "no", "never", "none", "neither", "nor", "n't", "cannot"),
    "hi": ("नहीं", "बिल्कुल नहीं", "कभी नहीं"),
    "bn": ("না", "নয়", "নেই", "কখনো না"),
    "ta": ("இல்லை", "வேண்டாம்", "இல்ல"),
    "te": ("లేదు", "వద్దు", "కాదు"),
    "ml": ("ഇല്ല", "വേണ്ട", "അല്ല"),
    "kn": ("ಇಲ್ಲ", "ಬೇಡ", "ಅಲ್ಲ"),
    "gu": ("નથી", "ના", "કદી નહીં"),
    "mr": ("नाही", "नको", "कधीही नाही"),
    "pa": ("ਨਹੀਂ", "ਨਾ", "ਕਦੇ ਨਹੀਂ"),
    "or": ("ନାହିଁ", "ନା", "କେବେ ନାହିଁ"),
    "as": ("নাই", "না", "কেতিয়াও নহয়"),
}


class CondensePolicy(Contract):
    """Timing and edit limits for shortening predicted overflow."""

    max_speed: Annotated[float, Field(ge=1.0, le=1.5)] = 1.5
    max_gap_seconds: Annotated[float, Field(ge=0.0, le=2.0)] = 1.0
    target_gap_seconds: Annotated[float, Field(ge=0.0, le=2.0)] = 0.5
    maximum_extra_fraction: Annotated[float, Field(ge=0.0, le=0.5)] = 0.1
    minimum_fraction: Annotated[float, Field(ge=0.3, le=1.0)] = 0.7


class CondenseTarget(Contract):
    """Overlong passage with its slot and proposed word budget."""

    segment_id: str
    slot_seconds: float
    current_words: int
    target_words: int
    predicted_seconds: float
    required_speed: float


class CondensationReport(Versioned):
    """Review evidence for a shortening revision and its proposed edits."""

    record_type: Literal["maya_duration_condensation"] = "maya_duration_condensation"
    job_id: str
    base_inputs_digest: str
    language: str
    policy: CondensePolicy
    targets: list[CondenseTarget]
    applied: list[str]
    provider: str
    notes: list[str]


class CondenseProvider(Protocol):
    def method(self) -> str: ...

    def propose(self, targets: list[CondenseTarget], inputs: ReviewInputs) -> dict[str, str]: ...


def plan_condensation(inputs: ReviewInputs, policy: CondensePolicy | None = None):
    """Name passages predicted too long at the maximum speed and their word budget."""
    policy = policy or CondensePolicy()
    durations = plan_durations(
        inputs,
        DurationPolicy(
            max_speed=policy.max_speed,
            max_gap_seconds=policy.max_gap_seconds,
            target_gap_seconds=policy.target_gap_seconds,
        ),
    )
    by_id = {passage.segment_id: passage for passage in durations.passages}
    targets = []
    for segment in inputs.segments.segments:
        passage = by_id[segment.segment_id]
        if passage.verdict != "too_long":
            continue
        slot = segment.slot_end_seconds - segment.start_seconds
        # The model's own target; if it does not actually shorten the text, fall
        # back to the word count that just fits at the speed ceiling.
        by_speed = math.floor(
            passage.current_words * policy.max_speed * slot / passage.predicted_seconds
        )
        target_words = min(passage.target_words, by_speed)
        if target_words >= passage.current_words:
            target_words = max(1, passage.current_words - 1)
        targets.append(
            CondenseTarget(
                segment_id=passage.segment_id,
                slot_seconds=round(slot, 3),
                current_words=passage.current_words,
                target_words=target_words,
                predicted_seconds=passage.predicted_seconds,
                required_speed=round(passage.predicted_seconds / slot, 3),
            )
        )
    return targets


def _negated(text: str, language: str) -> bool:
    lowered = text.lower()
    markers = NEGATION.get(language, ())
    if language == "en":
        return any(re.search(rf"\b{re.escape(marker)}\b", lowered) for marker in markers)
    return any(marker in lowered for marker in markers)


def validate_condensation(
    target: CondenseTarget,
    original: str,
    proposed: str,
    language: str,
    policy: CondensePolicy,
) -> str:
    proposed = " ".join(proposed.split())
    if not proposed:
        raise ValueError(f"{target.segment_id}: proposed text is empty")
    if proposed == original:
        raise ValueError(f"{target.segment_id}: proposed text did not change")
    words = len(proposed.split())
    if words >= target.current_words:
        raise ValueError(
            f"{target.segment_id}: proposal must be shorter than {target.current_words} words"
        )
    if words > math.ceil(target.target_words * (1 + policy.maximum_extra_fraction)):
        raise ValueError(
            f"{target.segment_id}: {words} words still exceeds the "
            f"{target.target_words}-word budget"
        )
    if words < math.ceil(target.target_words * policy.minimum_fraction):
        raise ValueError(
            f"{target.segment_id}: {words} words is below {policy.minimum_fraction:.0%} "
            "of the budget and probably dropped meaning"
        )
    if _numbers(proposed) != _numbers(original):
        raise ValueError(f"{target.segment_id}: numbers changed or were invented")
    if _negated(original, language) and not _negated(proposed, language):
        raise ValueError(f"{target.segment_id}: proposal dropped the original negation")
    predicted = estimate_seconds(proposed, language)
    if predicted > policy.max_speed * target.slot_seconds:
        raise ValueError(
            f"{target.segment_id}: shortened text is still predicted at "
            f"{predicted:.2f} s for a {target.slot_seconds:.2f} s slot"
        )
    if target.slot_seconds - predicted > policy.max_gap_seconds:
        raise ValueError(
            f"{target.segment_id}: shortened text is predicted "
            f"{target.slot_seconds - predicted:.2f} s short"
        )
    return proposed


class CondenseProviderAdapter:
    """Use the existing authorized chat client for a shortening prompt."""

    def __init__(self, client: OpenAICompatibleProvider):
        self.client = client

    def method(self) -> str:
        return self.client.method()

    def propose(self, targets: list[CondenseTarget], inputs: ReviewInputs) -> dict[str, str]:
        texts = {row.segment_id: row.text for row in inputs.translation.translations}
        payload = {
            "model": self.client.model,
            "temperature": 0.1,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You shorten dubbing lines so they fit a time slot. Preserve meaning, "
                        "names, numbers, negation and facts exactly. Remove redundancy and "
                        "compress phrasing; never invent facts and never make the line longer. "
                        "Return JSON only: "
                        '{"segments": {"id": "shortened text"}} with every requested id.'
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "passages": [
                                {
                                    "id": target.segment_id,
                                    "current": texts[target.segment_id],
                                    "current_words": target.current_words,
                                    "target_words": target.target_words,
                                    "slot_seconds": target.slot_seconds,
                                }
                                for target in targets
                            ]
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
        }
        return self.client._complete(payload)


def apply_condensation(
    job: Path,
    revision: Path,
    proposals: dict[str, str],
    *,
    policy: CondensePolicy | None = None,
    provider: str = "proposals file",
    report_path: Path | None = None,
) -> Path:
    """Create an unapproved revision with validated shorter wording."""
    policy = policy or CondensePolicy()
    snapshot = load_snapshot(job, revision)
    inputs = snapshot.inputs
    targets = plan_condensation(inputs, policy)
    if not targets:
        raise ValueError("no passage is predicted too long for its slot")
    target_by_id = {target.segment_id: target for target in targets}
    unknown = set(proposals) - set(target_by_id)
    if unknown:
        raise ValueError(
            "proposals include passages that are not too long: " + ", ".join(sorted(unknown))
        )
    missing = set(target_by_id) - set(proposals)
    if missing:
        raise ValueError("proposals missing passages: " + ", ".join(sorted(missing)))
    texts = {row.segment_id: row.text for row in inputs.translation.translations}
    language = inputs.translation.target_language
    shortened = {
        segment_id: validate_condensation(
            target_by_id[segment_id],
            texts[segment_id],
            text,
            language,
            policy,
        )
        for segment_id, text in proposals.items()
    }
    translation = TranslationRecord.model_validate(
        {
            **inputs.translation.model_dump(mode="json"),
            "method": f"duration condensation ({provider})",
            "translations": [
                TranslationItem(
                    segment_id=row.segment_id,
                    text=shortened.get(row.segment_id, row.text),
                ).model_dump(mode="json")
                for row in inputs.translation.translations
            ],
        }
    )
    updated = ReviewInputs.model_validate(
        {**inputs.model_dump(mode="json"), "translation": translation.model_dump(mode="json")}
    )
    issues = [
        f"{target.segment_id}: shortened from {target.current_words} to "
        f"{len(shortened[target.segment_id].split())} words for a "
        f"{target.slot_seconds:.2f} s slot. Original: {texts[target.segment_id]}"
        for target in targets
    ]
    new_revision = prepare_review(
        job,
        updated,
        issues=["Duration condensation; meaning, names, numbers and negation need review."]
        + issues,
        notes=[
            f"Provider: {provider}",
            "Text was shortened because the pre-synthesis plan predicted no fit.",
            "This revision is unapproved and has not generated audio.",
            f"Base inputs digest: {snapshot.inputs_digest}",
        ],
    )
    report = CondensationReport(
        schema_version="1.0",
        job_id=inputs.job_id,
        base_inputs_digest=snapshot.inputs_digest,
        language=language,
        policy=policy,
        targets=targets,
        applied=sorted(shortened),
        provider=provider,
        notes=[
            "Numbers must match the original exactly.",
            "Obvious negation markers must survive.",
            "The duration is still an estimate; remeasure after synthesis.",
            "Review and approve the new revision before export.",
        ],
    )
    if report_path is not None:
        report_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return new_revision


def load_condense_proposals(path: Path) -> dict[str, str]:
    """Read shortening proposals, including fenced provider JSON."""
    return load_proposals_text(path.read_text(encoding="utf-8"))


def read_condensation_report(path: Path) -> CondensationReport:
    return read_record(path, CondensationReport)
