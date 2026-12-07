"""Explicit opt-in Groq transport for review-required rewrite proposals.

This adapter sends supplied prompts to Groq; it does not verify translation
fidelity, timing, provider limits, or approve a proposal. No request is sent
until ``complete_rewrite`` is called."""

from __future__ import annotations

import json
import math
import re
import time
import urllib.error
import urllib.request
from typing import Annotated, Any, Protocol

from pydantic import Field

from maya_dub.contracts import Contract, Text
from maya_dub.rewrite_batch import RewriteClient
from maya_dub.timing_rewrite import LLMRateLimitError, OpenAICompatibleProvider, _negated
from maya_dub.translation_draft import normalize_english_numbers

_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
_MAX_RESPONSE_BYTES = 1024 * 1024


class GroqRewriteError(RuntimeError):
    """A sanitized transport or response failure, without remote content."""


class GroqRateLimitError(GroqRewriteError):
    """Groq's rate limit prevented the requested rewrite."""

    def __init__(self, message: str, retry_after_seconds: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str):
        return None


class GroqRewriteClient:
    """RewriteClient-compatible JSON transport with explicit external-call consent."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        allow_external: bool = False,
        timeout_seconds: float = 60.0,
        retry_rate_limits: bool = True,
    ) -> None:
        if allow_external is not True:
            raise ValueError("Groq calls require explicit allow_external=True")
        if (
            not isinstance(api_key, str)
            or not api_key.strip()
            or any(ord(char) < 33 or ord(char) == 127 for char in api_key)
        ):
            raise ValueError("a nonempty Groq API key without whitespace is required")
        if not isinstance(model, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9._/-]{0,127}", model
        ):
            raise ValueError("invalid Groq model identifier")
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be finite and positive")
        self._api_key = api_key
        self.model = model
        self.timeout_seconds = float(timeout_seconds)
        self.retry_rate_limits = retry_rate_limits

    def __repr__(self) -> str:
        return f"GroqRewriteClient(model={self.model!r}, api_key=<redacted>)"

    def complete_rewrite(self, system_prompt: str, user_payload: str) -> str:
        prompts = (system_prompt, user_payload)
        if not all(isinstance(value, str) and value.strip() for value in prompts):
            raise ValueError("rewrite prompts must be nonempty strings")
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_payload},
            ],
            "response_format": {"type": "json_object"},
        }
        request = urllib.request.Request(
            _ENDPOINT,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "User-Agent": "maya-dub/0.1",
            },
            method="POST",
        )
        try:
            opener = urllib.request.build_opener(_NoRedirect())
            attempts = 3 if self.retry_rate_limits else 1
            for attempt in range(attempts):
                try:
                    with opener.open(request, timeout=self.timeout_seconds) as response:
                        raw = response.read(_MAX_RESPONSE_BYTES + 1)
                    break
                except urllib.error.HTTPError as error:
                    if error.code != 429:
                        raise
                    try:
                        default_wait = "5" if self.retry_rate_limits else "nan"
                        wait = float(error.headers.get("retry-after", default_wait))
                    except (TypeError, ValueError):
                        wait = 5.0 if self.retry_rate_limits else math.nan
                    retry_after = wait if math.isfinite(wait) and wait >= 0 else None
                    if attempt + 1 == attempts:
                        message = (
                            "Groq rate limit persisted after retries"
                            if self.retry_rate_limits
                            else "Groq rate limited the suggestion"
                        )
                        raise GroqRateLimitError(message, retry_after) from None
                    if not math.isfinite(wait) or wait < 0 or wait > 60:
                        raise GroqRateLimitError(
                            "Groq rate-limit retry exceeds 60 seconds", retry_after
                        ) from None
                    time.sleep(max(1.0, wait))
            if len(raw) > _MAX_RESPONSE_BYTES:
                raise GroqRewriteError("Groq response exceeded the size limit")
            data = json.loads(raw)
            choices = data["choices"]
            if not isinstance(choices, list) or len(choices) != 1:
                raise ValueError("invalid choices")
            choice = choices[0]
            if choice.get("finish_reason") != "stop":
                raise GroqRewriteError("Groq response did not finish normally")
            content = choice["message"]["content"]
            if not isinstance(content, str) or not isinstance(json.loads(content), dict):
                raise ValueError("invalid JSON object")
            return content
        except GroqRewriteError:
            raise
        except (urllib.error.HTTPError, urllib.error.URLError, OSError, TimeoutError):
            raise GroqRewriteError(
                "Groq request failed; check access and network configuration"
            ) from None
        except (ValueError, TypeError, KeyError, IndexError, AttributeError, UnicodeError):
            raise GroqRewriteError("Groq returned an invalid JSON response") from None
        except Exception:
            raise GroqRewriteError("Groq request failed unexpectedly") from None


# Feedback rewrites use the measured WAV duration.
_NAME = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b")
_SENTENCE_START = re.compile(r"(?:^|[.!?]\s+)([A-Z][a-z]+)")


class RejectedRewrite(ValueError):
    """A measured-duration rewrite that failed deterministic text checks."""

    def __init__(self, reason: str, response: dict[str, Any]) -> None:
        super().__init__(reason)
        self.response = response


def _english_names(text: str) -> set[str]:
    """Conservative Latin-script anchors; not a multilingual named-entity detector."""
    sentence_starts = {match.start(1) for match in _SENTENCE_START.finditer(text)}
    return {
        match.group()
        for match in _NAME.finditer(text)
        if match.start() not in sentence_starts or " " in match.group()
    }


def request_measured_rewrite(
    client: RewriteClient,
    *,
    segment_id: str,
    source: str,
    draft: str,
    target_language: str,
    source_language: str,
    slot_seconds: float,
    previous_text: str,
    measured_seconds: float | None,
    context_before: dict[str, str] | None,
    context_after: dict[str, str] | None,
    retry_feedback: str = "",
    needs_shortening: bool = True,
    repair_from_source: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Ask for one proposal and screen obvious regressions, not semantic fidelity."""
    instruction = (
        "Translate this passage from the source and aim for the available time. "
        if repair_from_source
        else "Shorten this dubbing passage in the target language to fit the available time. "
        if needs_shortening
        else "Improve this dubbing passage in the target language without changing its meaning. "
    )
    system = instruction + (
        "Preserve names, numbers, negation, relationships and the main meaning. Use adjacent "
        "passages only as context; do not add details or guess ambiguous source words. "
        "A previous measured duration is supplied when a target-language take exists. "
        "It does not predict the duration of new wording. If faithful "
        "compression is impossible say so. Return JSON with candidate, uncertainty and "
        "preservation_notes; do not include commentary in candidate."
    )
    payload = {
        "segment_id": segment_id,
        "source_language": source_language,
        "target_language": target_language,
        "source": source,
        "translation": draft,
        "context_before": context_before,
        "context_after": context_after,
        "available_seconds": slot_seconds,
        "previous_text": previous_text,
        "previous_measured_seconds": measured_seconds,
        "retry_feedback": retry_feedback,
    }
    response = json.loads(client.complete_rewrite(system, json.dumps(payload, ensure_ascii=False)))
    if not isinstance(response, dict) or not isinstance(response.get("candidate"), str):
        raise ValueError("rewrite response has no candidate text")
    try:
        wording = response["candidate"]
        candidate = validate_polish(
            PolishTarget(
                segment_id=segment_id,
                source=source,
                draft=wording.strip() if repair_from_source else draft,
                target_language=target_language,
            ),
            wording,
        )
    except ValueError as error:
        raise RejectedRewrite(str(error), response) from error
    if target_language == "en" and not repair_from_source:
        missing = [name for name in _english_names(draft) if name not in candidate]
        if missing:
            raise RejectedRewrite("rewrite dropped a capitalized name or phrase", response)
    return candidate, response


# Optional LLM editor for HF translations and fit-aware wording

_DIGITS = re.compile(r"\d+")
_EDITOR_COMMENTARY = re.compile(
    r"(?:^|[.!?\n]\s*)(?:note|explanation|correction|translator(?:'s)? note)\s*:",
    re.IGNORECASE,
)


class PolishTarget(Contract):
    segment_id: str
    source: Text
    draft: Text
    target_language: str
    glossary: dict[str, str] = {}
    target_words: Annotated[int, Field(ge=0)] = 0
    source_anchors: dict[str, str] = {}
    retry_feedback: str = ""
    previous_source: str = ""
    next_source: str = ""


class PolishPolicy(Contract):
    minimum_fraction: Annotated[float, Field(ge=0.3, le=1.0)] = 0.7
    maximum_fraction: Annotated[float, Field(ge=1.0, le=2.0)] = 1.3


class PolishProvider(Protocol):
    def method(self) -> str: ...

    def polish(self, targets: list[PolishTarget]) -> dict[str, str]: ...

    def shorten(self, target: PolishTarget) -> str: ...

    def lengthen(self, target: PolishTarget) -> str: ...


class CallLimitedEditor:
    """Stop editor calls after a fixed count so a worker cannot overspend a budget.

    A translation worker runs in its own process and cannot share the parent's
    live counter. The parent therefore hands it a fixed allowance; once the
    allowance is spent, further requests raise ``LLMRateLimitError`` so the
    existing fallback path keeps the raw MT draft and marks the passage.
    """

    def __init__(self, editor: PolishProvider, limit: int) -> None:
        if isinstance(limit, bool) or limit <= 0:
            raise ValueError("editor call limit must be a positive integer")
        self._editor = editor
        self.limit = int(limit)
        self.calls = 0

    def method(self) -> str:
        return self._editor.method()

    def _check(self) -> None:
        if self.calls >= self.limit:
            raise LLMRateLimitError("editor call limit for this run is spent")

    def polish(self, targets: list[PolishTarget]) -> dict[str, str]:
        self._check()
        proposals = self._editor.polish(targets)
        self.calls += 1
        return proposals

    def shorten(self, target: PolishTarget) -> str:
        self._check()
        text = self._editor.shorten(target)
        self.calls += 1
        return text

    def lengthen(self, target: PolishTarget) -> str:
        self._check()
        text = self._editor.lengthen(target)
        self.calls += 1
        return text


class OpenAITranslationPolisher:
    """Use an OpenAI-compatible chat endpoint as a constrained translation editor."""

    def __init__(self, client: OpenAICompatibleProvider):
        self.client = client

    def method(self) -> str:
        return f"translation-polish {self.client.method()}"

    def polish(self, targets: list[PolishTarget]) -> dict[str, str]:
        results: dict[str, str] = {}
        for target in targets:
            payload = {
                "model": self.client.model,
                "temperature": 0.1,
                "max_tokens": 2048,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are an expert editor for dubbing translations. The supplied "
                            "draft is the source of truth. Fix only names, numbers, grammar and "
                            "natural spoken phrasing. Use supplied source ordinals in their "
                            "original context. Preserve negation and every fact; "
                            "never invent names, numbers or claims. If a glossary entry applies, "
                            "use its target spelling exactly. Do not add examples, locations "
                            "or names from other passages, and do not change who did what. "
                            "If target_words is greater than "
                            "zero, adjust length toward that budget using only faithful "
                            "connective or descriptive wording. Return JSON only: "
                            '{"segments": {"id": "edited text"}} for the one supplied id.'
                        ),
                    },
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "passages": [
                                    {
                                        "id": target.segment_id,
                                        "source": target.source,
                                        "draft": target.draft,
                                        "target_language": target.target_language,
                                        "glossary": target.glossary,
                                        "source_anchors": target.source_anchors,
                                        "retry_feedback": target.retry_feedback,
                                        "target_words": target.target_words,
                                    }
                                ]
                            },
                            ensure_ascii=False,
                        ),
                    },
                ],
            }
            proposals = self.client._complete(payload)
            if set(proposals) != {target.segment_id}:
                if len(targets) == 1 and len(proposals) == 1:
                    proposals = {target.segment_id: next(iter(proposals.values()))}
                else:
                    raise ValueError(f"{target.segment_id}: editor returned unexpected segment ids")
            results.update(proposals)
        return results

    def shorten(self, target: PolishTarget) -> str:
        """Compress one passage toward its word budget without changing facts."""
        if target.target_words <= 0:
            raise ValueError("shortening needs a positive word budget")
        payload = {
            "model": self.client.model,
            "temperature": 0.0,
            "max_tokens": 1024,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You shorten an English dubbing line so it fits a short time slot. "
                        "Preserve meaning, names, numbers, negation and facts exactly. Remove "
                        "redundancy and compress phrasing; never invent facts or names. The "
                        f"result must use at most {target.target_words} words and must be "
                        "shorter than the draft. Return JSON only: "
                        '{"segments": {"id": "shortened text"}} for the one supplied id.'
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "passages": [
                                {
                                    "id": target.segment_id,
                                    "source": target.source,
                                    "draft": target.draft,
                                    "target_words": target.target_words,
                                    "glossary": target.glossary,
                                    "source_anchors": target.source_anchors,
                                    "retry_feedback": target.retry_feedback,
                                }
                            ]
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
        }
        proposals = self.client._complete(payload)
        if set(proposals) != {target.segment_id}:
            if len(proposals) == 1:
                return next(iter(proposals.values()))
            raise ValueError(f"{target.segment_id}: shortener returned unexpected segment ids")
        return proposals[target.segment_id]

    def lengthen(self, target: PolishTarget) -> str:
        """Expand one passage toward a larger word budget without inventing facts."""
        if target.target_words <= 0:
            raise ValueError("expansion needs a positive word budget")
        payload = {
            "model": self.client.model,
            "temperature": 0.0,
            "max_tokens": 1024,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You expand an English dubbing line so it fills a longer time slot. "
                        "Restore explicit details from this passage's source. Neighboring "
                        "source passages are context only: do not move their content here. "
                        "Preserve meaning, "
                        "names, numbers and negation. Add only "
                        "faithful connective or descriptive wording; never invent facts or "
                        "names. Do not repeat or pad to fill time; leave the draft unchanged "
                        "when no faithful expansion exists. The approximate word budget is "
                        f"{target.target_words}. "
                        "Return JSON only: "
                        '{"segments": {"id": "expanded text"}} for the one supplied id.'
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "passages": [
                                {
                                    "id": target.segment_id,
                                    "source": target.source,
                                    "previous_source": target.previous_source,
                                    "next_source": target.next_source,
                                    "draft": target.draft,
                                    "target_words": target.target_words,
                                    "glossary": target.glossary,
                                    "source_anchors": target.source_anchors,
                                    "retry_feedback": target.retry_feedback,
                                }
                            ]
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
        }
        proposals = self.client._complete(payload)
        if set(proposals) != {target.segment_id}:
            if len(proposals) == 1:
                return next(iter(proposals.values()))
            raise ValueError(f"{target.segment_id}: expander returned unexpected segment ids")
        return proposals[target.segment_id]


def _digits(text: str) -> set[str]:
    return set(_DIGITS.findall(text))


def validate_polish(
    target: PolishTarget,
    polished: str,
    policy: PolishPolicy | None = None,
) -> str:
    policy = policy or PolishPolicy()
    polished = " ".join(polished.split())
    if not polished:
        raise ValueError(f"{target.segment_id}: polished text is empty")
    if _EDITOR_COMMENTARY.search(polished):
        raise ValueError(f"{target.segment_id}: editor commentary in polished text")
    draft_numbers = (
        normalize_english_numbers(target.draft) if target.target_language == "en" else target.draft
    )
    polished_numbers = (
        normalize_english_numbers(polished) if target.target_language == "en" else polished
    )
    if _digits(polished_numbers) != _digits(draft_numbers):
        raise ValueError(f"{target.segment_id}: polished text changed the numbers")
    for source_term, target_term in target.glossary.items():
        if source_term in target.source and target_term not in polished:
            raise ValueError(
                f"{target.segment_id}: polished text lost glossary term {target_term!r}"
            )
    if _negated(target.draft, target.target_language) and not _negated(
        polished, target.target_language
    ):
        raise ValueError(f"{target.segment_id}: polished text dropped the negation")
    if not _negated(target.draft, target.target_language) and _negated(
        polished, target.target_language
    ):
        raise ValueError(f"{target.segment_id}: polished text introduced negation")
    if target.target_words:
        words = len(polished.split())
        lower = math.floor(target.target_words * policy.minimum_fraction)
        upper = math.ceil(target.target_words * policy.maximum_fraction)
        if not lower <= words <= upper:
            raise ValueError(
                f"{target.segment_id}: {words} words is outside the "
                f"{lower}-{upper} word editor budget"
            )
    return polished


def apply_polish(
    targets: list[PolishTarget],
    proposals: dict[str, str],
    policy: PolishPolicy | None = None,
) -> dict[str, str]:
    policy = policy or PolishPolicy()
    expected = {target.segment_id for target in targets}
    if set(proposals) != expected:
        raise ValueError("polish proposals must cover every requested segment exactly")
    by_id = {target.segment_id: target for target in targets}
    return {
        segment_id: validate_polish(by_id[segment_id], proposals[segment_id], policy)
        for segment_id in sorted(proposals)
    }
