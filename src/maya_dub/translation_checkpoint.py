"""Editable translation checkpoints before synthesis.

A checkpoint is a small JSON table (segment, source, target, flags) derived from
an unreviewed translation draft. Applying it replaces target text without
re-running ASR or MT, and records that the text was edited by a human.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import TypeAdapter

from maya_dub.auto_translate import AutoTranslationReport, TranslationCandidate
from maya_dub.bundles.io import write_record_new
from maya_dub.contracts import (
    Contract,
    Identifier,
    Language,
    Sha256,
    Text,
    TranslationItem,
    Versioned,
    digest,
)
from maya_dub.duration_model import MeasuredDurationReport, estimate_seconds
from maya_dub.translation_draft import TranslationDraft
from maya_dub.vad_rewrite import FidelityVadDraft


class CheckpointSegment(Contract):
    segment_id: Identifier
    source: Text
    target: Text
    compact_target: Text | None = None
    flagged: bool = False
    notes: list[Text] = []
    predicted_seconds: float | None = None
    measured_seconds: float | None = None
    duration_error_seconds: float | None = None
    candidates: list[TranslationCandidate] = []
    editor_status: str | None = None

    @property
    def error_seconds(self) -> float | None:
        return self.duration_error_seconds


class TranslationCheckpoint(Versioned):
    record_type: Literal["maya_translation_checkpoint"] = "maya_translation_checkpoint"
    draft_digest: Sha256
    target_language: Language
    segments: list[CheckpointSegment]
    proposal_digest: Sha256 | None = None
    proposal_editor: Text | None = None


def build_translation_checkpoint(
    draft: TranslationDraft,
    flagged: dict[str, list[str]] | None = None,
    *,
    durations: MeasuredDurationReport | None = None,
    report: AutoTranslationReport | None = None,
) -> TranslationCheckpoint:
    flagged = flagged or {}
    source_texts = draft.source_texts
    proposals = {}
    if report is not None:
        report = AutoTranslationReport.model_validate_json(report.model_dump_json())
        proposals = {item.segment_id: item for item in report.passages}
        if (
            report.target_language != draft.translation.target_language
            or len(proposals) != len(report.passages)
            or set(proposals) != {item.segment_id for item in draft.translation.translations}
        ):
            raise ValueError("translation report does not match draft")
        if any(
            proposals[item.segment_id].target_text != item.text
            or proposals[item.segment_id].source_text != draft.source_texts[item.segment_id]
            for item in draft.translation.translations
        ):
            raise ValueError("translation report text differs from draft")
    timing = {}
    if durations is not None:
        durations = MeasuredDurationReport.model_validate_json(durations.model_dump_json())
        if (
            durations.source_digest,
            durations.transcript_digest,
            durations.segments_digest,
            durations.target_language,
        ) != (
            draft.source_digest,
            draft.transcript_digest,
            draft.segments_digest,
            draft.translation.target_language,
        ):
            raise ValueError("duration report does not belong to this draft")
        timing = {item.segment_id: item for item in durations.passages}
        if len(timing) != len(durations.passages) or set(timing) != {
            item.segment_id for item in draft.translation.translations
        }:
            raise ValueError("duration report must cover every draft segment exactly")
        if any(
            timing[item.segment_id].text != item.text for item in draft.translation.translations
        ):
            raise ValueError("duration report text differs from draft")
    return TranslationCheckpoint(
        schema_version="1.0",
        draft_digest=digest(draft),
        target_language=draft.translation.target_language,
        segments=[
            CheckpointSegment(
                segment_id=item.segment_id,
                source=source_texts[item.segment_id],
                target=item.text,
                compact_target=item.compact_text,
                flagged=bool(flagged.get(item.segment_id)),
                notes=list(flagged.get(item.segment_id, [])),
                predicted_seconds=(
                    timing[item.segment_id].predicted_seconds
                    if timing
                    else proposals[item.segment_id].predicted_seconds
                    if proposals
                    else None
                ),
                measured_seconds=timing[item.segment_id].measured_seconds if timing else None,
                duration_error_seconds=(
                    timing[item.segment_id].duration_error_seconds if timing else None
                ),
                candidates=(proposals[item.segment_id].candidates if proposals else []),
                editor_status=(proposals[item.segment_id].editor_status if proposals else None),
            )
            for item in draft.translation.translations
        ],
    )


def apply_translation_checkpoint(
    draft: TranslationDraft,
    checkpoint: TranslationCheckpoint,
    destination: Path,
) -> TranslationDraft:
    """Return a new draft with edited target text; no models are loaded."""
    if checkpoint.draft_digest != digest(draft):
        raise ValueError("checkpoint was built from a different translation draft")
    if checkpoint.target_language != draft.translation.target_language:
        raise ValueError("checkpoint target language differs from the draft")
    expected = [item.segment_id for item in draft.translation.translations]
    received = [item.segment_id for item in checkpoint.segments]
    if received != expected:
        raise ValueError("checkpoint must cover every draft segment in the same order")
    if len(set(received)) != len(received):
        raise ValueError("checkpoint contains duplicate segment IDs")

    edited = []
    changed = 0
    for item, row in zip(draft.translation.translations, checkpoint.segments, strict=True):
        target = row.target.strip()
        if not target:
            raise ValueError(f"checkpoint target is empty for {row.segment_id}")
        compact = row.compact_target.strip() if row.compact_target else None
        if compact == "":
            raise ValueError(f"checkpoint compact target is empty for {row.segment_id}")
        if target != item.text or compact != item.compact_text:
            changed += 1
        edited.append(
            TranslationItem(segment_id=item.segment_id, text=target, compact_text=compact)
        )

    method = draft.translation.method
    method += f"; checkpoint edits: {changed} segment(s); checkpoint-sha256={digest(checkpoint)}"
    if checkpoint.proposal_digest:
        method += f"; rewrite-proposal-sha256={checkpoint.proposal_digest}"
    translation = draft.translation.model_copy(update={"translations": edited, "method": method})
    result = draft.model_copy(update={"translation": translation})
    write_record_new(Path(destination), result)
    return result


def checkpoint_from_fidelity_report(
    draft: TranslationDraft, payload: dict
) -> TranslationCheckpoint:
    """Expose two source-bound proposals as editable, unapproved alternatives."""
    report = TypeAdapter(FidelityVadDraft).validate_python(payload)
    if report.preparation.translation_digest != digest(draft):
        raise ValueError("rewrite report belongs to a different translation draft")
    expected = draft.translation.translations
    if len(report.results) != len(expected) or len(report.preparation.segments) != len(expected):
        raise ValueError("rewrite report must cover every draft segment")
    checkpoint = build_translation_checkpoint(draft)
    rows = []
    for item, input_row, result, row in zip(
        expected, report.preparation.segments, report.results, checkpoint.segments, strict=True
    ):
        if (
            input_row.segment_id != item.segment_id
            or result.segment_id != item.segment_id
            or input_row.draft != item.text
            or input_row.source != draft.source_texts[item.segment_id]
            or input_row.target_language != draft.translation.target_language
        ):
            raise ValueError("rewrite report inputs differ from the draft")
        candidates = [
            TranslationCandidate(
                operation=operation,
                target_text=screen.text,
                duration=screen.duration_prior,
                reasons=[*screen.issues, f"{label}: review required; {screen.status}"],
            )
            for label, operation, screen in (
                ("primary", "edit", result.primary),
                ("compact", "shorten", result.compact),
            )
        ]
        rows.append(
            row.model_copy(
                update={
                    "candidates": candidates,
                    "predicted_seconds": round(
                        estimate_seconds(item.text, draft.translation.target_language), 3
                    ),
                    "notes": [
                        *row.notes,
                        "Primary and compact suggestions are unapproved; "
                        "review meaning and timing.",
                    ],
                }
            )
        )
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")
    return checkpoint.model_copy(
        update={
            "segments": rows,
            "proposal_digest": hashlib.sha256(encoded).hexdigest(),
            "proposal_editor": report.editor_identity,
        }
    )
