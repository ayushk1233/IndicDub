"""Unified Stage A automatic CPU pipeline orchestrators (prepare and finalize)."""

from __future__ import annotations

import hashlib
import json
import math
import wave
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from maya_dub.asymmetric_fit import (
    AsymmetricResultPlan,
    MeasuredAsymmetricFit,
    SlackAsymmetricResultPlan,
    measure_asymmetric_fit,
    measure_planned_asymmetric_segment,
    plan_asymmetric_result,
    plan_asymmetric_result_with_slack,
    verify_asymmetric_receipts,
)
from maya_dub.bundles.io import (
    contained_file,
    describe_audio,
    read_record,
    validate_request_bundle,
    validate_result_bundle,
    write_record_new,
)
from maya_dub.composite_reference import (
    ReferenceWindowCandidate,
    select_composite_reference,
)
from maya_dub.config import AppConfig
from maya_dub.contracts import (
    AudioAsset,
    Contract,
    Identifier,
    Interval,
    Language,
    ReferenceRecord,
    SegmentsRecord,
    Sha256,
    SourceRecord,
    SynthesisRequest,
    SynthesisResult,
    TranscriptPassage,
    digest,
)
from maya_dub.draft_workflow import SpeechInterval, propose_breath_groups
from maya_dub.media import IngestRecord
from maya_dub.mixer import master_dub_mix
from maya_dub.pitch_candidate import assemble_pitch_timeline, create_pitch_candidate
from maya_dub.qc_metrics import SpeakerFloorStatus
from maya_dub.references import prepare_maya_reference
from maya_dub.rewrite_batch import (
    EmaRateTracker,
    RewriteClient,
    RewriteInput,
    run_rewrite_batches,
)
from maya_dub.rubberband import compute_pitch_correction_semitones, detect_rubberband_backend
from maya_dub.slack_assembly import assemble_bound_slack_track, assemble_source_slack_track
from maya_dub.slack_placement import (
    MeasuredSlackCandidate,
    observe_slack,
    propose_bound_slack_placements,
)
from maya_dub.source_slack_fit_plan import SourceSlackFitPlan, verify_source_slack_receipts
from maya_dub.speech_activity import SpeechActivityResult
from maya_dub.timeline import _zeros, assemble_asymmetric_track
from maya_dub.timing import _sample_offset as _sample
from maya_dub.tts_text_hygiene import sanitize_for_tts
from maya_dub.worker import SegmentReceipt, conditioning_identity

_SPEAKER_UNCALIBRATED_CODE = "qc_speaker_similarity_uncalibrated"
_SPEAKER_DIRECTION_UNKNOWN = "unknown direction"


class StageASegmentPlan(Contract):
    segment_id: Identifier
    start_seconds: Annotated[float, Field(ge=0.0)]
    end_seconds: Annotated[float, Field(gt=0.0)]
    slot_end_seconds: Annotated[float, Field(gt=0.0)]
    active_speech_s: Annotated[float, Field(ge=0.0)]
    next_gap_s: Annotated[float, Field(ge=0.0)]
    breath_group_status: str
    proposed_cuts_seconds: list[float] = Field(default_factory=list)


class StageARewriteItem(Contract):
    segment_id: Identifier
    primary: str
    compact: str
    primary_fallback: bool = False
    compact_fallback: bool = False
    requires_review: bool = False
    review_annotations: list[str] = Field(default_factory=list)
    expanded_parentheticals: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class StageAReferenceSummary(Contract):
    reference_record: ReferenceRecord | None = None
    ref_text: str | None = None
    ref_text_trusted: bool = False
    best_asr_agreement: float | None = None
    speaker_f0_median_hz: float | None = None
    speaker_rms_dbfs: float | None = None


class StageAPrepareReport(Contract):
    record_type: Literal["maya_stage_a_prepare_report"] = "maya_stage_a_prepare_report"
    schema_version: Literal["1.0"] = "1.0"
    job_id: Identifier
    source_sha256: Sha256
    excerpt: Interval
    target_language: Language
    vad_coverage_complete: bool
    coverage_start_seconds: float | None = None
    coverage_end_seconds: float | None = None
    segments: list[StageASegmentPlan]
    reference: StageAReferenceSummary
    rewrites: list[StageARewriteItem]
    compact_texts_path: str
    review_required: bool
    review_reasons: list[str] = Field(default_factory=list)


class StageAFinalizeReport(Contract):
    record_type: Literal["maya_stage_a_finalize_report"] = "maya_stage_a_finalize_report"
    schema_version: Literal["1.0"] = "1.0"
    request_digest: Sha256
    result_digest: Sha256
    plan_digest: Sha256
    plan_mode: Literal["strict", "slack"]
    qc_status: Literal[
        "missing",
        "malformed",
        "unbound",
        "uncalibrated",
        "speaker_skipped",
        "failed_or_warned",
        "screen_passed",
    ]
    qc_warnings: list[str] = Field(default_factory=list)
    qc_speaker_floor_status: SpeakerFloorStatus | None = None
    qc_speaker_direction: str | None = None
    denoise_noise_floor_db: float | None = None
    speech_track: AudioAsset
    mastered_output: AudioAsset | None = None
    measured_lufs: float | None = None
    fit_receipts: dict[str, Sha256] = Field(default_factory=dict)
    pitch_receipts: dict[str, Sha256] = Field(default_factory=dict)
    review_required: bool = True
    review_reasons: list[str] = Field(default_factory=list)


class StageABoundSlackReport(Contract):
    record_type: Literal["maya_stage_a_bound_slack_diagnostic"] = (
        "maya_stage_a_bound_slack_diagnostic"
    )
    schema_version: Literal["1.0"] = "1.0"
    request_digest: Sha256
    result_digest: Sha256
    vad_observation_sha256: Sha256
    excerpt_audio_sha256: Sha256
    assembly_digest: Sha256
    fit_plan_digest: Sha256 | None = None
    fit_receipts: dict[str, Sha256] = Field(default_factory=dict)
    qc_status: str
    qc_note: str
    speech_track: AudioAsset
    pitch_corrected_track: AudioAsset | None = None
    pitch_receipt_digest: Sha256 | None = None
    faded_speech_track: AudioAsset | None = None
    vocal_fade_receipt_digest: Sha256 | None = None
    mastered_output: AudioAsset | None = None
    review_required: Literal[True] = True
    note: Literal[
        "Diagnostic only: no fitting or pitch correction; VAD and content require review.",
        "Diagnostic only: verified prior fit; VAD and content require review.",
        "Diagnostic only: supplied pitch observations, VAD and content require review.",
    ] = "Diagnostic only: no fitting or pitch correction; VAD and content require review."


def _validate_vad_coverage(
    excerpt: Interval,
    coverage_start_seconds: float | None,
    coverage_end_seconds: float | None,
) -> tuple[bool, list[str]]:
    if coverage_start_seconds is None or coverage_end_seconds is None:
        return False, ["incomplete_vad_coverage: missing coverage bounds"]
    if not (math.isfinite(coverage_start_seconds) and math.isfinite(coverage_end_seconds)):
        return False, ["incomplete_vad_coverage: non-finite coverage bounds"]
    if coverage_start_seconds > excerpt.start_seconds or coverage_end_seconds < excerpt.end_seconds:
        return (
            False,
            [
                "incomplete_vad_coverage: "
                f"covered=[{coverage_start_seconds:.3f}, {coverage_end_seconds:.3f}] "
                f"does not cover excerpt=[{excerpt.start_seconds:.3f}, {excerpt.end_seconds:.3f}]"
            ],
        )
    return True, []


def prepare_stage_a_job(
    job: Path,
    segments: SegmentsRecord,
    speech_intervals: Sequence[SpeechInterval],
    rewrite_inputs: Sequence[RewriteInput],
    rewrite_client: RewriteClient,
    destination: Path,
    *,
    coverage_start_seconds: float | None = None,
    coverage_end_seconds: float | None = None,
    vocals_wav: Path | None = None,
    ambient_wav: Path | None = None,
    primary_asr_segments: Sequence[TranscriptPassage | ReferenceWindowCandidate] | None = None,
    fallback_asr_segments: Sequence[TranscriptPassage | ReferenceWindowCandidate] | None = None,
    reference_candidates: (
        Sequence[ReferenceWindowCandidate | Interval | tuple[float, float]] | None
    ) = None,
    config: AppConfig | None = None,
    rate_tracker: EmaRateTracker | None = None,
    split_after_seconds: float = 10.0,
    token_limit: int = 1800,
    max_foreign_ratio: float = 0.10,
    expand_parentheticals: bool = True,
    strict_vad_coverage: bool = False,
) -> StageAPrepareReport:
    """Prepare a Stage A job on CPU: VAD coverage, breath groups, reference, and rewrites."""
    job = Path(job)
    destination = Path(destination)
    cfg = config or AppConfig()

    source = read_record(job / "source.json", SourceRecord)
    ingest = read_record(job / "ingest.json", IngestRecord)
    if ingest.source != source or describe_audio(job, ingest.full_audio.path) != ingest.full_audio:
        raise ValueError("source PCM/ingestion receipt changed before Stage A preparation")

    report_path = destination / "stage-a-prepare.json"
    compact_path = destination / "compact_texts.json"
    if report_path.exists() or compact_path.exists():
        raise FileExistsError("Stage A prepare output already exists in destination")

    segment_list = segments.segments
    if rewrite_inputs:
        seg_ids = [s.segment_id for s in segment_list]
        rw_ids = [r.segment_id for r in rewrite_inputs]
        if len(rw_ids) != len(set(rw_ids)) or set(rw_ids) != set(seg_ids):
            raise ValueError("rewrite_inputs segment IDs must match segments exactly")
        target_languages = {r.target_language for r in rewrite_inputs}
        if len(target_languages) != 1:
            raise ValueError("all rewrite_inputs must share one target_language")
        target_language = next(iter(target_languages))
    else:
        target_language = "en"

    review_reasons: list[str] = []
    vad_complete, vad_reasons = _validate_vad_coverage(
        source.excerpt, coverage_start_seconds, coverage_end_seconds
    )
    if not vad_complete:
        if strict_vad_coverage:
            raise ValueError(vad_reasons[0])
        review_reasons.extend(vad_reasons)

    segment_plans: list[StageASegmentPlan] = []
    active_by_id: dict[str, float] = {}
    intervals_list = list(speech_intervals)
    for idx, seg in enumerate(segment_list):
        if idx + 1 < len(segment_list):
            next_gap_s = max(0.0, segment_list[idx + 1].start_seconds - seg.slot_end_seconds)
        else:
            next_gap_s = max(0.0, source.excerpt.end_seconds - seg.slot_end_seconds)

        proposal = propose_breath_groups(
            seg.start_seconds,
            seg.end_seconds,
            intervals_list,
            coverage_start_seconds=coverage_start_seconds,
            coverage_end_seconds=coverage_end_seconds,
            split_after_seconds=split_after_seconds,
        )
        if seg.duration_seconds > split_after_seconds:
            if proposal.proposed_cuts_seconds:
                review_reasons.append(
                    f"{seg.segment_id}:breath_group_split_review"
                    f"({len(proposal.proposed_cuts_seconds)} cuts)"
                )
            elif proposal.status == "no_valid_partition":
                review_reasons.append(f"{seg.segment_id}:no_valid_breath_group_partition")
        if proposal.active_speech_seconds <= 0.0:
            review_reasons.append(f"{seg.segment_id}:no_active_speech_detected")

        active_by_id[seg.segment_id] = proposal.active_speech_seconds
        segment_plans.append(
            StageASegmentPlan(
                segment_id=seg.segment_id,
                start_seconds=seg.start_seconds,
                end_seconds=seg.end_seconds,
                slot_end_seconds=seg.slot_end_seconds,
                active_speech_s=proposal.active_speech_seconds,
                next_gap_s=next_gap_s,
                breath_group_status=proposal.status,
                proposed_cuts_seconds=list(proposal.proposed_cuts_seconds),
            )
        )

    ref_source_wav = Path(vocals_wav) if vocals_wav is not None else job / ingest.full_audio.path
    selection = select_composite_reference(
        ref_source_wav,
        ambient_wav=Path(ambient_wav) if ambient_wav is not None else None,
        candidates=reference_candidates,
        speech_intervals=intervals_list if reference_candidates is None else None,
        primary_segments=primary_asr_segments,
        fallback_segments=fallback_asr_segments,
        config=cfg,
    )

    ref_record: ReferenceRecord | None = None
    if selection.selected is not None:
        ref_interval = Interval(
            start_seconds=selection.selected.start_seconds,
            end_seconds=selection.selected.end_seconds,
        )
        ref_transcript = (
            selection.ref_text.strip()
            if selection.ref_text and selection.ref_text.strip()
            else "[untranscribed]"
        )
        ref_record = prepare_maya_reference(
            job,
            cfg,
            ref_interval,
            ref_transcript,
            source_audio_path=vocals_wav,
            sample_format="pcm_s16le",
            target_peak_dbtp=-1.0,
        )
        if not selection.ref_text_trusted:
            review_reasons.append("reference_transcript_untrusted")
    else:
        review_reasons.append("no_eligible_reference_window")

    ref_summary = StageAReferenceSummary(
        reference_record=ref_record,
        ref_text=selection.ref_text,
        ref_text_trusted=selection.ref_text_trusted,
        best_asr_agreement=selection.best_asr_agreement,
        speaker_f0_median_hz=selection.speaker_f0_median_hz,
        speaker_rms_dbfs=selection.speaker_rms_dbfs,
    )

    rewrite_items: list[StageARewriteItem] = []
    compact_texts: dict[str, str] = {}
    if rewrite_inputs:
        effective_tracker = rate_tracker or EmaRateTracker(target_language)
        enriched_inputs = [
            RewriteInput(
                segment_id=item.segment_id,
                source=item.source,
                draft=item.draft,
                target_language=item.target_language,
                active_speech_s=(
                    item.active_speech_s
                    if item.active_speech_s is not None
                    else max(active_by_id[item.segment_id], 0.1)
                ),
            )
            for item in rewrite_inputs
        ]
        rewrite_results = run_rewrite_batches(
            enriched_inputs,
            rewrite_client,
            tracker=effective_tracker,
            token_limit=token_limit,
            max_foreign_ratio=max_foreign_ratio,
            expand_parentheticals=expand_parentheticals,
        )
        for res in rewrite_results:
            primary_hygiene = res.primary_hygiene or sanitize_for_tts(
                res.primary, expand_parentheticals=expand_parentheticals
            )
            compact_hygiene = res.compact_hygiene or sanitize_for_tts(
                res.compact, expand_parentheticals=expand_parentheticals
            )
            annotations = list(
                dict.fromkeys(
                    (*primary_hygiene.review_annotations, *compact_hygiene.review_annotations)
                )
            )
            expanded = list(
                dict.fromkeys(
                    (
                        *primary_hygiene.expanded_parentheticals,
                        *compact_hygiene.expanded_parentheticals,
                    )
                )
            )
            needs_review = res.requires_review or res.primary_fallback or res.compact_fallback
            if annotations:
                review_reasons.append(
                    f"{res.segment_id}:tts_hygiene_review({','.join(annotations)})"
                )
            if res.primary_fallback or res.compact_fallback:
                review_reasons.append(f"{res.segment_id}:rewrite_fallback")

            rewrite_items.append(
                StageARewriteItem(
                    segment_id=res.segment_id,
                    primary=res.primary,
                    compact=res.compact,
                    primary_fallback=res.primary_fallback,
                    compact_fallback=res.compact_fallback,
                    requires_review=needs_review,
                    review_annotations=annotations,
                    expanded_parentheticals=expanded,
                    notes=list(res.notes),
                )
            )
            compact_texts[res.segment_id] = res.compact

    destination.mkdir(parents=True, exist_ok=True)
    compact_path.write_text(
        json.dumps(compact_texts, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    report = StageAPrepareReport(
        job_id=source.job_id,
        source_sha256=source.source_sha256,
        excerpt=source.excerpt,
        target_language=target_language,
        vad_coverage_complete=vad_complete,
        coverage_start_seconds=coverage_start_seconds,
        coverage_end_seconds=coverage_end_seconds,
        segments=segment_plans,
        reference=ref_summary,
        rewrites=rewrite_items,
        compact_texts_path=compact_path.name,
        review_required=bool(review_reasons),
        review_reasons=review_reasons,
    )
    write_record_new(report_path, report)
    return report


def _warning_code(item: object) -> str | None:
    if isinstance(item, str) and item.strip():
        return item.strip()
    if isinstance(item, Mapping):
        code = item.get("code")
        if isinstance(code, str) and code.strip():
            return code.strip()
    return None


def _warning_text(item: object) -> str:
    return _warning_code(item) or str(item)


def _uncalibrated_direction(item: object) -> str | None:
    """Return a direction for uncalibrated speaker warnings, else None."""
    if _warning_code(item) != _SPEAKER_UNCALIBRATED_CODE:
        return None
    direction = item.get("direction") if isinstance(item, Mapping) else None
    if isinstance(direction, str) and direction.strip():
        return direction.strip()
    return _SPEAKER_DIRECTION_UNKNOWN


def _row_uncalibrated_direction(row: Mapping[str, object], report_direction: object) -> str | None:
    """Detect a measured, uncalibrated similarity recorded on a segment row."""
    selected = row.get("selected_attempt")
    if not isinstance(selected, Mapping) or selected.get("speaker_similarity") is None:
        return None
    status = row.get("speaker_floor_status")
    if not isinstance(status, str):
        status = selected.get("speaker_floor_status")
    if status != "uncalibrated":
        return None
    direction = row.get("speaker_direction")
    if not (isinstance(direction, str) and direction.strip()):
        direction = report_direction
    if isinstance(direction, str) and direction.strip():
        return direction.strip()
    return _SPEAKER_DIRECTION_UNKNOWN


def _inspect_qc_report(
    result_root: Path,
    qc_report_path: Path | None,
    *,
    expected_segment_ids: set[str] | None = None,
) -> tuple[
    Literal["missing", "malformed", "uncalibrated", "failed_or_warned", "screen_passed"],
    list[str],
    list[str],
]:
    candidate = qc_report_path
    if candidate is None:
        for rel in ("evidence/qc_report.json", "qc_report.json"):
            path = result_root / rel
            if path.is_file():
                candidate = path
                break
    if candidate is None or not candidate.is_file():
        return "missing", [], ["missing_qc_report"]

    try:
        payload = json.loads(candidate.read_text(encoding="utf-8"))
        if (
            not isinstance(payload, dict)
            or not isinstance(payload.get("segments"), list)
            or not payload["segments"]
        ):
            raise ValueError("qc_report must be a JSON object with a non-empty segments list")
        top_warnings = payload.get("warnings", [])
        if not isinstance(top_warnings, list):
            raise ValueError("qc_report warnings must be a list")
    except (OSError, ValueError, TypeError):
        return "malformed", [], ["malformed_qc_report"]

    warnings: list[str] = []
    reasons: list[str] = []
    uncalibrated_notes: list[str] = []
    seen_uncalibrated: set[str] = set()

    def record_uncalibrated(segment_id: str | None, direction: str) -> None:
        note = (
            f"{segment_id}:speaker_similarity_uncalibrated({direction})"
            if segment_id
            else f"speaker_similarity_uncalibrated({direction})"
        )
        if note not in seen_uncalibrated:
            seen_uncalibrated.add(note)
            uncalibrated_notes.append(note)

    for item in top_warnings:
        text = _warning_text(item)
        warnings.append(text)
        direction = _uncalibrated_direction(item)
        if direction is None:
            reasons.append(f"qc_warning:{text}")
        else:
            raw_id = item.get("segment_id") if isinstance(item, Mapping) else None
            segment_id = raw_id.strip() if isinstance(raw_id, str) and raw_id.strip() else None
            record_uncalibrated(segment_id, direction)

    report_direction = payload.get("speaker_direction")
    seen_ids: set[str] = set()
    for row in payload["segments"]:
        if not isinstance(row, dict):
            return "malformed", warnings, [*reasons, "malformed_qc_segment"]
        seg_id = row.get("segment_id")
        if not isinstance(seg_id, str) or not seg_id.strip():
            return "malformed", warnings, [*reasons, "missing_qc_segment_id"]
        seen_ids.add(seg_id)
        if row.get("passed_qc") is not True:
            reasons.append(f"{seg_id}:qc_failed")
        seg_warnings = row.get("warnings", [])
        if not isinstance(seg_warnings, list):
            return "malformed", warnings, [*reasons, f"{seg_id}:malformed_qc_warnings"]
        for item in seg_warnings:
            text = _warning_text(item)
            warnings.append(f"{seg_id}:{text}")
            direction = _uncalibrated_direction(item)
            if direction is None:
                reasons.append(f"{seg_id}:qc_warning:{text}")
            else:
                record_uncalibrated(seg_id, direction)
        direction = _row_uncalibrated_direction(row, report_direction)
        if direction is not None:
            record_uncalibrated(seg_id, direction)

    if expected_segment_ids is not None and seen_ids != expected_segment_ids:
        return "malformed", warnings, [*reasons, "qc_segment_mismatch"]
    if reasons:
        return "failed_or_warned", warnings, [*reasons, *uncalibrated_notes]
    if uncalibrated_notes:
        return "uncalibrated", warnings, uncalibrated_notes
    return "screen_passed", warnings, []


def _qc_speaker_evidence(path: Path) -> tuple[SpeakerFloorStatus | None, str | None]:
    """Read report-level speaker floor status and direction from a sealed report."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None, None
    if not isinstance(payload, Mapping):
        return None, None
    raw_status = payload.get("speaker_floor_status")
    status: SpeakerFloorStatus | None = (
        raw_status
        if raw_status in ("calibrated", "language_default", "uncalibrated", "skipped")
        else None
    )
    raw_direction = payload.get("speaker_direction")
    direction = (
        raw_direction.strip() if isinstance(raw_direction, str) and raw_direction.strip() else None
    )
    return status, direction


def _uncalibrated_qc_note(direction: str | None) -> str:
    detail = f" ({direction})" if direction else ""
    return (
        f"Speaker similarity is uncalibrated{detail}; recorded as review evidence, "
        "not a pass or failure."
    )


def _assemble_slack_track(
    request: SynthesisRequest,
    result: SynthesisResult,
    result_root: Path,
    plan: SlackAsymmetricResultPlan,
    fit_reports: Mapping[str, tuple[Path, MeasuredAsymmetricFit]],
    destination: Path,
) -> tuple[AudioAsset, list[tuple[float, float]]]:
    destination.mkdir(parents=False, exist_ok=False)
    rate = plan.sample_rate
    origin = request.source.excerpt.start_seconds
    timeline_samples = _sample(request.source.excerpt.end_seconds, origin, rate)
    track_file = destination / "track.wav"
    speech_intervals: list[tuple[float, float]] = []

    cursor = 0
    with wave.open(str(track_file), "wb") as output:
        output.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        for idx, item in enumerate(plan.items):
            if item.status == "unchanged":
                asset, root = item.source_audio, result_root
            elif item.status == "stretch":
                root, report = fit_reports[item.segment_id]
                if report.candidate is None:
                    raise ValueError(f"{item.segment_id}: missing fitted candidate")
                asset = report.candidate
            else:
                raise ValueError(f"{item.segment_id}: cannot assemble status {item.status}")

            start_sample = item.slot_start_sample
            if start_sample < cursor:
                raise ValueError(f"{item.segment_id}: placement overlaps previous audio")
            if start_sample > cursor:
                _zeros(output, start_sample - cursor, 2)

            src_path = contained_file(root, asset.path)
            with wave.open(str(src_path), "rb") as src_wav:
                frames = src_wav.readframes(src_wav.getnframes())
            sample_count = len(frames) // 2
            end_sample = start_sample + sample_count
            next_limit = (
                plan.items[idx + 1].slot_start_sample
                if idx + 1 < len(plan.items)
                else timeline_samples
            )
            if end_sample > next_limit:
                raise ValueError(
                    f"{item.segment_id}: placed audio ({end_sample}) exceeds limit ({next_limit})"
                )
            output.writeframesraw(frames)
            cursor = end_sample
            speech_intervals.append((start_sample / rate, end_sample / rate))

        if cursor < timeline_samples:
            _zeros(output, timeline_samples - cursor, 2)

    return describe_audio(destination, "track.wav"), speech_intervals


def finalize_stage_a_dub(
    request_root: Path,
    result_root: Path,
    destination: Path,
    *,
    vocals_wav: Path | None = None,
    ambient_wav: Path | None = None,
    vad_onset_offsets_s: dict[str, float] | None = None,
    next_gaps_s: dict[str, float] | None = None,
    allow_slack_borrowing: bool | None = None,
    qc_report_path: Path | None = None,
    denoise_noise_floor_db: float | None = None,
    pitch_f0_observations: dict[str, dict[str, float]] | None = None,
    ffmpeg: str = "ffmpeg",
    rubberband_cli: str = "rubberband",
    backend: Literal["auto", "ffmpeg", "cli", "pyrubberband"] = "auto",
    timeout_seconds: float = 600.0,
) -> StageAFinalizeReport:
    """Inspect QC, plan & measure Rubber Band fit, build track, and optionally master mix."""
    request_root = Path(request_root)
    result_root = Path(result_root)
    destination = Path(destination)

    if (vocals_wav is None) != (ambient_wav is None):
        raise ValueError("both vocals_wav and ambient_wav must be supplied together for mastering")
    if denoise_noise_floor_db is not None:
        if not math.isfinite(denoise_noise_floor_db) or not -80 <= denoise_noise_floor_db <= -20:
            raise ValueError("denoise_noise_floor_db must be finite and between -80 and -20 dB")
        if vocals_wav is None:
            raise ValueError("denoising requires vocals_wav and ambient_wav for mastering")

    input_roots = [request_root, result_root]
    if vocals_wav is not None and ambient_wav is not None:
        vocals_wav = Path(vocals_wav)
        ambient_wav = Path(ambient_wav)
        input_roots.extend([vocals_wav.parent, ambient_wav.parent])

    if any(destination.resolve().is_relative_to(root.resolve()) for root in input_roots):
        raise ValueError("finalize destination must be outside all input roots")

    request = validate_request_bundle(request_root)
    result = validate_result_bundle(request, result_root, require_complete=True)

    inspected_qc_status, qc_warnings, review_reasons = _inspect_qc_report(
        result_root,
        qc_report_path,
        expected_segment_ids={s.segment_id for s in request.segments.segments},
    )
    canonical_qc = result_root / "evidence/qc_report.json"
    qc_speaker_floor_status: SpeakerFloorStatus | None = None
    qc_speaker_direction: str | None = None
    if qc_report_path is not None and qc_report_path.resolve() != canonical_qc.resolve():
        qc_status = "unbound"
        qc_note = "External QC report is not bound to the validated result; review required."
    else:
        qc_status, qc_note = assess_result_qc(request, result, result_root)
        qc_speaker_floor_status, qc_speaker_direction = _qc_speaker_evidence(canonical_qc)
        if qc_status == "screen_passed" and inspected_qc_status == "uncalibrated":
            qc_status = "uncalibrated"
            qc_note = _uncalibrated_qc_note(qc_speaker_direction)
    if qc_status != "screen_passed":
        review_reasons.append(f"qc_evidence:{qc_status}: {qc_note}")

    use_slack = (
        allow_slack_borrowing
        if allow_slack_borrowing is not None
        else (next_gaps_s is not None or vad_onset_offsets_s is not None)
    )
    if use_slack:
        plan: AsymmetricResultPlan | SlackAsymmetricResultPlan = plan_asymmetric_result_with_slack(
            request_root,
            result_root,
            allow_slack_borrowing=True,
            vad_onset_offsets_s=vad_onset_offsets_s,
        )
        plan_mode: Literal["strict", "slack"] = "slack"
    else:
        plan = plan_asymmetric_result(request_root, result_root)
        plan_mode = "strict"

    if not plan.feasible:
        raise ValueError("unresolved asymmetric fit; compact text or review required")

    if pitch_f0_observations is not None:
        if not isinstance(plan, AsymmetricResultPlan):
            raise ValueError("pitch correction currently supports strict-slot plans only")
        if not isinstance(pitch_f0_observations, dict) or not pitch_f0_observations:
            raise ValueError("pitch observations must be a non-empty segment mapping")
        segment_ids = {item.segment_id for item in plan.items}
        for segment_id, values in pitch_f0_observations.items():
            if (
                segment_id not in segment_ids
                or not isinstance(values, dict)
                or set(values) != {"segment_f0_hz", "target_f0_hz"}
            ):
                raise ValueError("pitch observations must match plan segments and F0 fields")
            for value in values.values():
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (float, int))
                    or not math.isfinite(value)
                    or value <= 0
                ):
                    raise ValueError("pitch F0 observations must be finite positive numbers")
            if (
                compute_pitch_correction_semitones(values["segment_f0_hz"], values["target_f0_hz"])
                == 0
            ):
                raise ValueError(
                    f"{segment_id}: pitch difference is within the correction deadband"
                )

    destination.mkdir(parents=True, exist_ok=False)
    write_record_new(destination / "asymmetric-plan.json", plan)

    plan_digest = digest(plan)
    fit_roots: list[Path] = []
    fit_reports: dict[str, tuple[Path, MeasuredAsymmetricFit]] = {}
    fit_receipts: dict[str, Sha256] = {}

    for item in plan.items:
        if item.status == "stretch":
            fit_dir = destination / f"fit-{item.segment_id}"
            gap_s = 0.0
            onset_s = 0.0
            if isinstance(plan, SlackAsymmetricResultPlan):
                gap_s = (
                    next_gaps_s.get(item.segment_id, item.next_gap_seconds)
                    if next_gaps_s is not None
                    else item.next_gap_seconds
                )
                onset_s = (
                    vad_onset_offsets_s.get(item.segment_id, 0.0)
                    if vad_onset_offsets_s is not None
                    else 0.0
                )
            fit_report = measure_asymmetric_fit(
                audio_root=result_root,
                audio=item.source_audio,
                request_digest=plan.request_digest,
                result_digest=plan.result_digest,
                plan_digest=plan_digest,
                segment_id=item.segment_id,
                slot_samples=item.slot_samples,
                previous_tempo=item.previous_tempo,
                destination=fit_dir,
                ffmpeg=ffmpeg,
                rubberband_cli=rubberband_cli,
                backend=backend,
                timeout_seconds=timeout_seconds,
                next_gap_s=gap_s,
                vad_onset_offset_s=onset_s,
            )
            if fit_report.status != "candidate_fits":
                raise ValueError(
                    f"{item.segment_id}: measured candidate does not fit ({fit_report.status})"
                )
            fit_roots.append(fit_dir)
            fit_reports[item.segment_id] = (fit_dir, fit_report)
            fit_receipts[item.segment_id] = digest(fit_report)

    timeline_root = destination / "timeline"
    pitch_receipts: dict[str, Sha256] = {}
    speech_root_name = "timeline"
    if isinstance(plan, AsymmetricResultPlan):
        track = assemble_asymmetric_track(request_root, result_root, plan, fit_roots, timeline_root)
        speech_track = track.track
        speech_intervals = [
            (
                p.excerpt_start_sample / track.sample_rate,
                p.excerpt_end_sample / track.sample_rate,
            )
            for p in track.placements
        ]
        if pitch_f0_observations is not None:
            pitch_roots = []
            for segment_id, values in pitch_f0_observations.items():
                pitch_root = destination / f"pitch-{segment_id}"
                candidate = create_pitch_candidate(
                    request_root,
                    result_root,
                    plan,
                    fit_roots,
                    segment_id,
                    pitch_root,
                    segment_f0_hz=float(values["segment_f0_hz"]),
                    target_f0_hz=float(values["target_f0_hz"]),
                    backend=backend,
                    ffmpeg=ffmpeg,
                    rubberband_cli=rubberband_cli,
                    timeout_seconds=timeout_seconds,
                )
                pitch_roots.append(pitch_root)
                pitch_receipts[segment_id] = digest(candidate)
            speech_root_name = "pitch-timeline"
            speech_root = destination / speech_root_name
            speech_track = assemble_pitch_timeline(
                request_root,
                result_root,
                plan,
                fit_roots,
                timeline_root,
                track,
                pitch_roots,
                speech_root,
            )
            review_reasons.append(
                "pitch_correction: supplied F0 observations and audio require review"
            )
    else:
        speech_track, speech_intervals = _assemble_slack_track(
            request, result, result_root, plan, fit_reports, timeline_root
        )

    mastered_output: AudioAsset | None = None
    measured_lufs: float | None = None
    if vocals_wav is not None and ambient_wav is not None:
        vocals_asset = describe_audio(vocals_wav.parent, vocals_wav.name)
        ambient_asset = describe_audio(ambient_wav.parent, ambient_wav.name)
        master = master_dub_mix(
            dub_root=destination / speech_root_name,
            dub_vocals=speech_track,
            reference_root=vocals_wav.parent,
            reference_vocals=vocals_asset,
            ambient_root=ambient_wav.parent,
            ambient=ambient_asset,
            destination=destination / "master",
            speech_intervals=speech_intervals,
            constant_ambient=True,
            target_i=-16.0,
            target_tp=-1.0,
            denoise_noise_floor_db=denoise_noise_floor_db,
            ffmpeg=ffmpeg,
            timeout_seconds=timeout_seconds,
        )
        mastered_output = master.output.model_copy(update={"path": f"master/{master.output.path}"})
        measured_lufs = master.loudnorm.measured_output_i_lufs

    report = StageAFinalizeReport(
        request_digest=plan.request_digest,
        result_digest=plan.result_digest,
        plan_digest=plan_digest,
        plan_mode=plan_mode,
        qc_status=qc_status,
        qc_warnings=qc_warnings,
        qc_speaker_floor_status=qc_speaker_floor_status,
        qc_speaker_direction=qc_speaker_direction,
        denoise_noise_floor_db=denoise_noise_floor_db,
        speech_track=speech_track.model_copy(
            update={"path": f"{speech_root_name}/{speech_track.path}"}
        ),
        mastered_output=mastered_output,
        measured_lufs=measured_lufs,
        fit_receipts=fit_receipts,
        pitch_receipts=pitch_receipts,
        review_required=True,
        review_reasons=review_reasons,
    )
    write_record_new(destination / "stage-a-finalize.json", report)
    return report


def finalize_bound_slack_diagnostic(
    request_root: Path,
    result_root: Path,
    job: Path,
    activity: SpeechActivityResult,
    destination: Path,
    *,
    vocals_wav: Path | None = None,
    ambient_wav: Path | None = None,
    fit_plan: AsymmetricResultPlan | SlackAsymmetricResultPlan | SourceSlackFitPlan | None = None,
    fit_roots: Sequence[Path] = (),
    derived_root: Path | None = None,
    pitch_f0_observations: dict[str, dict[str, float]] | None = None,
    pitch_backend: Literal["auto", "ffmpeg", "cli", "pyrubberband"] = "cli",
    rubberband_cli: str = "rubberband",
    ffmpeg: str = "ffmpeg",
    timeout_seconds: float = 600.0,
) -> StageABoundSlackReport:
    """Assemble source-bound VAD placements of result or verified fit WAVs for review.

    No model is run and no new timing stretch is attempted. An explicit optional
    pitch correction is performed at 1.0x with no change in sample counts. Already fitting WAVs
    may borrow observed silence; impossible placements stop before assembly.
    VAD metadata is not proof of detector execution or phrase-safe timing.
    """
    request_root, result_root, job, destination = map(
        Path, (request_root, result_root, job, destination)
    )
    if (vocals_wav is None) != (ambient_wav is None):
        raise ValueError("both vocals_wav and ambient_wav are required for mastering")
    fit_roots = tuple(Path(root) for root in fit_roots)
    roots = [request_root, result_root, job, *fit_roots]
    if derived_root is not None:
        derived_root = Path(derived_root)
        roots.append(derived_root)
    if vocals_wav is not None and ambient_wav is not None:
        vocals_wav, ambient_wav = Path(vocals_wav), Path(ambient_wav)
        roots.extend([vocals_wav.parent, ambient_wav.parent])
    if any(destination.resolve().is_relative_to(root.resolve()) for root in roots):
        raise ValueError("diagnostic destination must be outside all input roots")
    request = validate_request_bundle(request_root)
    result = validate_result_bundle(request, result_root, require_complete=True)
    by_segment = {item.segment_id: item.audio for item in result.segments}
    if fit_plan is None and fit_roots:
        raise ValueError("fit receipts require their verified plan")
    evidence = observe_slack(request_root, job, activity, derived_root=derived_root)
    source_fit = isinstance(fit_plan, SourceSlackFitPlan)
    proposal = None
    if source_fit:
        fits, checked = verify_source_slack_receipts(
            request_root,
            result_root,
            job,
            activity,
            evidence,
            fit_plan,
            list(fit_roots),
            derived_root=derived_root,
        )
    else:
        fits = (
            verify_asymmetric_receipts(request_root, result_root, fit_plan, list(fit_roots))
            if fit_plan is not None
            else {}
        )
        fit_root_by_segment = {
            read_record(root / "asymmetric-fit.json", MeasuredAsymmetricFit).segment_id: root
            for root in fit_roots
        }
        candidates = []
        for segment in request.segments.segments:
            fit = fits.get(segment.segment_id)
            if fit is not None:
                assert fit.candidate is not None
                candidates.append(
                    MeasuredSlackCandidate(
                        segment.segment_id, fit_root_by_segment[segment.segment_id], fit.candidate
                    )
                )
            else:
                candidates.append(
                    MeasuredSlackCandidate(
                        segment.segment_id, result_root, by_segment[segment.segment_id]
                    )
                )
        candidates = tuple(candidates)
        proposal = propose_bound_slack_placements(
            request_root,
            result_root,
            job,
            activity,
            evidence,
            candidates,
            plan=fit_plan,
            fit_roots=fit_roots,
            derived_root=derived_root,
        )
    qc_status, qc_note = assess_result_qc(request, result, result_root)
    destination.mkdir(parents=True, exist_ok=False)
    if source_fit:
        assembly = assemble_source_slack_track(
            request_root,
            result_root,
            job,
            activity,
            evidence,
            fit_plan,
            fit_roots,
            destination / "timeline",
            derived_root=derived_root,
        )
    else:
        assert proposal is not None
        assembly = assemble_bound_slack_track(
            request_root,
            result_root,
            job,
            activity,
            evidence,
            candidates,
            proposal,
            destination / "timeline",
            plan=fit_plan,
            fit_roots=fit_roots,
            derived_root=derived_root,
        )
    mastered_output = None
    faded_speech_track = None
    vocal_fade_receipt_digest = None
    pitch_corrected_track = None
    pitch_receipt_digest = None
    pitch = None
    speech_root = destination / "timeline"
    speech_asset = assembly.output
    if pitch_f0_observations is not None:
        from maya_dub.pitch_candidate import correct_slack_pitch

        pitch = correct_slack_pitch(
            assembly_root=speech_root,
            assembly=assembly,
            observations=pitch_f0_observations,
            destination=destination / "pitch",
            backend=pitch_backend,
            ffmpeg=ffmpeg,
            rubberband_cli=rubberband_cli,
            timeout_seconds=timeout_seconds,
        )
        speech_root = destination / "pitch"
        speech_asset = pitch.output
        pitch_corrected_track = pitch.output.model_copy(
            update={"path": f"pitch/{pitch.output.path}"}
        )
        pitch_receipt_digest = digest(pitch)
    if vocals_wav is not None and ambient_wav is not None:
        from maya_dub.slack_assembly import fade_vocal_edges

        fades = fade_vocal_edges(
            source_root=speech_root,
            source=speech_asset,
            placements=assembly.placements,
            destination=destination / "vocal-fades",
        )
        faded_speech_track = fades.output.model_copy(
            update={"path": f"vocal-fades/{fades.output.path}"}
        )
        vocal_fade_receipt_digest = digest(fades)
        master = master_dub_mix(
            dub_root=destination / "vocal-fades",
            dub_vocals=fades.output,
            reference_root=vocals_wav.parent,
            reference_vocals=describe_audio(vocals_wav.parent, vocals_wav.name),
            ambient_root=ambient_wav.parent,
            ambient=describe_audio(ambient_wav.parent, ambient_wav.name),
            destination=destination / "master",
            speech_intervals=[
                (
                    p.start_sample / assembly.output.sample_rate,
                    p.end_sample / assembly.output.sample_rate,
                )
                for p in assembly.placements
            ],
            constant_ambient=True,
            ffmpeg=ffmpeg,
            timeout_seconds=timeout_seconds,
        )
        mastered_output = master.output.model_copy(update={"path": f"master/{master.output.path}"})
    if source_fit:
        if verify_source_slack_receipts(
            request_root,
            result_root,
            job,
            activity,
            evidence,
            fit_plan,
            list(fit_roots),
            derived_root=derived_root,
        ) != (fits, checked):
            raise ValueError("source or synthesis inputs changed during finalization")
    elif (
        propose_bound_slack_placements(
            request_root,
            result_root,
            job,
            activity,
            evidence,
            candidates,
            plan=fit_plan,
            fit_roots=fit_roots,
            derived_root=derived_root,
        )
        != proposal
    ):
        raise ValueError("source or synthesis inputs changed during finalization")
    if describe_audio(destination / "timeline", assembly.output.path) != assembly.output:
        raise ValueError("assembled track changed during finalization")
    if pitch is not None:
        from maya_dub.pitch_candidate import SlackPitchReceipt

        if (
            describe_audio(destination / "pitch", pitch.output.path) != pitch.output
            or read_record(destination / "pitch/slack-pitch.json", SlackPitchReceipt) != pitch
        ):
            raise ValueError("pitch timeline changed during finalization")
    report = StageABoundSlackReport(
        request_digest=assembly.request_digest,
        result_digest=assembly.result_digest,
        vad_observation_sha256=assembly.vad_observation_sha256,
        excerpt_audio_sha256=assembly.excerpt_audio_sha256,
        assembly_digest=digest(assembly),
        fit_plan_digest=assembly.fit_plan_digest,
        fit_receipts={segment_id: digest(fit) for segment_id, fit in fits.items()},
        note=(
            "Diagnostic only: supplied pitch observations, VAD and content require review."
            if pitch_f0_observations is not None
            else "Diagnostic only: verified prior fit; VAD and content require review."
            if fits
            else "Diagnostic only: no fitting or pitch correction; VAD and content require review."
        ),
        qc_status=qc_status,
        qc_note=qc_note,
        speech_track=assembly.output.model_copy(
            update={"path": f"timeline/{assembly.output.path}"}
        ),
        pitch_corrected_track=pitch_corrected_track,
        pitch_receipt_digest=pitch_receipt_digest,
        faded_speech_track=faded_speech_track,
        vocal_fade_receipt_digest=vocal_fade_receipt_digest,
        mastered_output=mastered_output,
    )
    write_record_new(destination / "stage-a-bound-slack.json", report)
    return report


# CPU-only diagnostic finishing of a validated, returned synthesis result

_SPEAKER_SKIPPED_CODE = "qc_speaker_similarity_skipped"


def _is_skipped_warning(item: object) -> bool:
    if isinstance(item, dict):
        return item.get("code") == _SPEAKER_SKIPPED_CODE
    return item == _SPEAKER_SKIPPED_CODE


def _is_uncalibrated_warning(item: object) -> bool:
    if isinstance(item, dict):
        return item.get("code") == _SPEAKER_UNCALIBRATED_CODE
    return item == _SPEAKER_UNCALIBRATED_CODE


def _warning_direction(item: object) -> str | None:
    direction = item.get("direction") if isinstance(item, dict) else None
    return direction.strip() if isinstance(direction, str) and direction.strip() else None


class StageAFinishReceipt(Contract):
    """A diagnostic track and master linked to validated inputs and fit plan."""

    record_type: Literal["maya_stage_a_diagnostic_finish"] = "maya_stage_a_diagnostic_finish"
    schema_version: Literal["1.0"] = "1.0"
    request_digest: Sha256
    result_digest: Sha256
    plan_digest: Sha256
    track_digest: Sha256
    master_digest: Sha256
    reference: AudioAsset
    ambient: AudioAsset
    output: AudioAsset
    approval_status: Literal["review_required"] = "review_required"
    quality_status: Literal["not_evaluated"] = "not_evaluated"
    qc_evidence_status: Literal[
        "missing",
        "malformed",
        "unbound",
        "uncalibrated",
        "speaker_skipped",
        "failed_or_warned",
        "screen_passed",
    ] = "missing"
    qc_evidence_note: str = "QC evidence was not assessed."
    note: Literal[
        "Post-result diagnostic only: no VAD, rewriting, synthesis or quality approval."
    ] = "Post-result diagnostic only: no VAD, rewriting, synthesis or quality approval."


def assess_result_qc(
    request: SynthesisRequest, result: SynthesisResult, result_root: Path
) -> tuple[str, str]:
    """Classify sealed QC evidence without treating a screen as quality approval.

    Call only with a validated result bundle. Reports and per-segment receipts
    must both be in the hashed recovery inventory and agree with approved text
    and returned WAV identities; missing or historical evidence routes to review.
    """
    recovery = {asset.path for asset in result.recovery_receipts}
    report_path = "evidence/qc_report.json"
    if report_path not in recovery:
        return "missing", "No sealed QC report; review required."
    try:
        report = json.loads(contained_file(result_root, report_path).read_text())
        if not isinstance(report, dict) or not isinstance(report.get("segments"), list):
            raise ValueError("QC report must contain segments")
        warnings = report.get("warnings")
        if not isinstance(warnings, list):
            raise ValueError("QC warnings must be a list")
        rows = report["segments"]
        if any(not isinstance(row, dict) for row in rows):
            raise ValueError("QC segment must be an object")
        ids = [row.get("segment_id") for row in rows]
        expected = {segment.segment_id for segment in request.segments.segments}
        if len(ids) != len(expected) or set(ids) != expected:
            raise ValueError("QC segment set differs from request")
        if (
            report.get("request_digest") != digest(request)
            or report.get("target_language") != request.translation.target_language
        ):
            return "unbound", "QC report is not bound to the current request and language."
        translations = {item.segment_id: item for item in request.translation.translations}
        results = {item.segment_id: item for item in result.segments}
        report_direction = report.get("speaker_direction")
        uncalibrated_segments: list[str] = []
        uncalibrated_directions: list[str] = []
        top_level_uncalibrated = any(_is_uncalibrated_warning(item) for item in warnings)
        skipped_segments: list[str] = []
        for row in rows:
            segment_id = row["segment_id"]
            if not isinstance(row.get("warnings"), list) or not isinstance(
                row.get("passed_qc"), bool
            ):
                raise ValueError("QC segment status or warnings are malformed")
            selected = row.get("selected_attempt")
            if not isinstance(selected, dict) or not isinstance(selected.get("passed"), bool):
                raise ValueError("QC selected attempt is malformed")
            if selected["passed"] != row["passed_qc"]:
                return "unbound", "QC selected attempt conflicts with its segment status."
            floor_status = row.get("speaker_floor_status")
            if not isinstance(floor_status, str):
                floor_status = selected.get("speaker_floor_status")
            warning_evidence = [item for item in row["warnings"] if _is_uncalibrated_warning(item)]
            uncalibrated = bool(warning_evidence) or (
                floor_status == "uncalibrated" and selected.get("speaker_similarity") is not None
            )
            skipped = floor_status == "skipped"
            if skipped:
                skipped_segments.append(segment_id)
            if row["passed_qc"]:
                if any(selected.get(key) is not True for key in ("duration_ok", "pitch_ok")):
                    return "unbound", "QC pass lacks passing duration and pitch checks."
                if selected.get("speaker_ok") is not True and not (
                    (uncalibrated or skipped) and selected.get("speaker_ok") is None
                ):
                    return "unbound", "QC pass lacks a passing speaker check."
            if uncalibrated:
                uncalibrated_segments.append(segment_id)
                direction = row.get("speaker_direction")
                if not (isinstance(direction, str) and direction.strip()):
                    direction = report_direction
                if not (isinstance(direction, str) and direction.strip()):
                    for item in warning_evidence:
                        direction = _warning_direction(item)
                        if direction:
                            break
                if isinstance(direction, str) and direction.strip():
                    normalized = direction.strip()
                    if normalized not in uncalibrated_directions:
                        uncalibrated_directions.append(normalized)
            variant = row.get("selected_variant")
            text = row.get("selected_text")
            approved = translations[segment_id]
            if variant not in ("primary", "compact") or not isinstance(text, str):
                return "unbound", "Selected speech text or variant is unavailable."
            expected_text = approved.text if variant == "primary" else approved.compact_text
            if (
                expected_text is None
                or text != expected_text
                or row.get("selected_text_sha256")
                != hashlib.sha256(text.encode("utf-8")).hexdigest()
            ):
                return "unbound", "Selected speech text is not bound to the approved translation."
            relative = f"receipts/{segment_id}.json"
            if relative not in recovery:
                return "unbound", "Per-segment QC receipt is not sealed in the result."
            receipt = read_record(contained_file(result_root, relative), SegmentReceipt)
            if (
                receipt.segment_id != segment_id
                or receipt.request_digest != digest(request)
                or receipt.conditioning_identity != conditioning_identity(request)
                or receipt.audio != results[segment_id].audio
                or receipt.qc_report != row
            ):
                return "unbound", "QC segment receipt does not match the result audio and report."
        real_warnings = [
            item
            for item in warnings
            if not _is_uncalibrated_warning(item) and not _is_skipped_warning(item)
        ]
        real_segment_warning = any(
            any(
                not _is_uncalibrated_warning(item) and not _is_skipped_warning(item)
                for item in row["warnings"]
            )
            for row in rows
        )
        if real_warnings or real_segment_warning or any(not row["passed_qc"] for row in rows):
            return "failed_or_warned", "QC reported a failure or warning; review required."
        if skipped_segments or any(_is_skipped_warning(item) for item in warnings):
            return "speaker_skipped", "Speaker similarity was skipped; voice review required."
        if uncalibrated_segments or top_level_uncalibrated:
            detail = f" ({', '.join(uncalibrated_directions)})" if uncalibrated_directions else ""
            return (
                "uncalibrated",
                f"Speaker similarity is uncalibrated{detail}; recorded as review evidence, "
                "not a pass or failure.",
            )
        return (
            "screen_passed",
            "Recorded QC screen passed; content, voice and timing still require review.",
        )
    except (OSError, ValueError, TypeError, KeyError):
        return "malformed", "QC evidence is malformed or unreadable; review required."


def finish_stage_a_result(
    request_root: Path,
    result_root: Path,
    ambient_root: Path,
    ambient_path: str,
    destination: Path,
    *,
    ffmpeg: str = "ffmpeg",
    timeout_seconds: float = 600,
) -> StageAFinishReceipt:
    """Fit, assemble, and master returned audio, requiring independent review.

    Uses untrimmed source audio and strict source slots. An infeasible plan,
    unverified fitted passage, unavailable stretcher, mismatched ambient audio,
    or clipping stops processing; partial attempt files remain for inspection.
    Reference and ambient must correspond to the input audio as established by
    the caller; waveform identity does not establish separation quality.
    """
    roots = [Path(request_root), Path(result_root), Path(ambient_root)]
    destination = Path(destination)
    if any(destination.resolve().is_relative_to(root.resolve()) for root in roots):
        raise ValueError("diagnostic output must be outside all input roots")
    request = validate_request_bundle(roots[0])
    result = validate_result_bundle(request, roots[1], require_complete=True)
    qc_status, qc_note = assess_result_qc(request, result, roots[1])
    plan = plan_asymmetric_result(roots[0], roots[1])
    if not plan.feasible:
        raise ValueError("unresolved asymmetric fit; compact text or review required")
    reference = describe_audio(roots[0], request.reference.audio.path)
    ambient = describe_audio(roots[2], ambient_path)
    if (
        ambient.channels != 1
        or ambient.sample_width_bytes != 2
        or ambient.sample_rate != plan.sample_rate
    ):
        raise ValueError("ambient must be mono PCM16 at the result sample rate")
    if any(item.status == "stretch" for item in plan.items):
        detect_rubberband_backend(ffmpeg=ffmpeg, timeout_seconds=min(timeout_seconds, 30.0))
    destination.mkdir(parents=False, exist_ok=False)
    write_record_new(destination / "asymmetric-plan.json", plan)
    fit_roots = []
    for item in plan.items:
        if item.status == "stretch":
            root = destination / f"fit-{item.segment_id}"
            report = measure_planned_asymmetric_segment(
                roots[0], roots[1], plan, item.segment_id, root, ffmpeg=ffmpeg
            )
            if report.status != "candidate_fits":
                raise ValueError(f"{item.segment_id}: measured candidate does not fit")
            fit_roots.append(root)
    timeline_root = destination / "timeline"
    track = assemble_asymmetric_track(roots[0], roots[1], plan, fit_roots, timeline_root)
    intervals = [
        (p.excerpt_start_sample / track.sample_rate, p.excerpt_end_sample / track.sample_rate)
        for p in track.placements
    ]
    master = master_dub_mix(
        dub_root=timeline_root,
        dub_vocals=track.track,
        reference_root=roots[0],
        reference_vocals=reference,
        ambient_root=roots[2],
        ambient=ambient,
        destination=destination / "master",
        speech_intervals=intervals,
        constant_ambient=True,
        ffmpeg=ffmpeg,
        timeout_seconds=timeout_seconds,
    )
    if validate_request_bundle(roots[0]) != request:
        raise ValueError("request changed during diagnostic finishing")
    if (
        digest(validate_result_bundle(request, roots[1], require_complete=True))
        != plan.result_digest
    ):
        raise ValueError("result changed during diagnostic finishing")
    if describe_audio(roots[2], ambient_path) != ambient:
        raise ValueError("ambient audio changed during diagnostic finishing")
    if assess_result_qc(request, result, roots[1]) != (qc_status, qc_note):
        raise ValueError("QC evidence changed during diagnostic finishing")
    receipt = StageAFinishReceipt(
        request_digest=plan.request_digest,
        result_digest=plan.result_digest,
        plan_digest=digest(plan),
        track_digest=digest(track),
        master_digest=digest(master),
        reference=reference,
        ambient=ambient,
        output=master.output.model_copy(update={"path": f"master/{master.output.path}"}),
        qc_evidence_status=qc_status,
        qc_evidence_note=qc_note,
    )
    write_record_new(destination / "stage-a-finish.json", receipt)
    return receipt
