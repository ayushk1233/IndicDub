"""Resume fit, assembly and preview for complete results or selective retries."""

import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from maya_dub.background import (
    BackgroundMixPolicy,
    BackgroundMixReceipt,
    BackgroundVideoPreview,
    load_background_policy,
    mix_background,
    mux_background_preview,
)
from maya_dub.bundles.io import (
    describe_audio,
    describe_file,
    read_record,
    validate_request_bundle,
    validate_result_bundle,
    write_record_new,
)
from maya_dub.contracts import Contract, Identifier, Sha256, digest
from maya_dub.media import IngestRecord
from maya_dub.result_fit import (
    FitPlan,
    FittedResultTimelineTrack,
    FittedResultVideoPreview,
    ResultFitPlan,
    assemble_fitted_result_track,
    fit_mixed_segment,
    fit_result_segment,
    mux_fitted_result_preview,
    plan_mixed_fit,
    plan_result_fit,
    verify_fit_report,
)
from maya_dub.retry_worker import seal_mixed_result, validate_mixed_result
from maya_dub.timeline import MixedTimelineTrack, assemble_fitted_mixed_track
from maya_dub.timing import SpeedFitPolicy, SpeedFitReport
from maya_dub.video_preview import FittedMixedVideoPreview, mux_mixed_preview

StageName = Literal[
    "fit_plan",
    "fit_segment",
    "track",
    "preview",
    "background_mix",
    "background_preview",
]


# Recovery for both resume paths


def move_incomplete_aside(root: Path) -> Path:
    """Rename an interrupted stage output to a unique sibling directory."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    destination = root.with_name(f"{root.name}.incomplete-{stamp}")
    index = 1
    while destination.exists():
        destination = root.with_name(f"{root.name}.incomplete-{stamp}-{index}")
        index += 1
    root.rename(destination)
    return destination


def recover_incomplete(root: Path, record: str, label: str, notes: list[str]) -> bool:
    """Move a stage directory that has no manifest, and explain where it went.

    A directory that does contain its manifest is never moved: a hash mismatch
    there is tampering, not an interruption, and must stop the resume.
    """
    if not root.exists() or (root / record).is_file():
        return False
    kept = move_incomplete_aside(root)
    notes.append(f"Moved incomplete {label} output to {kept.name}; bytes were preserved.")
    return True


# Resume a complete worker result


class ResumeStage(Contract):
    """Record the outcome of one stage in a complete-result resume."""

    name: StageName
    status: Literal["created", "reused", "blocked", "skipped"]
    detail: str
    path: str | None = None


class ResultResumeReport(Contract):
    """Record which verified outputs a complete-result resume produced or reused."""

    record_type: Literal["maya_result_resume"] = "maya_result_resume"
    schema_version: Literal["1.0"] = "1.0"
    job_id: Identifier
    request_digest: Sha256
    result_digest: Sha256
    strict_slots: bool
    feasible: bool
    stages: list[ResumeStage]
    next_action: str
    notes: list[str]


def _write_report(work: Path, report: ResultResumeReport) -> None:
    path = work / "resume-result.json"
    temporary = work / ".resume-result.tmp"
    temporary.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def resume_result(
    job: Path,
    request_root: Path,
    result_root: Path,
    work: Path,
    *,
    max_speed: float,
    speaker_scope: str,
    gap_seconds: float = 0.05,
    strict_slots: bool = False,
    factor_step: float = 0.005,
    attempts: int = 20,
    policy_job: Path | None = None,
    music: Path | None = None,
    config,
) -> ResultResumeReport:
    """Create missing fit/assembly/preview stages and verify existing ones.

    Existing outputs are never overwritten. A mismatched or broken output stops the
    resume instead of being silently replaced. The function does not approve content
    or start GPU work.
    """
    request = validate_request_bundle(request_root)
    result = validate_result_bundle(request, result_root, require_complete=True)
    ingest = read_record(job / "ingest.json", IngestRecord)
    if job.name != request.job_id or ingest.source != request.source:
        raise ValueError("resume job differs from the approved request source")
    for root in (job, request_root, result_root):
        if work.resolve().is_relative_to(root.resolve()):
            raise ValueError("resume work directory must not be an input directory")
    work.mkdir(parents=True, exist_ok=True)
    stages: list[ResumeStage] = []
    recovered: list[str] = []
    request_digest = digest(request)
    result_digest = digest(result)

    plan_path = work / "fit-plan.json"
    if plan_path.exists():
        plan = read_record(plan_path, ResultFitPlan)
        if plan.request_digest != request_digest or plan.result_digest != result_digest:
            raise ValueError("existing fit plan belongs to different inputs")
        stages.append(
            ResumeStage(
                name="fit_plan",
                status="reused",
                detail="verified fit plan",
                path=str(plan_path),
            )
        )
    else:
        plan = plan_result_fit(
            request_root,
            result_root,
            max_speed,
            gap_seconds,
            strict_slots=strict_slots,
        )
        write_record_new(plan_path, plan)
        stages.append(
            ResumeStage(
                name="fit_plan",
                status="created",
                detail=f"strict={plan.strict_slots} feasible={plan.feasible}",
                path=str(plan_path),
            )
        )
    if not plan.feasible:
        unresolved = [item.segment_id for item in plan.items if item.decision == "unresolved"]
        stages.append(
            ResumeStage(
                name="fit_segment",
                status="blocked",
                detail="unresolved passages: " + ", ".join(unresolved),
            )
        )
        report = ResultResumeReport(
            job_id=request.job_id,
            request_digest=request_digest,
            result_digest=result_digest,
            strict_slots=plan.strict_slots,
            feasible=False,
            stages=stages,
            next_action="shorten_unresolved_passages",
            notes=[
                "No track was assembled because the fit plan is infeasible.",
                "Shorten reviewed wording for the named passages; do not raise the "
                "ceiling silently.",
            ],
        )
        _write_report(work, report)
        return report

    fit_roots: list[Path] = []
    for item in plan.items:
        if item.factor <= 1.0:
            continue
        root = work / "fits" / item.segment_id
        recover_incomplete(root, "speed-fit.json", f"fit {item.segment_id}", recovered)
        if root.exists():
            verify_fit_report(plan, item, root)
            stages.append(
                ResumeStage(
                    name="fit_segment",
                    status="reused",
                    detail=f"verified {item.segment_id}",
                    path=str(root),
                )
            )
        else:
            root.parent.mkdir(parents=True, exist_ok=True)
            report = fit_result_segment(
                request_root,
                result_root,
                plan,
                item.segment_id,
                SpeedFitPolicy(
                    enabled=True,
                    speaker_scope=speaker_scope,
                    maximum_factor=plan.max_speed,
                    factor_step=factor_step,
                    maximum_attempts=attempts,
                ),
                root,
            )
            if report.status != "candidate_fits":
                stages.append(
                    ResumeStage(
                        name="fit_segment",
                        status="blocked",
                        detail=f"{item.segment_id}: {report.status}",
                        path=str(root),
                    )
                )
                result_report = ResultResumeReport(
                    job_id=request.job_id,
                    request_digest=request_digest,
                    result_digest=result_digest,
                    strict_slots=plan.strict_slots,
                    feasible=False,
                    stages=stages,
                    next_action="review_failed_fit",
                    notes=["A measured fit failed; review the report before retrying."],
                )
                _write_report(work, result_report)
                return result_report
            stages.append(
                ResumeStage(
                    name="fit_segment",
                    status="created",
                    detail=(
                        f"measured {item.segment_id} at "
                        f"{report.candidates[report.selected_candidate_index].factor:.3f}x"
                    ),
                    path=str(root),
                )
            )
        fit_roots.append(root)

    track_root = work / "track"
    recover_incomplete(track_root, "timeline.json", "track", recovered)
    if track_root.exists():
        timeline = read_record(track_root / "timeline.json", FittedResultTimelineTrack)
        if (
            timeline.request_digest != request_digest
            or timeline.result_digest != result_digest
            or timeline.fit_plan_digest != digest(plan)
            or describe_audio(track_root, timeline.track.path) != timeline.track
            or describe_file(track_root, timeline.subtitles.path) != timeline.subtitles
            or describe_file(track_root, timeline.timing_report.path) != timeline.timing_report
        ):
            raise ValueError("existing track differs from its record")
        with tempfile.TemporaryDirectory(prefix="maya-resume-track-") as temp:
            rebuilt = assemble_fitted_result_track(
                request_root, result_root, plan_path, fit_roots, Path(temp) / "track"
            )
            if rebuilt != timeline:
                raise ValueError("existing track differs from a fresh assembly")
        stages.append(
            ResumeStage(
                name="track",
                status="reused",
                detail="verified track and placements",
                path=str(track_root),
            )
        )
    else:
        timeline = assemble_fitted_result_track(
            request_root, result_root, plan_path, fit_roots, track_root
        )
        stages.append(
            ResumeStage(
                name="track",
                status="created",
                detail=f"{timeline.track.sample_count} samples",
                path=str(track_root),
            )
        )

    preview_root = work / "preview"
    recover_incomplete(preview_root, "preview.json", "speech preview", recovered)
    if preview_root.exists():
        preview = read_record(preview_root / "preview.json", FittedResultVideoPreview)
        if (
            preview.request_digest != request_digest
            or preview.timeline_digest != digest(timeline)
            or preview.input_picture != ingest.preview
            or describe_file(preview_root, preview.video.path) != preview.video
            or describe_file(preview_root, preview.subtitles.path) != preview.subtitles
        ):
            raise ValueError("existing preview differs from its record")
        stages.append(
            ResumeStage(
                name="preview",
                status="reused",
                detail="verified speech-only preview",
                path=str(preview_root),
            )
        )
    else:
        mux_fitted_result_preview(
            job,
            request_root,
            result_root,
            plan_path,
            fit_roots,
            track_root,
            preview_root,
            config,
        )
        stages.append(
            ResumeStage(
                name="preview",
                status="created",
                detail="speech-only diagnostic preview",
                path=str(preview_root),
            )
        )

    next_action = "review_dub"
    if policy_job is not None:
        policy = load_background_policy(policy_job)
        if policy is None:
            stages.append(
                ResumeStage(
                    name="background_mix",
                    status="blocked",
                    detail="policy job has no background policy",
                )
            )
            next_action = "write_background_policy"
        elif (
            policy.job_id != request.job_id or policy.source_sha256 != request.source.source_sha256
        ):
            raise ValueError("background policy belongs to a different job or source")
        elif policy.music == "mute":
            stages.append(
                ResumeStage(
                    name="background_mix",
                    status="skipped",
                    detail="policy is mute",
                )
            )
        elif music is None:
            stages.append(
                ResumeStage(
                    name="background_mix",
                    status="blocked",
                    detail="policy is keep but no separated music stem was supplied",
                )
            )
            next_action = "separate_background_or_supply_music"
        else:
            mix_root = work / "mix"
            recover_incomplete(mix_root, "receipt.json", "background mix", recovered)
            music_asset = describe_file(music.parent, music.name)
            if mix_root.exists():
                receipt = read_record(mix_root / "receipt.json", BackgroundMixReceipt)
                if (
                    receipt.request_digest != request_digest
                    or receipt.speech_track.sha256 != timeline.track.sha256
                    or receipt.music_source != music_asset
                    or receipt.policy.music_gain_db != policy.gain_db
                    or receipt.policy.ducking_enabled != policy.ducking
                    or describe_audio(mix_root, receipt.mixed_audio.path) != receipt.mixed_audio
                ):
                    raise ValueError("existing background mix differs from its record")
                stages.append(
                    ResumeStage(
                        name="background_mix",
                        status="reused",
                        detail="verified background mix",
                        path=str(mix_root),
                    )
                )
            else:
                mix_background(
                    track_root,
                    timeline.track.path,
                    music,
                    mix_root,
                    BackgroundMixPolicy(
                        music_gain_db=policy.gain_db,
                        ducking_enabled=policy.ducking,
                    ),
                    config,
                    job_id=request.job_id,
                    request_digest=request_digest,
                )
                stages.append(
                    ResumeStage(
                        name="background_mix",
                        status="created",
                        detail=f"music {policy.gain_db:+.1f} dB duck={policy.ducking}",
                        path=str(mix_root),
                    )
                )
            background_root = work / "background-preview"
            recover_incomplete(background_root, "preview.json", "background preview", recovered)
            if background_root.exists():
                background = read_record(background_root / "preview.json", BackgroundVideoPreview)
                receipt = read_record(mix_root / "receipt.json", BackgroundMixReceipt)
                if (
                    background.request_digest != request_digest
                    or background.timeline_digest != digest(timeline)
                    or background.mix_receipt_sha256
                    != describe_file(mix_root, "receipt.json").sha256
                    or background.input_picture != ingest.preview
                    or describe_file(background_root, background.video.path) != background.video
                ):
                    raise ValueError("existing background preview differs from its record")
                stages.append(
                    ResumeStage(
                        name="background_preview",
                        status="reused",
                        detail="verified background preview",
                        path=str(background_root),
                    )
                )
            else:
                mux_background_preview(
                    job,
                    request_root,
                    track_root,
                    mix_root,
                    background_root,
                    config,
                )
                stages.append(
                    ResumeStage(
                        name="background_preview",
                        status="created",
                        detail="background-music diagnostic preview",
                        path=str(background_root),
                    )
                )

    report = ResultResumeReport(
        job_id=request.job_id,
        request_digest=request_digest,
        result_digest=result_digest,
        strict_slots=plan.strict_slots,
        feasible=True,
        stages=stages,
        next_action=next_action,
        notes=[
            "Existing stages are verified from bytes and reused; mismatches stop resume.",
            "A preview is diagnostic evidence, not content or listening approval.",
            "No GPU or notebook work is started.",
            *recovered,
        ],
    )
    _write_report(work, report)
    return report


# Resume a selective retry with previously verified passages


class RetryResumeStage(Contract):
    """Record the outcome of one stage in a selective retry."""

    name: Literal[
        "seal",
        "fit_plan",
        "fit_segment",
        "track",
        "preview",
    ]
    status: Literal["created", "reused", "blocked", "skipped"]
    detail: str
    path: str | None = None


class RetryResumeReport(Contract):
    """Keep selective retry progress bound to its requests and results."""

    record_type: Literal["maya_retry_resume"] = "maya_retry_resume"
    schema_version: Literal["1.0"] = "1.0"
    job_id: Identifier
    target_request_digest: Sha256
    mixed_digest: Sha256 | None
    feasible: bool
    stages: list[RetryResumeStage]
    next_action: str
    notes: list[str]


def _write_retry_report(work: Path, report: RetryResumeReport) -> None:
    path = work / "resume-retry.json"
    temporary = work / ".resume-retry.tmp"
    temporary.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def resume_retry(
    source_request: Path,
    source_result: Path,
    target_request: Path,
    retry: Path,
    work: Path,
    *,
    max_speed: float,
    speaker_scope: str,
    factor_step: float = 0.005,
    attempts: int = 20,
    job: Path | None = None,
    config=None,
) -> RetryResumeReport:
    """Seal, fit, assemble and preview a selective retry without overwriting inputs."""
    target = validate_request_bundle(target_request)
    work.mkdir(parents=True, exist_ok=True)
    stages: list[RetryResumeStage] = []
    recovered: list[str] = []
    mixed_root = work / "mixed"
    recover_incomplete(mixed_root, "manifest.json", "mixed result", recovered)
    if mixed_root.exists():
        manifest = validate_mixed_result(mixed_root)
        stages.append(
            RetryResumeStage(
                name="seal",
                status="reused",
                detail="verified mixed result",
                path=str(mixed_root),
            )
        )
    else:
        manifest = seal_mixed_result(
            source_request, source_result, target_request, retry, mixed_root
        )
        stages.append(
            RetryResumeStage(
                name="seal",
                status="created",
                detail=f"{len(manifest.segments)} mixed segments",
                path=str(mixed_root),
            )
        )
    if manifest.target_request_digest != digest(target):
        raise ValueError("mixed result targets a different request")

    plan = plan_mixed_fit(mixed_root, max_speed)
    plan_path = work / "fit-plan.json"
    if plan_path.exists():
        existing = read_record(plan_path, FitPlan)
        if existing != plan:
            raise ValueError("existing mixed fit plan differs from current inputs")
        stages.append(
            RetryResumeStage(
                name="fit_plan",
                status="reused",
                detail="verified mixed fit plan",
                path=str(plan_path),
            )
        )
    else:
        write_record_new(plan_path, plan)
        stages.append(
            RetryResumeStage(
                name="fit_plan",
                status="created",
                detail=f"{len(plan.items)} passages",
                path=str(plan_path),
            )
        )
    blocked = [item for item in plan.items if item.decision == "exceeds_policy"]
    if blocked:
        stages.append(
            RetryResumeStage(
                name="fit_segment",
                status="blocked",
                detail="exceeds policy: " + ", ".join(item.segment_id for item in blocked),
            )
        )
        report = RetryResumeReport(
            job_id=target.job_id,
            target_request_digest=digest(target),
            mixed_digest=digest(manifest),
            feasible=False,
            stages=stages,
            next_action="shorten_unresolved_passages",
            notes=[
                "No track was assembled because the mixed plan exceeds the ceiling.",
                "Shorten reviewed wording or review the speed policy.",
                *recovered,
            ],
        )
        _write_retry_report(work, report)
        return report

    fit_roots: list[Path] = []
    for item in plan.items:
        if item.decision != "speed_candidate":
            continue
        root = work / "fits" / item.segment_id
        root.parent.mkdir(parents=True, exist_ok=True)
        recover_incomplete(root, "speed-fit.json", f"fit {item.segment_id}", recovered)
        if root.exists():
            fit = read_record(root / "speed-fit.json", SpeedFitReport)
            if (
                fit.segment_id != item.segment_id
                or fit.request_digest != digest(target)
                or fit.status != "candidate_fits"
                or fit.selected_candidate_index is None
            ):
                raise ValueError(f"existing fit for {item.segment_id} differs from the plan")
            stages.append(
                RetryResumeStage(
                    name="fit_segment",
                    status="reused",
                    detail=f"verified {item.segment_id}",
                    path=str(root),
                )
            )
        else:
            fit = fit_mixed_segment(
                mixed_root,
                item.segment_id,
                SpeedFitPolicy(
                    enabled=True,
                    speaker_scope=speaker_scope,
                    maximum_factor=max_speed,
                    factor_step=factor_step,
                    maximum_attempts=attempts,
                ),
                root,
            )
            if fit.status != "candidate_fits":
                stages.append(
                    RetryResumeStage(
                        name="fit_segment",
                        status="blocked",
                        detail=f"{item.segment_id}: {fit.status}",
                        path=str(root),
                    )
                )
                report = RetryResumeReport(
                    job_id=target.job_id,
                    target_request_digest=digest(target),
                    mixed_digest=digest(manifest),
                    feasible=False,
                    stages=stages,
                    next_action="review_failed_fit",
                    notes=[
                        "A measured mixed fit failed; review the report before retrying.",
                        *recovered,
                    ],
                )
                _write_retry_report(work, report)
                return report
            stages.append(
                RetryResumeStage(
                    name="fit_segment",
                    status="created",
                    detail=f"measured {item.segment_id}",
                    path=str(root),
                )
            )
        fit_roots.append(root)

    track_root = work / "track"
    recover_incomplete(track_root, "timeline.json", "mixed track", recovered)
    if track_root.exists():
        timeline = read_record(track_root / "timeline.json", MixedTimelineTrack)
        if (
            timeline.request_digest != digest(target)
            or timeline.result_digest != digest(manifest)
            or describe_audio(track_root, timeline.track.path) != timeline.track
            or describe_file(track_root, timeline.subtitles.path) != timeline.subtitles
            or describe_file(track_root, timeline.timing_report.path) != timeline.timing_report
        ):
            raise ValueError("existing mixed track differs from its record")
        with tempfile.TemporaryDirectory(prefix="maya-retry-track-") as temp:
            rebuilt = assemble_fitted_mixed_track(mixed_root, fit_roots, Path(temp) / "track")
            if rebuilt != timeline:
                raise ValueError("existing mixed track differs from a fresh assembly")
        stages.append(
            RetryResumeStage(
                name="track",
                status="reused",
                detail="verified mixed track",
                path=str(track_root),
            )
        )
    else:
        timeline = assemble_fitted_mixed_track(mixed_root, fit_roots, track_root)
        stages.append(
            RetryResumeStage(
                name="track",
                status="created",
                detail=f"{timeline.track.sample_count} samples",
                path=str(track_root),
            )
        )

    preview_root = work / "preview"
    recover_incomplete(preview_root, "preview.json", "mixed preview", recovered)
    if job is None or config is None:
        stages.append(
            RetryResumeStage(
                name="preview",
                status="skipped",
                detail="no job/config supplied",
            )
        )
    elif preview_root.exists():
        preview = read_record(preview_root / "preview.json", FittedMixedVideoPreview)
        ingest = read_record(job / "ingest.json", IngestRecord)
        if (
            preview.request_digest != digest(target)
            or preview.timeline_digest != digest(timeline)
            or preview.mixed_manifest_digest != digest(manifest)
            or preview.input_picture != ingest.preview
            or describe_file(preview_root, preview.video.path) != preview.video
            or describe_file(preview_root, preview.subtitles.path) != preview.subtitles
        ):
            raise ValueError("existing mixed preview differs from its record")
        stages.append(
            RetryResumeStage(
                name="preview",
                status="reused",
                detail="verified fitted preview",
                path=str(preview_root),
            )
        )
    else:
        mux_mixed_preview(
            job,
            mixed_root,
            track_root,
            preview_root,
            config,
            fit_roots=fit_roots,
        )
        stages.append(
            RetryResumeStage(
                name="preview",
                status="created",
                detail="fitted diagnostic preview",
                path=str(preview_root),
            )
        )

    report = RetryResumeReport(
        job_id=target.job_id,
        target_request_digest=digest(target),
        mixed_digest=digest(manifest),
        feasible=True,
        stages=stages,
        next_action="review_dub",
        notes=[
            "Existing stages are verified from bytes and reused; mismatches stop resume.",
            "A selective retry remains a mixed attempt, not a 1.0 result.",
            "No GPU or notebook work is started.",
            *recovered,
        ],
    )
    _write_retry_report(work, report)
    return report
