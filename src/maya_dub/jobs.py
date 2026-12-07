"""Create immutable jobs and attempts, and inspect their verified stage records."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from maya_dub.bundles.io import (
    describe_audio,
    describe_file,
    read_record,
    validate_request_bundle,
    validate_result_bundle,
    write_record_new,
)
from maya_dub.contracts import (
    Contract,
    Identifier,
    JobRecord,
    ReferenceRecord,
    ReviewRecord,
    Sha256,
    SourceRecord,
    SynthesisRequest,
    SynthesisResult,
    digest,
)
from maya_dub.languages import PAIRS


class AttemptRecord(JobRecord):
    attempt_id: Identifier
    request_digest: Sha256


def create_job(root: Path, source: SourceRecord) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    directory = root / source.job_id
    directory.mkdir()  # Never overwrite an earlier source, even if its bytes match.
    write_record_new(directory / "source.json", source)
    (directory / "attempts").mkdir()
    return directory


def create_attempt(job: Path, request: SynthesisRequest) -> Path:
    # Re-parse to catch nested list/dict changes after model construction.
    request = SynthesisRequest.model_validate_json(request.model_dump_json())
    source = read_record(job / "source.json", SourceRecord)
    if source != request.source or job.name != request.job_id:
        raise ValueError("cannot change a job's immutable source identity")
    directory = job / "attempts" / request.attempt_id
    directory.mkdir()  # Refuse duplicate attempt IDs.
    write_record_new(directory / "request.json", request)
    write_record_new(
        directory / "attempt.json",
        AttemptRecord(
            schema_version="1.0",
            job_id=request.job_id,
            attempt_id=request.attempt_id,
            source_sha256=source.source_sha256,
            request_digest=digest(request),
        ),
    )
    return directory


def load_attempt_request(attempt: Path) -> SynthesisRequest:
    receipt = read_record(attempt / "attempt.json", AttemptRecord)
    request = read_record(attempt / "request.json", SynthesisRequest)
    source = read_record(attempt.parent.parent / "source.json", SourceRecord)
    if (
        receipt.request_digest != digest(request)
        or receipt.job_id != request.job_id
        or receipt.attempt_id != request.attempt_id
        or receipt.source_sha256 != source.source_sha256
        or source != request.source
        or attempt.name != request.attempt_id
        or attempt.parent.parent.name != request.job_id
    ):
        raise ValueError("stored attempt/request/source identity mismatch")
    return request


def validate_attempt_result(
    attempt: Path, returned_bundle: Path, *, require_complete: bool = True
) -> SynthesisResult:
    return validate_result_bundle(
        load_attempt_request(attempt), returned_bundle, require_complete=require_complete
    )


# Read-only stage audit for safe resumption; never writes or reruns a stage


class Stage(Contract):
    name: Literal[
        "source",
        "ingest",
        "reference",
        "transcription",
        "segmentation",
        "translation",
        "review",
        "approval",
        "request",
        "result",
    ]
    status: Literal["complete", "missing", "not_provided", "invalid"]
    detail: str
    path: str | None = None
    digest: Sha256 | None = None


class WorkflowStatus(Contract):
    record_type: Literal["maya_workflow_status"] = "maya_workflow_status"
    schema_version: Literal["1.0"] = "1.0"
    job_id: Identifier
    stages: list[Stage]
    next_action: str
    notes: list[str]


def _stage(name, status, detail, path=None, digest_value=None) -> Stage:
    return Stage(
        name=name,
        status=status,
        detail=detail,
        path=str(path) if path is not None else None,
        digest=digest_value,
    )


def inspect_job(
    job: Path,
    *,
    asr: Path | None = None,
    segmentation: Path | None = None,
    translation: Path | None = None,
    request: Path | None = None,
    result: Path | None = None,
) -> WorkflowStatus:
    """Verify every available stage against the immutable source and report the next action.

    Optional stage paths are checked when supplied. A missing path is reported as
    ``not_provided`` rather than ``missing`` so an external draft directory is not
    mistaken for corrupted work.
    """
    from maya_dub.draft_workflow import DraftSegmentation, segment_asr_draft
    from maya_dub.media import IngestRecord
    from maya_dub.review import load_snapshot
    from maya_dub.transcription import ASRDraft
    from maya_dub.translation_draft import TranslationDraft

    stages: list[Stage] = []
    try:
        source = read_record(job / "source.json", SourceRecord)
        stages.append(
            _stage(
                "source", "complete", "immutable source record", job / "source.json", digest(source)
            )
        )
    except (OSError, ValueError) as error:
        stages.append(_stage("source", "missing", f"no valid source record: {error}"))
        return WorkflowStatus(
            job_id=job.name,
            stages=stages,
            next_action="ingest",
            notes=["A job needs source.json before any other stage can be verified."],
        )

    try:
        ingest = read_record(job / "ingest.json", IngestRecord)
        if ingest.source != source:
            raise ValueError("ingest record belongs to another source")
        if describe_file(job, ingest.source_copy.path) != ingest.source_copy:
            raise ValueError("source snapshot differs from its record")
        if describe_file(job, ingest.preview.path) != ingest.preview:
            raise ValueError("preview differs from its record")
        stages.append(
            _stage("ingest", "complete", "source snapshot and preview hashed", job / "ingest.json")
        )
    except (OSError, ValueError) as error:
        stages.append(_stage("ingest", "invalid", f"ingest verification failed: {error}"))

    references = []
    for path in sorted((job / "reference").glob("ref-*.json")):
        if path.name.endswith(".log.json"):
            continue
        try:
            reference = read_record(path, ReferenceRecord)
            if reference.job_id != source.job_id or reference.source_sha256 != source.source_sha256:
                raise ValueError("reference belongs to another source")
            if describe_audio(job, reference.audio.path) != reference.audio:
                raise ValueError("reference audio differs from its record")
            references.append((path, reference, digest(reference)))
        except (OSError, ValueError) as error:
            stages.append(_stage("reference", "invalid", f"{path.name}: {error}", path))
            break
    else:
        stages.append(
            _stage(
                "reference",
                "complete" if references else "missing",
                f"{len(references)} verified reference record(s)",
            )
        )

    asr_draft = None
    if asr is None:
        stages.append(_stage("transcription", "not_provided", "no ASR draft path supplied"))
    else:
        try:
            asr_draft = read_record(asr, ASRDraft)
            if (
                asr_draft.job_id != source.job_id
                or asr_draft.source_sha256 != source.source_sha256
                or asr_draft.source_interval != source.excerpt
            ):
                raise ValueError("ASR draft belongs to another job or excerpt")
            stages.append(
                _stage(
                    "transcription",
                    "complete",
                    "ASR draft bound to this excerpt",
                    asr,
                    digest(asr_draft),
                )
            )
        except (OSError, ValueError) as error:
            stages.append(_stage("transcription", "invalid", f"ASR draft rejected: {error}", asr))

    if segmentation is None:
        stages.append(_stage("segmentation", "not_provided", "no segmentation path supplied"))
    elif asr_draft is None:
        stages.append(_stage("segmentation", "invalid", "a valid ASR draft is required"))
    else:
        try:
            record = read_record(segmentation, DraftSegmentation)
            expected = segment_asr_draft(asr_draft, record.group_sizes, record.split_sentences)
            if record != expected:
                raise ValueError("segmentation differs from the supplied ASR draft")
            stages.append(
                _stage(
                    "segmentation",
                    "complete",
                    "segments recomputed from ASR",
                    segmentation,
                    digest(record),
                )
            )
        except (OSError, ValueError) as error:
            stages.append(
                _stage("segmentation", "invalid", f"segmentation rejected: {error}", segmentation)
            )

    if translation is None:
        stages.append(_stage("translation", "not_provided", "no translation draft path supplied"))
    else:
        try:
            record = read_record(translation, TranslationDraft)
            if record.source_digest != digest(source):
                raise ValueError("translation draft belongs to another source")
            stages.append(
                _stage(
                    "translation",
                    "complete",
                    "unreviewed translation draft",
                    translation,
                    digest(record),
                )
            )
        except (OSError, ValueError) as error:
            stages.append(
                _stage("translation", "invalid", f"translation rejected: {error}", translation)
            )

    approved = None
    reviews = sorted((job / "reviews").glob("review-*/snapshot.json"))
    for snapshot_path in reviews:
        try:
            snapshot = load_snapshot(job, snapshot_path.parent)
        except (OSError, ValueError) as error:
            stages.append(
                _stage("review", "invalid", f"{snapshot_path.parent.name}: {error}", snapshot_path)
            )
            break
        approval_path = snapshot_path.parent / "review.json"
        if approval_path.exists():
            try:
                approval = read_record(approval_path, ReviewRecord)
                if approval.status != "approved":
                    raise ValueError("approval record is not approved")
                if approval.transcript_digest != digest(snapshot.inputs.transcript):
                    raise ValueError("approval transcript digest differs")
                if approval.segments_digest != digest(snapshot.inputs.segments):
                    raise ValueError("approval segment digest differs")
                if approval.translation_digest != digest(snapshot.inputs.translation):
                    raise ValueError("approval translation digest differs")
                if approval.reference_digest != digest(snapshot.inputs.reference):
                    raise ValueError("approval reference digest differs")
                approved = snapshot_path.parent
            except (OSError, ValueError) as error:
                stages.append(
                    _stage(
                        "approval",
                        "invalid",
                        f"{snapshot_path.parent.name}: {error}",
                        approval_path,
                    )
                )
                break
    else:
        stages.append(
            _stage(
                "review",
                "complete" if reviews else "missing",
                f"{len(reviews)} review revision(s)",
                job / "reviews" if reviews else None,
            )
        )
        stages.append(
            _stage(
                "approval",
                "complete" if approved else "missing",
                f"approved revision: {approved.name}" if approved else "no digest-valid approval",
                approved,
            )
        )

    request_record = None
    if request is None:
        stages.append(_stage("request", "not_provided", "no request bundle supplied"))
    else:
        try:
            request_record = validate_request_bundle(request)
            if request_record.source != source:
                raise ValueError("request belongs to another source")
            stages.append(
                _stage(
                    "request",
                    "complete",
                    "validated approved request",
                    request,
                    digest(request_record),
                )
            )
        except (OSError, ValueError) as error:
            stages.append(_stage("request", "invalid", f"request rejected: {error}", request))

    if result is None:
        stages.append(_stage("result", "not_provided", "no result bundle supplied"))
    elif request_record is None:
        stages.append(_stage("result", "invalid", "a valid request is required"))
    else:
        try:
            record = validate_result_bundle(request_record, result, require_complete=False)
            stages.append(
                _stage(
                    "result",
                    "complete",
                    f"validated result status: {record.status}",
                    result,
                    digest(record),
                )
            )
        except (OSError, ValueError) as error:
            stages.append(_stage("result", "invalid", f"result rejected: {error}", result))

    invalid = [stage.name for stage in stages if stage.status == "invalid"]
    if invalid:
        next_action = "fix_invalid_stage: " + ", ".join(invalid)
    elif request_record is not None and result is not None:
        next_action = "validate_timing_and_assemble"
    elif request_record is not None:
        next_action = "synthesize_or_import_result"
    elif approved is not None:
        next_action = "export_request"
    elif any(stage.name == "review" and stage.status == "complete" for stage in stages):
        next_action = "review_and_approve"
    elif asr_draft is None:
        next_action = "transcribe_or_provide_asr"
    else:
        next_action = "segment_or_provide_segmentation"
    notes = [
        "Read-only audit: no file was written and no model or media command ran.",
        "A complete stage means its bytes match the recorded hashes, not that content or "
        "quality is approved.",
    ]
    pair = PAIRS.get((source.source_language, "en"))
    if pair is None:
        notes.append("The source language is not in the supported-pair table.")
    elif pair.status == "candidate":
        notes.append(
            f"{pair.label} is wired for evaluation but has no reviewed sample; "
            "do not treat this attempt as production quality."
        )
    return WorkflowStatus(
        job_id=source.job_id,
        stages=stages,
        next_action=next_action,
        notes=notes,
    )
