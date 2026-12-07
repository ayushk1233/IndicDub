"""Regenerate edited passages and rebuild local or reviewed-bundle previews."""

from __future__ import annotations

import json
import math
import os
import shutil
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal, Protocol
from uuid import uuid4

from maya_dub.background import read_timeline_track
from maya_dub.bundles.io import (
    describe_audio,
    read_record,
    validate_request_bundle,
    write_record_new,
)
from maya_dub.config import AppConfig
from maya_dub.contracts import (
    Contract,
    Identifier,
    ReferenceRecord,
    ReviewInputs,
    Sha256,
    SourceRecord,
    TranslationItem,
    digest,
)
from maya_dub.draft_workflow import DraftSegmentation, text_continues
from maya_dub.local_pipeline import (
    LocalPipelineOptions,
    LocalPipelineServices,
    PipelineContext,
)
from maya_dub.media import IngestRecord
from maya_dub.result_fit import ResultFitPlan
from maya_dub.review import prepare_review
from maya_dub.rubberband import RubberbandBackend
from maya_dub.speech_activity import SpeechActivityResult, load_local_speech_activity
from maya_dub.translation_checkpoint import TranslationCheckpoint
from maya_dub.translation_draft import TranslationDraft
from maya_dub.tts_text_hygiene import strip_continuation_terminal


# Prepare a review revision for passages that exceed strict timing slots.
def prepare_strict_slot_retry(
    job: Path,
    request_root: Path,
    plan_path: Path,
) -> Path:
    """Create an unapproved review revision for passages that cannot fit.

    The page starts from the already approved request text; the reviewer shortens
    only the named passages. No synthesis or approval is performed here.
    """
    request = validate_request_bundle(request_root)
    source = read_record(job / "source.json", SourceRecord)
    if request.source != source:
        raise ValueError("request belongs to a different job source")
    plan = read_record(plan_path, ResultFitPlan)
    if not plan.strict_slots or plan.feasible:
        raise ValueError("retry preparation requires an infeasible strict-slot plan")
    if plan.request_digest != digest(request):
        raise ValueError("retry plan belongs to a different request")
    unresolved = [item for item in plan.items if item.decision == "unresolved"]
    if not unresolved:
        raise ValueError("strict plan has no unresolved passages")
    texts = {item.segment_id: item.text for item in request.translation.translations}
    issues = []
    for item in unresolved:
        slot_seconds = item.slot_samples / plan.sample_rate
        natural_seconds = item.natural_samples / plan.sample_rate
        maximum_natural = slot_seconds * plan.max_speed
        shortening = max(0.0, natural_seconds - maximum_natural)
        issues.append(
            f"Passage {item.segment_id} must fit {slot_seconds:.3f} s at the "
            f"{plan.max_speed:.3f}x ceiling; its current {natural_seconds:.3f} s spoken "
            f"text allows at most {maximum_natural:.3f} s. Shorten the English by at "
            f"least {shortening:.3f} s while keeping meaning, names and numbers. "
            f"Current text: {texts[item.segment_id]}"
        )
    inputs = ReviewInputs(
        schema_version="1.0",
        job_id=request.job_id,
        source=request.source,
        transcript=request.transcript,
        segments=request.segments,
        translation=request.translation,
        reference=request.reference,
    )
    return prepare_review(
        job,
        inputs,
        issues=issues,
        notes=[
            f"Strict-slot plan: {plan_path}",
            f"Request digest: {digest(request)}",
            "Changing segment boundaries is not a retry; keep the approved slots.",
            "This revision is unapproved and has not generated audio.",
        ],
    )


def prepare_segment_redub(
    job: Path,
    request_root: Path,
    segment_id: str,
    text: str,
    *,
    note: str | None = None,
) -> Path:
    """Create an unapproved review revision with exactly one edited passage.

    The caller still approves the revision and exports a new request; synthesis
    is a separate, explicitly authorized step.
    """
    request = validate_request_bundle(request_root)
    clean = text.strip()
    if not clean:
        raise ValueError("re-dub text must be non-empty")
    matches = [item for item in request.translation.translations if item.segment_id == segment_id]
    if len(matches) != 1:
        raise ValueError(f"segment {segment_id!r} is not in the request")
    if matches[0].text == clean:
        raise ValueError("re-dub text is identical to the current passage")

    translations = [
        TranslationItem(segment_id=item.segment_id, text=clean)
        if item.segment_id == segment_id
        else item.model_copy(deep=True)
        for item in request.translation.translations
    ]
    translation = request.translation.model_copy(
        update={
            "translations": translations,
            "method": (
                f"{request.translation.method}; single-segment re-dub edit for {segment_id}"
            ),
        }
    )
    inputs = ReviewInputs(
        schema_version="1.0",
        job_id=request.job_id,
        source=request.source,
        transcript=request.transcript,
        segments=request.segments,
        translation=translation,
        reference=request.reference,
    )
    issues = [
        f"Single-segment re-dub for {segment_id}: "
        f"{matches[0].text!r} -> {clean!r}. Generate only this passage and re-mix."
    ]
    if note:
        issues.append(note)
    return prepare_review(
        job,
        inputs,
        issues=issues,
        notes=[
            "Prepared from a previously approved request; other passages are unchanged.",
            "This revision is unapproved and has generated no audio.",
        ],
    )


class RedubFinalizeReceipt(Contract):
    """Link a rebuilt single-passage preview to its source and new attempts."""

    record_type: Literal["maya_single_segment_redub_finalization"] = (
        "maya_single_segment_redub_finalization"
    )
    schema_version: Literal["1.0"] = "1.0"
    segment_id: Identifier
    source_request_digest: Sha256
    target_request_digest: Sha256
    mixed_manifest_digest: Sha256
    master_receipt_digest: Sha256
    review_required: Literal[True] = True


def finalize_single_segment_redub(
    source_request: Path,
    source_result: Path,
    target_request: Path,
    retry: Path,
    job: Path,
    activity: SpeechActivityResult,
    destination: Path,
    *,
    vocals_wav: Path,
    ambient_wav: Path,
    derived_root: Path | None = None,
    max_speed: float = 1.18,
    backend: RubberbandBackend = "auto",
    ffmpeg: str = "ffmpeg",
    rubberband_cli: str = "rubberband",
    timeout_seconds: float = 600,
) -> RedubFinalizeReceipt:
    """Seal one returned retry and create a source-bound review mix (with Rubber Band fit).

    Approval and generation are explicit earlier steps. Infeasible placement
    stops without clipping; this function does not run a model or approve audio.
    """
    from maya_dub.mixed_slack import finalize_mixed_slack
    from maya_dub.retry_worker import plan_reuse, seal_mixed_result

    roots = [
        Path(source_request),
        Path(source_result),
        Path(target_request),
        Path(retry),
        Path(job),
    ]
    roots.extend([Path(vocals_wav).parent, Path(ambient_wav).parent])
    if derived_root is not None:
        roots.append(Path(derived_root))
    destination = Path(destination)
    if any(destination.resolve().is_relative_to(root.resolve()) for root in roots):
        raise ValueError("redub destination must be outside input roots")
    plan = plan_reuse(source_request, source_result, target_request)
    changed = [row["segment_id"] for row in plan["segments"] if row["decision"] == "regenerate"]
    if len(changed) != 1:
        raise ValueError("single-segment re-dub requires exactly one regenerated segment")
    destination.mkdir(parents=False, exist_ok=False)
    mixed = seal_mixed_result(
        source_request, source_result, target_request, retry, destination / "mixed"
    )
    master = finalize_mixed_slack(
        destination / "mixed",
        job,
        activity,
        destination / "final",
        vocals_wav=vocals_wav,
        ambient_wav=ambient_wav,
        derived_root=derived_root,
        max_speed=max_speed,
        backend=backend,
        ffmpeg=ffmpeg,
        rubberband_cli=rubberband_cli,
        timeout_seconds=timeout_seconds,
    )
    receipt = RedubFinalizeReceipt(
        segment_id=changed[0],
        source_request_digest=mixed.source_request_digest,
        target_request_digest=mixed.target_request_digest,
        mixed_manifest_digest=digest(mixed),
        master_receipt_digest=digest(master),
    )
    write_record_new(destination / "redub-finalization.json", receipt)
    return receipt


# Local preview regeneration reuses the earlier attempt's audio and stems.

_MODEL_ENV_LOCK = threading.Lock()


class TtsEngine(Protocol):
    """Engine interface for generating a single edited passage."""

    def register_voice(
        self,
        name: str,
        *,
        ref_audio: Path,
        ref_text: str,
        lang: str,
        mode: str,
    ) -> None: ...

    def generate(
        self,
        text: str,
        *,
        lang: str,
        voice: str,
        seed: int,
        normalize: bool,
    ) -> Any: ...

    def write_wav(self, audio: Any, path: Path) -> None: ...


def _engine(config: AppConfig, maya_model_dir: Path | None) -> TtsEngine:
    from maya_dub.mlx_backend import MlxTts

    return MlxTts(
        backbone_bits=config.mlx.backbone_bits,
        depth_dtype=config.mlx.depth_dtype,
        temperature=config.mlx.temperature,
        top_k=config.mlx.top_k,
        top_p=config.mlx.top_p,
        repetition_penalty=config.mlx.repetition_penalty,
        model_dir=maya_model_dir,
    )


def _copy_or_link(source: Path, target: Path, *, copy: bool) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if copy:
        shutil.copy2(source, target)
    else:
        try:
            os.link(source, target)
        except OSError:
            shutil.copy2(source, target)


def _reference_mode(job: Path, reference: ReferenceRecord) -> str:
    for record in (job / "reference").glob("*.enhancement.json"):
        try:
            data = json.loads(record.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if data.get("enhanced", {}).get("path") == reference.audio.path:
            return str(data.get("mode", "icl_spk"))
    return "icl_spk"


def redub_local_segment(
    attempt: Path,
    segment_id: str,
    text: str,
    *,
    config: AppConfig | None = None,
    engine: TtsEngine | None = None,
    mimi_dir: Path | None = None,
    voice_encoder_dir: Path | None = None,
    maya_model_dir: Path | None = None,
    output: Path | None = None,
) -> Path:
    """Run the batch re-dub path for a single passage."""
    return redub_local_segments(
        attempt,
        {segment_id: text},
        config=config,
        engine=engine,
        mimi_dir=mimi_dir,
        voice_encoder_dir=voice_encoder_dir,
        maya_model_dir=maya_model_dir,
        output=output,
    )


def redub_local_segments(
    attempt: Path,
    edits: Mapping[str, str],
    *,
    config: AppConfig | None = None,
    engine: TtsEngine | None = None,
    mimi_dir: Path | None = None,
    voice_encoder_dir: Path | None = None,
    maya_model_dir: Path | None = None,
    output: Path | None = None,
    progress: Callable[[str], None] | None = None,
) -> Path:
    """Synthesize the edited passages in source order and rebuild the preview once."""
    attempt = Path(attempt).resolve()
    if not edits or any(not isinstance(text, str) or not text.strip() for text in edits.values()):
        raise ValueError("re-dub requires at least one passage with non-empty text")
    edits = {segment_id: text.strip() for segment_id, text in edits.items()}
    config = config or AppConfig()
    status = json.loads((attempt / "status.json").read_text(encoding="utf-8"))
    if not status.get("job"):
        raise ValueError("attempt has no source job")
    job = Path(status["job"])
    ingest = read_record(job / "ingest.json", IngestRecord)
    segmentation = read_record(attempt / "segmentation.json", DraftSegmentation)
    generation = json.loads((attempt / "generation.json").read_text(encoding="utf-8"))
    report = json.loads((attempt / "translation-report.json").read_text(encoding="utf-8"))
    selection = json.loads((attempt / "reference.json").read_text(encoding="utf-8"))
    if not selection.get("reference"):
        raise ValueError("attempt has no extracted reference")
    reference = ReferenceRecord.model_validate(selection["reference"])
    mode = _reference_mode(job, reference)
    activity = load_local_speech_activity(attempt)

    segments = segmentation.segments.segments
    original_ids = [segment.segment_id for segment in segments]
    if [record["segment_id"] for record in generation] != original_ids:
        raise ValueError("saved generation does not match the source passages")
    if not edits.keys() <= set(original_ids):
        raise ValueError("a re-dub passage does not belong to this attempt")
    draft = read_record(attempt / "translation-draft.json", TranslationDraft)
    checkpoint = read_record(attempt / "translation-checkpoint.json", TranslationCheckpoint)
    if (
        checkpoint.draft_digest != digest(draft)
        or [row.segment_id for row in checkpoint.segments] != original_ids
        or [row.segment_id for row in draft.translation.translations] != original_ids
    ):
        raise ValueError("the saved transcript review does not match this attempt")

    destination = Path(output) if output is not None else attempt.parent / f"attempt-{uuid4().hex}"
    if destination.exists():
        raise FileExistsError(destination)
    destination.mkdir(parents=True)
    (destination / "generated").mkdir()
    for source in (attempt / "generated").glob("*.wav"):
        # Copy, never hardlink: the re-dub must not be able to modify the base
        # attempt's generated audio.
        _copy_or_link(source, destination / "generated" / source.name, copy=True)
    for source in (attempt / "master-input").iterdir():
        if source.is_file():
            _copy_or_link(source, destination / "master-input" / source.name, copy=True)
    for name in (
        "segmentation.json",
        "transcript.json",
        "vad.json",
        "reference.json",
        "translation-report.json",
        "prosody-join.json",
    ):
        source = attempt / name
        if source.is_file():
            shutil.copy2(source, destination / name)

    (destination / "redub-edits.json").write_text(
        json.dumps(edits, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    raw = destination / "generated"
    real_engine = engine is None
    active_engine = engine or _engine(config, maya_model_dir)
    overrides = {
        name: str(path.absolute())
        for name, path in (
            ("MAYA3_MIMI_DIR", mimi_dir),
            ("MAYA3_ECAPA_DIR", voice_encoder_dir),
        )
        if path is not None
    }
    with _MODEL_ENV_LOCK:
        previous = {name: os.environ.get(name) for name in overrides}
        try:
            os.environ.update(overrides)
            active_engine.register_voice(
                "source",
                ref_audio=job / reference.audio.path,
                ref_text=reference.transcript,
                lang=reference.language,
                mode=mode,
            )
            for index, segment in enumerate(segments):
                segment_id = segment.segment_id
                if segment_id not in edits:
                    continue
                clean = edits[segment_id]
                next_segment = segments[index + 1] if index + 1 < len(segments) else None
                continues = next_segment is not None and text_continues(
                    segmentation.source_texts[segment_id],
                    segmentation.source_texts[next_segment.segment_id],
                    next_segment.start_seconds - segment.end_seconds,
                )
                text = strip_continuation_terminal(clean, continuation=continues)
                if progress:
                    progress(f"Regenerating passage {index + 1}.")
                generated_path = raw / f"{segment_id}.wav"
                temporary_audio = raw / f".{segment_id}.redub.wav"
                active_engine.write_wav(
                    active_engine.generate(
                        text,
                        lang=report["target_language"],
                        voice="source",
                        seed=42,
                        normalize=False,
                    ),
                    temporary_audio,
                )
                os.replace(temporary_audio, generated_path)
                audio = describe_audio(raw, generated_path.name)
                asset = audio.model_dump(mode="json")
                generation[index] = {
                    "segment_id": segment_id,
                    "text": text,
                    "original_text": clean,
                    "prosody_continuation": continues,
                    "variant": "redub",
                    "audio": asset,
                    "speech_audio": asset,
                    "primary_audio": asset,
                    "measured_primary_seconds": audio.duration_seconds,
                    "measured_selected_seconds": audio.duration_seconds,
                    "attempts": [
                        {"variant": "redub", "text": text, "original_text": clean, "audio": asset}
                    ],
                    "pause_projection": {"applied": False, "reason": "passage re-dub"},
                }
        finally:
            for name, value in previous.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
    if real_engine:
        del active_engine

    (destination / "generation.json").write_text(
        json.dumps(generation, indent=2) + "\n", encoding="utf-8"
    )

    translations = [
        TranslationItem(segment_id=item.segment_id, text=edits[item.segment_id])
        if item.segment_id in edits
        else item.model_copy(deep=True)
        for item in draft.translation.translations
    ]
    translation = draft.translation.model_copy(
        update={
            "translations": translations,
            "method": f"{draft.translation.method}; local passage re-dub",
        }
    )
    new_draft = draft.model_copy(update={"translation": translation})
    write_record_new(destination / "translation-draft.json", new_draft)
    rows = [
        row.model_copy(
            update={
                "target": edits[row.segment_id],
                "predicted_seconds": None,
                "measured_seconds": None,
                "duration_error_seconds": None,
            }
        )
        if row.segment_id in edits
        else row.model_copy(deep=True)
        for row in checkpoint.segments
    ]
    new_checkpoint = checkpoint.model_copy(
        update={"segments": rows, "draft_digest": digest(new_draft)}
    )
    write_record_new(destination / "translation-checkpoint.json", new_checkpoint)

    continuity_path = attempt / "continuity-report.json"
    mix_profile = "continuity"
    keep_background = True
    if continuity_path.is_file():
        continuity = json.loads(continuity_path.read_text(encoding="utf-8"))
        profile = continuity.get("mix_profile")
        if profile in {"source_matched", "source_matched_cleaner"}:
            mix_profile = "source_matched"
        elif profile == "continuity" and "ambient_gain_db" in continuity:
            keep_background = continuity["ambient_gain_db"] is not None
    options = LocalPipelineOptions(
        video=job / ingest.source_copy.path,
        output=destination,
        source_language=report["source_language"],
        target_language=report["target_language"],
        asr_model=Path("."),
        asr_revision="local-redub",
        asr_fallback=Path("."),
        asr_fallback_revision="local-redub",
        keep_background=keep_background,
        execute_metal=True,
        allow_groq=False,
        mix_profile=mix_profile,
        background_mode="residual",
        mimi_dir=mimi_dir,
        voice_encoder_dir=voice_encoder_dir,
        maya_model_dir=maya_model_dir,
    )
    ctx = PipelineContext(options, config)
    ctx.data.update(
        job=job,
        ingest=ingest,
        segmentation=segmentation,
        activity=activity,
        generated=generation,
        reference=reference,
        reference_mode=mode,
    )
    services = LocalPipelineServices()
    if progress:
        progress("measured_fit")
    services.measured_fit(ctx)
    if progress:
        progress("master")
    services.master(ctx)
    video = Path(ctx.data["video"])
    warnings = list(ctx.warnings)
    warnings.append(f"Regenerated {len(edits)} edited passage(s) and reused the other saved takes.")
    (destination / "status.json").write_text(
        json.dumps(
            {
                "status": "review_required",
                "stage": "complete",
                "review_required": True,
                "human_approved": False,
                "job": str(job),
                "video": str(video),
                "warnings": warnings,
                "error": None,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return video


__all__ = ["TtsEngine", "redub_local_segment", "redub_local_segments"]


# Prepare a review for passages that finish before their approved slot ends


def prepare_underrun_review(
    job: Path,
    request_root: Path,
    track_root: Path,
    *,
    threshold_seconds: float = 1.0,
    target_gap_seconds: float = 0.5,
) -> Path:
    """Create an unapproved revision asking for faithful longer wording.

    Slot starts stay fixed. The issue names the measured gap and an approximate
    target word count for each short passage.
    """
    if threshold_seconds < 0 or target_gap_seconds < 0:
        raise ValueError("threshold and target gap must be non-negative")
    if target_gap_seconds >= 1.0:
        raise ValueError("target gap must stay below one second")
    request = validate_request_bundle(request_root)
    source = read_record(job / "source.json", SourceRecord)
    if request.source != source:
        raise ValueError("request belongs to a different job source")
    timeline = read_timeline_track(track_root)
    if timeline.request_digest != digest(request):
        raise ValueError("track belongs to a different request")
    placements = {row.segment_id: row for row in timeline.placements}
    texts = {row.segment_id: row.text for row in request.translation.translations}
    issues = []
    for segment in request.segments.segments:
        row = placements[segment.segment_id]
        placed = row.excerpt_end_sample - row.excerpt_start_sample
        slot = round((segment.slot_end_seconds - segment.start_seconds) * timeline.sample_rate)
        slot_seconds = slot / timeline.sample_rate
        placed_seconds = placed / timeline.sample_rate
        gap = slot_seconds - placed_seconds
        if gap <= threshold_seconds:
            continue
        words = len(texts[segment.segment_id].split())
        target_seconds = max(0.0, slot_seconds - target_gap_seconds)
        target = max(words + 1, math.ceil(words * target_seconds / placed_seconds))
        issues.append(
            f"Passage {segment.segment_id} finishes {gap:.2f} s before its "
            f"{slot_seconds:.2f} s slot ends; the rule is a gap under 1.00 s. "
            f"Expand the English faithfully from about {words} to about {target} "
            f"words, leaving roughly {target_gap_seconds:.1f} s of natural pause. "
            f"Never slow below 1x. Keep the same meaning, names and facts. "
            f"Current text: {texts[segment.segment_id]}"
        )
    if not issues:
        raise ValueError("no passage exceeds the underrun threshold")
    inputs = ReviewInputs(
        schema_version="1.0",
        job_id=request.job_id,
        source=request.source,
        transcript=request.transcript,
        segments=request.segments,
        translation=request.translation,
        reference=request.reference,
    )
    return prepare_review(
        job,
        inputs,
        issues=issues,
        notes=[
            f"Track: {track_root}",
            f"Request digest: {digest(request)}",
            "Do not change slot starts; expand wording only.",
            "Speed fitting may accelerate; it never slows below 1.0x.",
            "This revision is unapproved and has not generated audio.",
        ],
    )
