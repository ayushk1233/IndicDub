"""Installed entry point; no dependency on the repository working directory."""

import argparse
import json
import math
import os as _os
import sys
import zipfile
from pathlib import Path

import yaml

from maya_dub import __version__
from maya_dub.asymmetric_fit import (
    AsymmetricResultPlan,
    SlackAsymmetricResultPlan,
    plan_asymmetric_result,
    plan_asymmetric_result_with_slack,
)
from maya_dub.backend_identity import all_backend_capabilities, inspect_backend_capabilities
from maya_dub.background import (
    BackgroundMixPolicy,
    load_background_policy,
    mix_background,
    mux_background_preview,
    read_timeline_track,
    separate_background,
    write_background_policy,
)
from maya_dub.bundles.archive import extract_zip
from maya_dub.bundles.io import (
    describe_audio,
    read_record,
    validate_request_bundle,
    validate_result_bundle,
    write_record_new,
)
from maya_dub.candidates import compare_candidates, prepare_candidate_review
from maya_dub.config import LocalAsrConfig, diagnose, load_config
from maya_dub.contracts import (
    SCHEMAS,
    Interval,
    ReferenceRecord,
    ReviewInputs,
    SegmentsRecord,
    SynthesisRequest,
    digest,
)
from maya_dub.draft_workflow import (
    DraftSegmentation,
    SpeechInterval,
    prepare_draft_review,
    resume_draft,
    segment_asr_draft,
)
from maya_dub.dub_review import (
    approve_delivery,
    approve_dub_review,
    import_dub_feedback,
    package_delivery,
    prepare_background_dub_review,
    prepare_dub_review,
    prepare_fitted_dub_review,
)
from maya_dub.duration_model import DurationPolicy, plan_durations
from maya_dub.duration_model import collect as collect_duration_samples
from maya_dub.duration_model import write_report as write_duration_report
from maya_dub.languages import (
    SYNTHESIS_LANGUAGES,
    all_pairs,
    language_name,
    require_pair,
)
from maya_dub.media import ingest_video, inspect_media
from maya_dub.mixer import master_dub_mix
from maya_dub.pitch_candidate import VoiceMatchPolicy, match_voice
from maya_dub.placement_plan import measure_placements
from maya_dub.quality import (
    ContentObservations,
    FasterWhisperEnglishScreen,
    QualityPolicy,
    analyze_quality,
    screen_generated_speech,
)
from maya_dub.references import (
    extract_reference,
    prepare_maya_reference,
    select_composite_reference,
    select_reference,
)
from maya_dub.request_export import export_request
from maya_dub.result_fit import (
    ResultFitPlan,
    assemble_fitted_result_track,
    fit_mixed_segment,
    fit_result_segment,
    mux_fitted_result_preview,
    plan_mixed_fit,
    plan_result_fit,
)
from maya_dub.result_resume import resume_result, resume_retry
from maya_dub.retry_worker import plan_reuse, seal_mixed_result
from maya_dub.review import (
    ReviewEdits,
    ReviewSnapshot,
    apply_review_edits,
    approve_review,
    load_snapshot,
    prepare_review,
)
from maya_dub.rewrite_batch import RewriteInput
from maya_dub.segment_redub import prepare_strict_slot_retry, prepare_underrun_review
from maya_dub.source_slack_fit_plan import SourceSlackFitPlan
from maya_dub.stage_a_pipeline import (
    finalize_bound_slack_diagnostic,
    finalize_stage_a_dub,
    finish_stage_a_result,
    prepare_stage_a_job,
)
from maya_dub.subtitles import SubtitlePolicy, format_srt, review_subtitles
from maya_dub.timeline import assemble_fitted_mixed_track, assemble_mixed_track, assemble_track
from maya_dub.timing import SpeedFitPolicy, TimingAudioMap, TimingPolicy, analyze_timing
from maya_dub.timing_rewrite import (
    CondensePolicy,
    CondenseProviderAdapter,
    ExpansionPolicy,
    OpenAICompatibleProvider,
    apply_condensation,
    apply_expansion,
    load_condense_proposals,
    load_expansion_proposals,
    plan_condensation,
    plan_expansion,
)
from maya_dub.transcription import ASRDraft, FasterWhisperCPU, _verified_ingest, transcribe_ingested
from maya_dub.tts_text_hygiene import sanitize_for_tts
from maya_dub.underfill_fit import measure_source_pauses, propose_pauses
from maya_dub.video_preview import compare_preview_audio, mux_mixed_preview, mux_preview
from maya_dub.web import serve
from maya_dub.worker import run_backend_synthesis


class _FileRewriteClient:
    """Offline RewriteClient backed by precomputed rewrite JSON."""

    def __init__(self, responses_path: Path) -> None:
        raw = json.loads(responses_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and isinstance(raw.get("segments"), list):
            self._by_id = {
                row["id"]: row for row in raw["segments"] if isinstance(row, dict) and "id" in row
            }
        elif isinstance(raw, list):
            self._by_id = {}
            for entry in raw:
                if isinstance(entry, str):
                    entry = json.loads(entry)
                if isinstance(entry, dict) and isinstance(entry.get("segments"), list):
                    for row in entry["segments"]:
                        if isinstance(row, dict) and "id" in row:
                            self._by_id[row["id"]] = row
        else:
            raise ValueError("rewrite responses JSON must be an object with 'segments' or a list")

    def complete_rewrite(self, system_prompt: str, user_payload: str) -> str:
        payload = json.loads(user_payload)
        ids = [row["id"] for row in payload["segments"]]
        missing = [seg_id for seg_id in ids if seg_id not in self._by_id]
        if missing:
            raise ValueError(f"rewrite responses JSON missing segment IDs: {', '.join(missing)}")
        return json.dumps({"segments": [self._by_id[seg_id] for seg_id in ids]}, ensure_ascii=False)


def _plan_inputs(path: Path) -> ReviewInputs:
    """Load review inputs from a request bundle or an immutable review revision."""
    if path.is_file() and path.name == "request.json":
        return read_record(path, SynthesisRequest)
    if (path / "request.json").is_file():
        return read_record(path / "request.json", SynthesisRequest)
    if (path / "snapshot.json").is_file():
        snapshot = read_record(path / "snapshot.json", ReviewSnapshot)
        if snapshot.inputs_digest != digest(snapshot.inputs):
            raise ValueError("review snapshot digest/identity mismatch")
        return snapshot.inputs
    raise ValueError("path must be a request bundle or a review revision with snapshot.json")


def _verified_segmentation(job: Path, asr_path: Path, segmentation_path: Path):
    """Recheck the ASR draft and segmentation against the immutable job excerpt."""
    source, ingest = _verified_ingest(job)
    asr_draft = read_record(asr_path, ASRDraft)
    if (
        asr_draft.job_id != source.job_id
        or asr_draft.source_sha256 != source.source_sha256
        or asr_draft.source_interval != source.excerpt
        or asr_draft.audio != ingest.excerpt_audio
    ):
        raise ValueError("ASR draft does not belong to this verified source excerpt")
    segmentation = read_record(segmentation_path, DraftSegmentation)
    expected = segment_asr_draft(asr_draft, segmentation.group_sizes, segmentation.split_sentences)
    if segmentation != expected:
        # The local pipeline may merge mid-sentence continuation chunks before
        # synthesis. Accept only the deterministic merge of the same ASR draft.
        from maya_dub.draft_workflow import merge_continuation_segments

        merged, _ = merge_continuation_segments(expected)
        if segmentation != merged:
            raise ValueError("segmentation differs from the ASR draft")
    return source, segmentation


def _non_negative_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error
    if number < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return number


def _unit_float(value: str) -> float:
    try:
        number = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a number") from error
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return number


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="maya-dub", description="Reviewed Indic-to-English dubbing with Maya 2 Native."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--config", type=Path, help="explicit YAML configuration file")
    parser.add_argument(
        "--env-file",
        type=Path,
        help="load KEY=VALUE secrets from this file (default: nearest .env)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("languages", help="list supported dubbing language pairs")
    web = subparsers.add_parser("web", help="run the local review web app")
    web.add_argument("--host", default="127.0.0.1")
    web.add_argument("--port", type=int, default=8765)
    doctor = subparsers.add_parser("doctor", help="check local Python, FFmpeg, and ffprobe")
    doctor.add_argument("--json", action="store_true", help="emit machine-readable diagnostics")
    backends_cmd = subparsers.add_parser(
        "backends", help="report cuda and mlx synthesis backend capabilities"
    )
    backends_cmd.add_argument(
        "--json", action="store_true", help="emit machine-readable capabilities"
    )
    local = subparsers.add_parser(
        "dub-local", help="run a single local review-preview dubbing attempt"
    )
    local.add_argument("video", type=Path)
    local.add_argument("output", type=Path)
    local.add_argument(
        "--source-language", default="auto", help="source language code, or auto (default)"
    )
    local.add_argument("--target-language", required=True)
    local.add_argument("--asr-model", type=Path, required=True)
    local.add_argument("--asr-revision", required=True)
    local.add_argument("--asr-fallback", type=Path, required=True)
    local.add_argument("--asr-fallback-revision", required=True)
    english_asr = local.add_argument_group("English models when source detection is automatic")
    english_asr.add_argument("--english-asr-model", type=Path)
    english_asr.add_argument("--english-asr-revision")
    english_asr.add_argument("--english-asr-fallback", type=Path)
    english_asr.add_argument("--english-asr-fallback-revision")
    local.add_argument("--indic-to-english-model", type=Path)
    local.add_argument("--indic-to-english-revision")
    local.add_argument("--english-to-indic-model", type=Path)
    local.add_argument("--english-to-indic-revision")
    local.add_argument("--translation-python", type=Path)
    local.add_argument("--mimi-dir", type=Path)
    local.add_argument("--voice-encoder-dir", type=Path)
    local.add_argument("--maya-model-dir", type=Path)
    local.add_argument(
        "--allow-groq", action="store_true", help="opt in to Groq editing during this CLI run"
    )
    local.add_argument("--execute-metal", action="store_true")
    local.add_argument(
        "--groq-budget",
        type=_non_negative_int,
        default=0,
        help="maximum Groq calls for this run (0 means unlimited)",
    )
    local.add_argument(
        "--groq-retry-reserve",
        type=_non_negative_int,
        default=8,
        help="Groq calls held back for measured retries",
    )
    local.add_argument(
        "--groq-polish-share",
        type=_unit_float,
        default=0.4,
        help="fraction of the non-reserve Groq budget available to translation polish",
    )
    local.add_argument(
        "--groq-polish",
        choices=("all", "off"),
        default="all",
        help="disable translation polish so fit rewrites and retries keep the budget",
    )
    background = local.add_mutually_exclusive_group()
    background.add_argument(
        "--keep-background", dest="keep_background", action="store_true", default=True
    )
    background.add_argument("--mute-background", dest="keep_background", action="store_false")
    local.add_argument(
        "--mix-profile",
        choices=("continuity", "source_matched"),
        default="source_matched",
        help="source_matched is the accepted Hindi cleaner default; "
        "continuity is the older +6 dB/-28 dB/-16 LUFS mix",
    )
    local.add_argument(
        "--no-reference-denoise",
        dest="reference_denoise",
        action="store_false",
        default=True,
        help="do not clean the selected reference clip before voice registration",
    )
    local.add_argument(
        "--reference-method",
        choices=("speech_clean", "afftdn"),
        default="speech_clean",
        help="reference cleaning: speech_clean keeps only Demucs vocals plus a "
        "measured noise-floor gate; afftdn is the legacy spectral denoiser",
    )
    local.add_argument(
        "--reference-mode",
        choices=("auto", "icl_spk", "spk"),
        default="auto",
        help="Maya conditioning mode; auto uses the denoised-reference SNR proxy",
    )
    local.add_argument(
        "--no-prosody-merge",
        dest="prosody_merge",
        action="store_false",
        default=True,
        help="do not merge adjacent mid-sentence passages before synthesis",
    )
    local.add_argument(
        "--background-mode",
        choices=("legacy", "residual"),
        default="residual",
        help="residual preserves an untouched music+room-noise bed without ducking; "
        "legacy uses the continuity/source_matched mixer",
    )
    redub = subparsers.add_parser(
        "redub-local", help="regenerate edited passages and rebuild a local preview"
    )
    redub.add_argument("attempt", type=Path)
    redub.add_argument("segment_id", nargs="?")
    redub.add_argument("text", nargs="?")
    redub.add_argument("--edits-file", type=Path, help="JSON object mapping passages to edits")
    redub.add_argument("--output", type=Path)
    redub.add_argument("--mimi-dir", type=Path)
    redub.add_argument("--voice-encoder-dir", type=Path)
    redub.add_argument("--maya-model-dir", type=Path)
    schema = subparsers.add_parser("schema", help="print a version 1.0 JSON schema")
    status = subparsers.add_parser(
        "job-status", help="audit completed stages and name the next safe action"
    )
    status.add_argument("job", type=Path)
    status.add_argument("--asr", type=Path)
    status.add_argument("--segmentation", type=Path)
    status.add_argument("--translation", type=Path)
    status.add_argument("--request", type=Path)
    status.add_argument("--result", type=Path)
    schema.add_argument("record", choices=SCHEMAS)
    export = subparsers.add_parser(
        "export-request", help="prepare an approved local synthesis request"
    )
    export.add_argument("job", type=Path)
    export.add_argument("revision", type=Path)
    export.add_argument("gpu", type=Path)
    export.add_argument("wheel", type=Path)
    export.add_argument("destination", type=Path)
    export.add_argument(
        "--allow-unevaluated-language",
        action="store_true",
        help="export an evaluation attempt for a wired but unreviewed pair",
    )
    export.add_argument(
        "--allow-duration-risk",
        action="store_true",
        help="deprecated compatibility option; duration predictions are advisory by default",
    )
    export.add_argument(
        "--require-duration-fit",
        action="store_true",
        help="opt in to blocking export on predicted overflow",
    )
    duration = subparsers.add_parser(
        "duration-plan",
        help="predict Maya speech duration and fit risk before any GPU work",
    )
    duration.add_argument("path", type=Path, help="request bundle or review revision directory")
    duration.add_argument("--max-speed", type=float, default=1.5)
    duration.add_argument("--max-gap", type=float, default=1.0)
    duration.add_argument("--target-gap", type=float, default=0.5)
    duration.add_argument("--report", type=Path)
    measured = subparsers.add_parser(
        "duration-compare", help="compare duration priors with validated generated WAVs"
    )
    measured.add_argument("request_bundle", type=Path)
    measured.add_argument("result_bundle", type=Path)
    measured.add_argument("--report", type=Path)
    calibrate = subparsers.add_parser(
        "duration-calibrate",
        help="measure predictor error and one-call fit over verified artifacts",
    )
    calibrate.add_argument("root", type=Path)
    calibrate.add_argument("--max-speed", type=float, default=1.5)
    calibrate.add_argument("--max-gap", type=float, default=1.0)
    calibrate.add_argument("--target-gap", type=float, default=0.5)
    calibrate.add_argument("--report", type=Path)
    request = subparsers.add_parser("validate-request", help="validate an unpacked request bundle")
    request.add_argument("bundle", type=Path)
    result = subparsers.add_parser(
        "validate-result", help="validate returned files against a request"
    )
    result.add_argument("request_bundle", type=Path)
    result.add_argument("result_bundle", type=Path)
    result.add_argument("--allow-partial", action="store_true", help="inspect partial results only")
    unpack = subparsers.add_parser("bundle-unpack", help="safely extract ZIP to a new directory")
    unpack.add_argument("archive", type=Path)
    unpack.add_argument("destination", type=Path)
    inspect = subparsers.add_parser("inspect", help="inspect a local video without creating a job")
    inspect.add_argument("video", type=Path)
    ingest = subparsers.add_parser(
        "ingest", help="snapshot a local source and prepare a review excerpt"
    )
    ingest.add_argument("video", type=Path)
    ingest.add_argument(
        "--language",
        required=True,
        help="source language code; check `maya-dub languages` for supported pairs",
    )
    ingest.add_argument(
        "--speaker-count",
        type=int,
        required=True,
        help="declared count; listening review still required",
    )
    ingest.add_argument(
        "--start", type=float, required=True, help="original-media start in seconds"
    )
    ingest.add_argument("--end", type=float, required=True, help="original-media end in seconds")
    ingest.add_argument(
        "--allow-unevaluated-language",
        action="store_true",
        help="create an evaluation job for a wired but unreviewed pair",
    )
    ingest.add_argument(
        "--background-music",
        choices=["keep", "mute"],
        help="record whether to keep or mute background music; omit for speech-only",
    )
    background_policy = subparsers.add_parser(
        "background-policy", help="record a job's keep-or-mute music choice"
    )
    background_policy.add_argument("job", type=Path)
    background_policy.add_argument("--music", choices=["keep", "mute"], required=True)
    background_policy.add_argument("--gain-db", type=float, default=0.0)
    background_policy.add_argument("--duck", dest="ducking", action="store_true")
    background_policy.add_argument("--replace", action="store_true")
    separate = subparsers.add_parser(
        "separate-background", help="separate approved background music with Demucs"
    )
    separate.add_argument("job", type=Path)
    separate.add_argument("destination", type=Path)
    separate.add_argument("--model", default="htdemucs")
    separate.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    reference = subparsers.add_parser(
        "reference-extract", help="cut a candidate reference for review"
    )
    reference.add_argument("job", type=Path)
    reference.add_argument("--start", type=float, required=True)
    reference.add_argument("--end", type=float, required=True)
    reference.add_argument("--transcript-file", type=Path, required=True)
    reference_select = subparsers.add_parser(
        "reference-select", help="rank transcript passages and extract a reference for review"
    )
    reference_select.add_argument("job", type=Path)
    reference_select.add_argument("--transcript", type=Path, required=True)
    reference_select.add_argument("--output", type=Path, required=True)
    ref_24k = subparsers.add_parser(
        "reference-prepare-24k",
        help="extract and normalize a 24 kHz mono -1.0 dBTP reference for Maya",
    )
    ref_24k.add_argument("job", type=Path)
    ref_24k.add_argument("--start", type=float, required=True)
    ref_24k.add_argument("--end", type=float, required=True)
    ref_24k.add_argument("--transcript-file", type=Path, required=True)
    ref_24k.add_argument("--source-audio", type=Path)
    ref_24k.add_argument("--sample-format", choices=["pcm_s16le", "pcm_s24le"], default="pcm_s16le")
    ref_24k.add_argument("--target-peak-dbtp", type=float, default=-1.0)
    ref_24k.add_argument("--no-trim-silence", action="store_true")
    ref_composite = subparsers.add_parser(
        "reference-composite",
        help="score candidate voiced windows by SNR, ASR agreement, and prosody stability",
    )
    ref_composite.add_argument("vocals_wav", type=Path)
    ref_composite.add_argument("--ambient-wav", type=Path)
    ref_composite.add_argument("--asr-json", type=Path, required=True)
    ref_composite.add_argument("--output-wav", type=Path)
    ref_composite.add_argument("--output", type=Path)
    ref_composite.add_argument("--min-snr-db", type=float, default=6.0)
    ref_composite.add_argument("--trusted-threshold", type=float, default=0.70)
    sanitize_cmd = subparsers.add_parser(
        "sanitize-text",
        help="prepare text for TTS by stripping stage directions and expanding parentheticals",
    )
    sanitize_cmd.add_argument("--text")
    sanitize_cmd.add_argument("--input-file", type=Path)
    sanitize_cmd.add_argument("--expand-parentheticals", action="store_true")
    asr = subparsers.add_parser("transcribe-cpu", help="transcribe a job with a local CPU model")
    asr.add_argument("job", type=Path)
    asr.add_argument("--model-dir", type=Path, required=True)
    asr.add_argument("--model-id", required=True)
    asr.add_argument("--model-revision", required=True)
    asr.add_argument("--language", required=True)
    asr.add_argument("--compute-type", choices=["int8", "float32"], default="int8")
    asr.add_argument("--cpu-threads", type=int, default=0)
    asr.add_argument("--output", type=Path, required=True)
    segmentation = subparsers.add_parser("segment-draft", help="create provisional ASR segments")
    segmentation.add_argument("asr_draft", type=Path)
    segmentation.add_argument("--output", type=Path, required=True)
    segmentation.add_argument(
        "--group-sizes",
        nargs="+",
        type=int,
        help="explicit counts of adjacent ASR chunks per provisional passage",
    )
    segmentation.add_argument(
        "--split-sentences",
        action="store_true",
        help="split chunks at punctuation, pauses or a 12-second cap (unreviewed)",
    )
    translate = subparsers.add_parser(
        "translate-cpu", help="translate provisional segments locally"
    )
    translate.add_argument("job", type=Path)
    translate.add_argument("asr_draft", type=Path)
    translate.add_argument("segmentation", type=Path)
    translate.add_argument("--model-dir", type=Path, required=True)
    translate.add_argument("--model-id", required=True)
    translate.add_argument("--model-revision", required=True)
    translate.add_argument("--output", type=Path, required=True)
    indic_translate = subparsers.add_parser(
        "translate-indic-cpu", help="translate provisional segments with local IndicTrans2"
    )
    indic_translate.add_argument("job", type=Path)
    indic_translate.add_argument("asr_draft", type=Path)
    indic_translate.add_argument("segmentation", type=Path)
    indic_translate.add_argument("--model-dir", type=Path, required=True)
    indic_translate.add_argument("--model-id", required=True)
    indic_translate.add_argument("--model-revision", required=True)
    indic_translate.add_argument("--target-language", default="en")
    indic_translate.add_argument("--pivot-model-dir", type=Path)
    indic_translate.add_argument("--pivot-model-id")
    indic_translate.add_argument("--pivot-model-revision")
    indic_translate.add_argument("--output", type=Path, required=True)
    auto_translate = subparsers.add_parser(
        "translate-auto-cpu",
        help="translate through an edited English pivot with fit-aware shortening",
    )
    auto_translate.add_argument("job", type=Path)
    auto_translate.add_argument("asr_draft", type=Path)
    auto_translate.add_argument("segmentation", type=Path)
    auto_translate.add_argument("--model-dir", type=Path)
    auto_translate.add_argument("--model-id")
    auto_translate.add_argument("--model-revision")
    auto_translate.add_argument("--pivot-model-dir", type=Path)
    auto_translate.add_argument("--pivot-model-id")
    auto_translate.add_argument("--pivot-model-revision")
    auto_translate.add_argument("--target-language", required=True)
    auto_translate.add_argument("--editor-url")
    auto_translate.add_argument("--editor-model")
    auto_translate.add_argument("--glossary", type=Path)
    auto_translate.add_argument(
        "--term",
        action="append",
        default=[],
        metavar="SOURCE=ENGLISH=TARGET",
        help="add a pre-run glossary term (repeatable)",
    )
    auto_translate.add_argument(
        "--review-only", action="store_true", help="disable the live rewrite call"
    )
    auto_translate.add_argument(
        "--editor-call-limit",
        type=_non_negative_int,
        default=0,
        help="stop editor requests after this many successful calls (0 means unlimited)",
    )
    auto_translate.add_argument(
        "--pause-for-review",
        type=Path,
        help="write the unreviewed draft and an editable checkpoint, then stop",
    )
    auto_translate.add_argument("--allow-flagged", action="store_true")
    auto_translate.add_argument("--report", type=Path, required=True)
    auto_translate.add_argument("--output", type=Path, required=True)
    checkpoint_apply = subparsers.add_parser(
        "translation-checkpoint-apply",
        help="apply edited target text from a review checkpoint without re-running MT",
    )
    checkpoint_apply.add_argument("draft", type=Path)
    checkpoint_apply.add_argument("checkpoint", type=Path)
    checkpoint_apply.add_argument("--output", type=Path, required=True)
    fidelity_checkpoint = subparsers.add_parser(
        "fidelity-checkpoint", help="prepare a review checkpoint from primary/compact proposals"
    )
    fidelity_checkpoint.add_argument("draft", type=Path)
    fidelity_checkpoint.add_argument("rewrite_report", type=Path)
    fidelity_checkpoint.add_argument("--output", type=Path, required=True)
    resume_draft_parser = subparsers.add_parser(
        "resume-draft", help="resume transcription, segmentation, translation and review"
    )
    resume_draft_parser.add_argument("job", type=Path)
    resume_draft_parser.add_argument("work", type=Path)
    resume_draft_parser.add_argument("--reference", type=Path)
    resume_draft_parser.add_argument("--asr-model-dir", type=Path)
    resume_draft_parser.add_argument("--asr-model-id")
    resume_draft_parser.add_argument("--asr-model-revision")
    resume_draft_parser.add_argument(
        "--asr-compute-type", choices=["int8", "float32"], default="int8"
    )
    resume_draft_parser.add_argument("--asr-cpu-threads", type=int, default=0)
    resume_draft_parser.add_argument("--translation-model-dir", type=Path)
    resume_draft_parser.add_argument(
        "--translation-model-id", default="ai4bharat/indictrans2-indic-en-dist-200M"
    )
    resume_draft_parser.add_argument("--translation-model-revision")
    resume_draft_parser.add_argument("--no-split-sentences", action="store_true")
    speech_translate = subparsers.add_parser(
        "translate-speech-cpu", help="draft English from local source audio"
    )
    speech_translate.add_argument("job", type=Path)
    speech_translate.add_argument("asr_draft", type=Path)
    speech_translate.add_argument("segmentation", type=Path)
    speech_translate.add_argument("--model-dir", type=Path, required=True)
    speech_translate.add_argument("--model-id", required=True)
    speech_translate.add_argument("--model-revision", required=True)
    speech_translate.add_argument("--language", required=True)
    speech_translate.add_argument("--compute-type", choices=["int8", "float32"], default="int8")
    speech_translate.add_argument("--cpu-threads", type=int, default=0)
    speech_translate.add_argument("--output", type=Path, required=True)
    draft_review = subparsers.add_parser(
        "draft-review-prepare", help="review unapproved text drafts"
    )
    draft_review.add_argument("job", type=Path)
    draft_review.add_argument("asr_draft", type=Path)
    draft_review.add_argument("segmentation", type=Path)
    draft_review.add_argument("translation_draft", type=Path)
    draft_review.add_argument("reference", type=Path)
    prepare = subparsers.add_parser("review-prepare", help="create a local input-review revision")
    prepare.add_argument("job", type=Path)
    prepare.add_argument("inputs", type=Path)
    prepare.add_argument("--issue", action="append", default=[])
    prepare.add_argument("--note", action="append", default=[])
    underrun = subparsers.add_parser(
        "underrun-review-prepare",
        help="prepare a longer-wording review for passages that finish early",
    )
    underrun.add_argument("job", type=Path)
    underrun.add_argument("request_bundle", type=Path)
    underrun.add_argument("track", type=Path)
    underrun.add_argument("--threshold", type=float, default=1.0)
    underrun.add_argument("--target-gap", type=float, default=0.5)
    expand = subparsers.add_parser(
        "timing-expand",
        help="grow underfilled English lines through an LLM or a proposals file",
    )
    expand.add_argument("job", type=Path)
    expand.add_argument("revision", type=Path)
    expand.add_argument("--proposals", type=Path)
    expand.add_argument("--base-url")
    expand.add_argument("--model")
    expand.add_argument("--api-key-env", default="MAYA_LLM_API_KEY")
    expand.add_argument("--allow-external-llm", action="store_true")
    expand.add_argument("--words-per-second", type=float, default=2.38)
    expand.add_argument(
        "--duration-model",
        choices=("maya-prior", "words-per-second"),
        default="maya-prior",
        help="duration model for the word target; Maya's per-language prior is calibrated",
    )
    expand.add_argument("--threshold", type=float, default=1.0)
    expand.add_argument("--target-gap", type=float, default=0.5)
    expand.add_argument("--report", type=Path)
    condense = subparsers.add_parser(
        "timing-condense",
        help="shorten passages predicted too long through an LLM or a proposals file",
    )
    condense.add_argument("job", type=Path)
    condense.add_argument("revision", type=Path)
    condense.add_argument("--proposals", type=Path)
    condense.add_argument("--base-url")
    condense.add_argument("--model")
    condense.add_argument("--api-key-env", default="MAYA_LLM_API_KEY")
    condense.add_argument("--allow-external-llm", action="store_true")
    condense.add_argument("--max-speed", type=float, default=1.5)
    condense.add_argument("--max-gap", type=float, default=1.0)
    condense.add_argument("--target-gap", type=float, default=0.5)
    condense.add_argument("--maximum-extra", type=float, default=0.1)
    condense.add_argument("--minimum-fraction", type=float, default=0.7)
    condense.add_argument("--report", type=Path)
    strict_retry = subparsers.add_parser(
        "strict-slot-retry-prepare",
        help="prepare a duration-aware review for unresolved strict passages",
    )
    strict_retry.add_argument("job", type=Path)
    strict_retry.add_argument("request_bundle", type=Path)
    strict_retry.add_argument("plan", type=Path)
    edits = subparsers.add_parser(
        "review-import", help="import corrections as a new review revision"
    )
    edits.add_argument("job", type=Path)
    edits.add_argument("revision", type=Path)
    edits.add_argument("corrections", type=Path)
    redub = subparsers.add_parser(
        "redub-segment-prepare",
        help="prepare a one-passage re-dub revision without re-running ASR or MT",
    )
    redub.add_argument("job", type=Path)
    redub.add_argument("request_bundle", type=Path)
    redub.add_argument("segment_id")
    redub.add_argument("--text", required=True)
    redub.add_argument("--note")
    approval = subparsers.add_parser("review-approve", help="record explicit human input approval")
    approval.add_argument("job", type=Path)
    approval.add_argument("revision", type=Path)
    approval.add_argument("--reviewer", required=True)
    approval.add_argument("--digest", required=True, help="digest of the reviewed input revision")
    approval.add_argument("--note", action="append", default=[])
    timing = subparsers.add_parser(
        "timing-check", help="measure verified audio against reviewed slots"
    )
    timing.add_argument(
        "inputs", type=Path, help="ReviewInputs JSON; diagnostic, not synthesis approval"
    )
    timing.add_argument("audio_map", type=Path, help="content-bound TimingAudioMap JSON")
    timing.add_argument("audio_root", type=Path)
    timing.add_argument(
        "--report", type=Path, required=True, help="new report path; never overwritten"
    )
    timing.add_argument("--gap-review-threshold", type=float, default=0.5)
    track = subparsers.add_parser(
        "assemble-track", help="build a complete timeline PCM/SRT intermediate"
    )
    track.add_argument("request_bundle", type=Path)
    track.add_argument("result_bundle", type=Path)
    track.add_argument("destination", type=Path, help="new output directory")
    review_dub = subparsers.add_parser(
        "dub-review-prepare", help="create a local dubbed-video review page"
    )
    review_dub.add_argument("job", type=Path)
    review_dub.add_argument("request_bundle", type=Path)
    review_dub.add_argument("result_bundle", type=Path)
    review_dub.add_argument("track", type=Path)
    review_dub.add_argument("preview", type=Path)
    review_dub.add_argument("destination", type=Path)
    review_dub.add_argument("--plan", type=Path)
    review_dub.add_argument("--fit", action="append", type=Path, default=[])
    background_review = subparsers.add_parser(
        "background-review-prepare",
        help="create a review page for a dub mixed with a music bed",
    )
    background_review.add_argument("job", type=Path)
    background_review.add_argument("request_bundle", type=Path)
    background_review.add_argument("result_bundle", type=Path)
    background_review.add_argument("track", type=Path)
    background_review.add_argument("mix", type=Path)
    background_review.add_argument("preview", type=Path)
    background_review.add_argument("destination", type=Path)
    background_review.add_argument("--plan", type=Path)
    background_review.add_argument("--fit", action="append", type=Path, default=[])
    fitted_review = subparsers.add_parser(
        "fitted-review-prepare", help="create a review page for a fitted mixed preview"
    )
    fitted_review.add_argument("job", type=Path)
    fitted_review.add_argument("mixed_bundle", type=Path)
    fitted_review.add_argument("track", type=Path)
    fitted_review.add_argument("preview", type=Path)
    fitted_review.add_argument("destination", type=Path)
    fitted_review.add_argument("--fit", action="append", type=Path, required=True)
    dub_approve = subparsers.add_parser(
        "dub-review-approve", help="record explicit approval of a reviewed dub"
    )
    dub_approve.add_argument("package", type=Path)
    dub_approve.add_argument("--reviewer", required=True)
    dub_approve.add_argument("--digest", required=True)
    dub_approve.add_argument("--note", action="append", default=[])
    feedback = subparsers.add_parser(
        "dub-review-import", help="save feedback tied to a local dub review"
    )
    feedback.add_argument("package", type=Path)
    feedback.add_argument("feedback", type=Path)
    feedback.add_argument("destination", type=Path)
    comparison = subparsers.add_parser(
        "compare-preview-audio", help="measure decoded preview against the lossless track"
    )
    comparison.add_argument("track", type=Path)
    comparison.add_argument("preview", type=Path)
    comparison.add_argument("--report", required=True, type=Path)
    placement_report = subparsers.add_parser(
        "placement-report", help="measure placed speech and actual PCM gaps"
    )
    placement_report.add_argument("track", type=Path)
    placement_report.add_argument("--report", required=True, type=Path)
    source_pause = subparsers.add_parser(
        "source-pause-report", help="measure source quiet after approved slots"
    )
    source_pause.add_argument("job", type=Path)
    source_pause.add_argument("request_bundle", type=Path)
    source_pause.add_argument("--threshold-dbfs", type=float, default=-40.0)
    source_pause.add_argument("--report", required=True, type=Path)
    pause_proposal = subparsers.add_parser(
        "pause-proposal", help="propose source-pause budgets for human review"
    )
    pause_proposal.add_argument("job", type=Path)
    pause_proposal.add_argument("mixed_bundle", type=Path)
    pause_proposal.add_argument("--max-borrow-seconds", required=True, type=float)
    pause_proposal.add_argument("--threshold-dbfs", type=float, default=-40.0)
    pause_proposal.add_argument("--report", required=True, type=Path)
    format_subtitles = subparsers.add_parser(
        "format-srt", help="wrap and split SRT cues without dropping words"
    )
    format_subtitles.add_argument("srt", type=Path)
    format_subtitles.add_argument("destination", type=Path)
    format_subtitles.add_argument("--max-line-chars", type=int, default=56)
    format_subtitles.add_argument("--max-lines", type=int, default=2)
    format_subtitles.add_argument(
        "--min-cue-duration", type=float, default=1.0, help="flag split cues shorter than this"
    )
    format_subtitles.add_argument(
        "--no-split-sentences", dest="split_sentences", action="store_false"
    )
    format_subtitles.add_argument("--report", type=Path)
    delivery = subparsers.add_parser(
        "package-delivery", help="package speech-only and with-background dub files"
    )
    delivery.add_argument("job", type=Path)
    delivery.add_argument("request_bundle", type=Path)
    delivery.add_argument("speech_preview", type=Path)
    delivery.add_argument("destination", type=Path)
    delivery.add_argument("--background-preview", type=Path)
    delivery.add_argument("--subtitles", type=Path)
    delivery_approve = subparsers.add_parser(
        "delivery-approve", help="record explicit approval of a packaged delivery"
    )
    delivery_approve.add_argument("delivery", type=Path)
    delivery_approve.add_argument("--reviewer", required=True)
    delivery_approve.add_argument("--digest", required=True)
    delivery_approve.add_argument("--note", action="append", default=[])
    voice_match = subparsers.add_parser(
        "voice-match", help="match a finished track to a reference pitch and loudness"
    )
    voice_match.add_argument("track", type=Path)
    voice_match.add_argument("reference", type=Path)
    voice_match.add_argument("destination", type=Path)
    voice_match.add_argument("--peak-ceiling-dbfs", type=float, default=-1.0)
    voice_match.add_argument("--max-shift-semitones", type=float, default=3.0)
    subtitle_check = subparsers.add_parser(
        "subtitle-check", help="check SRT structure, timing, reading speed and text"
    )
    subtitle_check.add_argument("srt", type=Path)
    subtitle_check.add_argument("--request", type=Path)
    subtitle_check.add_argument("--report", type=Path, required=True)
    subtitle_check.add_argument("--max-cps", type=float, default=20.0)
    subtitle_check.add_argument("--max-line-chars", type=int, default=42)
    subtitle_check.add_argument("--max-lines", type=int, default=2)
    subtitle_check.add_argument("--media-duration", type=float)
    quality = subparsers.add_parser(
        "quality-check", help="screen audio and optional content observations"
    )
    quality.add_argument("request_bundle", type=Path)
    quality.add_argument("result_bundle", type=Path)
    quality.add_argument("--observations", type=Path)
    quality.add_argument("--report", required=True, type=Path)
    quality.add_argument("--silence-threshold-dbfs", type=float, default=-40.0)
    quality.add_argument("--minimum-peak-dbfs", type=float, default=-40.0)
    quality.add_argument("--minimum-duration", type=float, default=0.05)
    quality.add_argument("--word-error-review-threshold", type=float, default=0.0)
    screen = subparsers.add_parser(
        "screen-generated", help="transcribe generated English WAVs for a word screen"
    )
    screen.add_argument("request_bundle", type=Path)
    screen.add_argument("result_bundle", type=Path)
    screen.add_argument("--model-dir", type=Path, required=True)
    screen.add_argument("--model-id", required=True)
    screen.add_argument("--model-revision", required=True)
    screen.add_argument("--compute-type", choices=["int8", "float32"], default="int8")
    screen.add_argument("--cpu-threads", type=int, default=0)
    screen.add_argument("--output", type=Path, required=True)
    mix_bg = subparsers.add_parser(
        "mix-background", help="mix a separated music stem under a speech track"
    )
    mix_bg.add_argument("request_bundle", type=Path)
    mix_bg.add_argument("track", type=Path)
    mix_bg.add_argument("music", type=Path)
    mix_bg.add_argument("destination", type=Path)
    mix_bg.add_argument("--music-gain-db", type=float, default=None)
    mix_duck = mix_bg.add_mutually_exclusive_group()
    mix_duck.add_argument("--duck", dest="ducking", action="store_true")
    mix_duck.add_argument("--no-duck", dest="ducking", action="store_false")
    mix_bg.set_defaults(ducking=None)
    mix_bg.add_argument("--policy", type=Path, help="job directory with a keep policy")
    mix_bg.add_argument("--duck-threshold", type=float, default=0.05)
    mix_bg.add_argument("--duck-ratio", type=float, default=4.0)
    mix_bg.add_argument("--attack-ms", type=int, default=20)
    mix_bg.add_argument("--release-ms", type=int, default=400)
    mux_bg = subparsers.add_parser(
        "mux-background-preview", help="mux a verified background mix onto the picture"
    )
    mux_bg.add_argument("job", type=Path)
    mux_bg.add_argument("request_bundle", type=Path)
    mux_bg.add_argument("track", type=Path)
    mux_bg.add_argument("mix", type=Path)
    mux_bg.add_argument("destination", type=Path)
    video = subparsers.add_parser("mux-preview", help="create a diagnostic dubbed excerpt MP4")
    video.add_argument("job", type=Path)
    video.add_argument("request_bundle", type=Path)
    video.add_argument("result_bundle", type=Path)
    video.add_argument("track", type=Path)
    video.add_argument("destination", type=Path)
    reuse = subparsers.add_parser(
        "reuse-plan", help="identify verified audio eligible for reviewed reuse"
    )
    reuse.add_argument("source_request", type=Path)
    reuse.add_argument("source_result", type=Path)
    reuse.add_argument("target_request", type=Path)
    candidates = subparsers.add_parser(
        "compare-candidates", help="compare verified passage durations"
    )
    candidates.add_argument("segment_id")
    candidates.add_argument(
        "--bundle",
        nargs=2,
        action="append",
        type=Path,
        required=True,
        metavar=("REQUEST", "RESULT"),
    )
    candidates.add_argument("--report", type=Path, required=True)
    candidate_review = subparsers.add_parser(
        "candidate-review-prepare", help="prepare an offline candidate listening page"
    )
    candidate_review.add_argument("segment_id")
    candidate_review.add_argument(
        "--bundle",
        nargs=2,
        action="append",
        type=Path,
        required=True,
        metavar=("REQUEST", "RESULT"),
    )
    candidate_review.add_argument("destination", type=Path)
    seal_mixed = subparsers.add_parser(
        "seal-mixed-result", help="seal a validated selective retry into a mixed package"
    )
    seal_mixed.add_argument("source_request", type=Path)
    seal_mixed.add_argument("source_result", type=Path)
    seal_mixed.add_argument("target_request", type=Path)
    seal_mixed.add_argument("retry", type=Path)
    seal_mixed.add_argument("destination", type=Path)
    resume_retry_parser = subparsers.add_parser(
        "resume-retry", help="seal, fit, assemble and preview a selective retry"
    )
    resume_retry_parser.add_argument("job", type=Path)
    resume_retry_parser.add_argument("source_request", type=Path)
    resume_retry_parser.add_argument("source_result", type=Path)
    resume_retry_parser.add_argument("target_request", type=Path)
    resume_retry_parser.add_argument("retry", type=Path)
    resume_retry_parser.add_argument("work", type=Path)
    resume_retry_parser.add_argument("--max-speed", type=float, required=True)
    resume_retry_parser.add_argument("--speaker-scope", required=True)
    resume_retry_parser.add_argument("--step", type=float, default=0.005)
    resume_retry_parser.add_argument("--attempts", type=int, default=20)
    mixed_track = subparsers.add_parser(
        "assemble-mixed-track", help="assemble a verified mixed-attempt diagnostic track"
    )
    mixed_track.add_argument("mixed_bundle", type=Path)
    mixed_track.add_argument("destination", type=Path)
    fitted_track = subparsers.add_parser(
        "assemble-fitted-track", help="assemble measured mixed-result speed candidates"
    )
    fitted_track.add_argument("mixed_bundle", type=Path)
    fitted_track.add_argument("destination", type=Path)
    fitted_track.add_argument("--fit", action="append", type=Path, required=True)
    mixed_video = subparsers.add_parser(
        "mux-mixed-preview", help="create a mixed-attempt diagnostic video"
    )
    mixed_video.add_argument("job", type=Path)
    mixed_video.add_argument("mixed_bundle", type=Path)
    mixed_video.add_argument("track", type=Path)
    mixed_video.add_argument("destination", type=Path)
    fitted_video = subparsers.add_parser(
        "mux-fitted-preview", help="create a verified fitted mixed-attempt preview"
    )
    fitted_video.add_argument("job", type=Path)
    fitted_video.add_argument("mixed_bundle", type=Path)
    fitted_video.add_argument("track", type=Path)
    fitted_video.add_argument("destination", type=Path)
    fitted_video.add_argument("--fit", action="append", type=Path, required=True)
    fit_plan = subparsers.add_parser("fit-plan", help="plan per-passage fit for a mixed result")
    fit_plan.add_argument("mixed_bundle", type=Path)
    fit_plan.add_argument("--max-speed", type=float, required=True)
    fit = subparsers.add_parser(
        "fit-mixed-segment", help="measure speed candidates for a reviewed passage"
    )
    fit.add_argument("mixed_bundle", type=Path)
    fit.add_argument("segment_id")
    fit.add_argument("destination", type=Path)
    fit.add_argument("--speaker-scope", required=True)
    fit.add_argument("--max-speed", type=float, required=True)
    fit.add_argument("--step", type=float, default=0.01)
    fit.add_argument("--attempts", type=int, default=8)
    fit.add_argument("--headroom-samples", type=int, default=0)
    fit_result_plan = subparsers.add_parser(
        "fit-result-plan", help="plan bounded speed plus no-overlap placement for a result"
    )
    fit_result_plan.add_argument("request_bundle", type=Path)
    fit_result_plan.add_argument("result_bundle", type=Path)
    fit_result_plan.add_argument("--max-speed", type=float, required=True)
    fit_result_plan.add_argument("--gap-seconds", type=float, default=0.05)
    fit_result_plan.add_argument(
        "--strict-slots",
        action="store_true",
        help="require every passage to start and finish inside its own approved slot",
    )
    fit_result_plan.add_argument("--report", type=Path, required=True)
    fit_result_seg_parser = subparsers.add_parser(
        "fit-result-segment", help="measure one planned passage from a natural result"
    )
    fit_result_seg_parser.add_argument("request_bundle", type=Path)
    fit_result_seg_parser.add_argument("result_bundle", type=Path)
    fit_result_seg_parser.add_argument("plan", type=Path)
    fit_result_seg_parser.add_argument("segment_id")
    fit_result_seg_parser.add_argument("destination", type=Path)
    fit_result_seg_parser.add_argument("--speaker-scope", required=True)
    fit_result_seg_parser.add_argument("--step", type=float, default=0.005)
    fit_result_seg_parser.add_argument("--attempts", type=int, default=20)
    fit_result_seg_parser.add_argument("--headroom-samples", type=int, default=0)
    resume_result_parser = subparsers.add_parser(
        "resume-result",
        help="resume fit, assembly and preview from verified stages",
    )
    resume_result_parser.add_argument("job", type=Path)
    resume_result_parser.add_argument("request_bundle", type=Path)
    resume_result_parser.add_argument("result_bundle", type=Path)
    resume_result_parser.add_argument("work", type=Path)
    resume_result_parser.add_argument("--max-speed", type=float, required=True)
    resume_result_parser.add_argument("--speaker-scope", required=True)
    resume_result_parser.add_argument("--gap-seconds", type=float, default=0.05)
    resume_result_parser.add_argument("--strict-slots", action="store_true")
    resume_result_parser.add_argument("--step", type=float, default=0.005)
    resume_result_parser.add_argument("--attempts", type=int, default=20)
    resume_result_parser.add_argument("--policy", type=Path)
    resume_result_parser.add_argument("--music", type=Path)
    assemble_fitted_result = subparsers.add_parser(
        "assemble-fitted-result-track",
        help="place measured fitted passages sequentially without overlap",
    )
    assemble_fitted_result.add_argument("request_bundle", type=Path)
    assemble_fitted_result.add_argument("result_bundle", type=Path)
    assemble_fitted_result.add_argument("plan", type=Path)
    assemble_fitted_result.add_argument("destination", type=Path)
    assemble_fitted_result.add_argument("--fit", action="append", type=Path, required=True)
    mux_fitted_result = subparsers.add_parser(
        "mux-fitted-result-preview", help="mux a verified fitted natural-result track"
    )
    mux_fitted_result.add_argument("job", type=Path)
    mux_fitted_result.add_argument("request_bundle", type=Path)
    mux_fitted_result.add_argument("result_bundle", type=Path)
    mux_fitted_result.add_argument("plan", type=Path)
    mux_fitted_result.add_argument("track", type=Path)
    mux_fitted_result.add_argument("destination", type=Path)
    mux_fitted_result.add_argument("--fit", action="append", type=Path, required=True)
    asym_plan = subparsers.add_parser(
        "asymmetric-fit-plan",
        help="plan asymmetric natural-speed or acceleration-only fitting for a result",
    )
    asym_plan.add_argument("request_bundle", type=Path)
    asym_plan.add_argument("result_bundle", type=Path)
    asym_plan.add_argument("--output", type=Path, required=True)
    asym_plan.add_argument(
        "--slack-json",
        type=Path,
        help=(
            "JSON object with optional allow_slack_borrowing (boolean) and "
            "vad_onset_offsets_s (segment-to-seconds map); offsets are caller supplied"
        ),
    )
    finish = subparsers.add_parser(
        "stage-a-finish-result",
        help="CPU diagnostic fit, assembly, and master of a returned synthesis result",
        description=(
            "Finish a returned synthesis result as a CPU diagnostic. "
            "Quality is not evaluated and the output requires review; this command "
            "does not run VAD, rewriting, or synthesis."
        ),
    )
    finish.add_argument("request_bundle", type=Path)
    finish.add_argument("result_bundle", type=Path)
    finish.add_argument("destination", type=Path)
    finish.add_argument("--ambient-root", type=Path, required=True)
    finish.add_argument("--ambient-path", required=True)
    stage_a_prepare = subparsers.add_parser(
        "stage-a-prepare",
        help="run Stage A CPU preparation (VAD coverage, breath groups, reference, rewrites)",
    )
    stage_a_prepare.add_argument("job", type=Path)
    stage_a_prepare.add_argument("destination", type=Path)
    stage_a_prepare.add_argument("--segments", type=Path, required=True)
    stage_a_prepare.add_argument("--vad-json", type=Path, required=True)
    stage_a_prepare.add_argument("--rewrite-inputs-json", type=Path, required=True)
    stage_a_prepare.add_argument("--rewrite-responses-json", type=Path, required=True)
    stage_a_prepare.add_argument("--vocals-wav", type=Path)
    stage_a_prepare.add_argument("--ambient-wav", type=Path)
    stage_a_prepare.add_argument("--strict-vad-coverage", action="store_true")
    stage_a_prepare.add_argument("--no-expand-parentheticals", action="store_true")
    fidelity_groq = subparsers.add_parser(
        "fidelity-groq-draft",
        help="create review-only source-bound Groq rewrite and duration estimates",
    )
    fidelity_groq.add_argument("job", type=Path)
    fidelity_groq.add_argument("asr_draft", type=Path)
    fidelity_groq.add_argument("segmentation", type=Path)
    fidelity_groq.add_argument("translation_draft", type=Path)
    fidelity_groq.add_argument("activity_json", type=Path)
    fidelity_groq.add_argument("output", type=Path)
    fidelity_groq.add_argument("--model", required=True)
    fidelity_groq.add_argument(
        "--allow-external-groq",
        action="store_true",
        help="allow source and draft text to be sent to Groq",
    )
    stage_a_finalize = subparsers.add_parser(
        "stage-a-finalize",
        help="run Stage A CPU finalization (QC inspect, Rubber Band fit, track, master mix)",
    )
    stage_a_finalize.add_argument("request_bundle", type=Path)
    stage_a_finalize.add_argument("result_bundle", type=Path)
    stage_a_finalize.add_argument("destination", type=Path)
    stage_a_finalize.add_argument("--vocals-wav", type=Path)
    stage_a_finalize.add_argument("--ambient-wav", type=Path)
    stage_a_finalize.add_argument("--slack-json", type=Path)
    stage_a_finalize.add_argument("--qc-report", type=Path)
    stage_a_finalize.add_argument("--denoise-noise-floor-db", type=float)
    stage_a_finalize.add_argument("--pitch-f0-json", type=Path)
    stage_a_finalize.add_argument(
        "--rubberband-backend",
        choices=["auto", "ffmpeg", "cli", "pyrubberband"],
        default="auto",
    )
    stage_a_bound = subparsers.add_parser(
        "stage-a-finalize-bound-slack",
        help="assemble original result audio using source-bound VAD (review-only diagnostic)",
    )
    stage_a_bound.add_argument("request_bundle", type=Path)
    stage_a_bound.add_argument("result_bundle", type=Path)
    stage_a_bound.add_argument("job", type=Path)
    stage_a_bound.add_argument("activity_json", type=Path)
    stage_a_bound.add_argument("destination", type=Path)
    stage_a_bound.add_argument("--vocals-wav", type=Path)
    stage_a_bound.add_argument("--ambient-wav", type=Path)
    stage_a_bound.add_argument("--derived-vad-root", type=Path)
    stage_a_bound.add_argument(
        "--pitch-f0-json",
        type=Path,
        help="optional reviewed segment-to-F0 observations for pitch candidates",
    )
    stage_a_bound.add_argument(
        "--pitch-backend", choices=["auto", "ffmpeg", "cli", "pyrubberband"], default="cli"
    )
    stage_a_bound.add_argument(
        "--fit-plan", type=Path, help="previously created asymmetric plan for measured fits"
    )
    stage_a_bound.add_argument(
        "--fit-root",
        type=Path,
        action="append",
        default=[],
        help="directory containing a measured fit receipt; repeat for each planned stretch",
    )
    mixed_slack = subparsers.add_parser(
        "mixed-slack-finalize",
        help="assemble and master mixed retry audio against source VAD for review",
    )
    mixed_slack.add_argument("mixed", type=Path)
    mixed_slack.add_argument("job", type=Path)
    mixed_slack.add_argument("activity_json", type=Path)
    mixed_slack.add_argument("destination", type=Path)
    mixed_slack.add_argument("--vocals-wav", type=Path, required=True)
    mixed_slack.add_argument("--ambient-wav", type=Path, required=True)
    mixed_slack.add_argument("--derived-vad-root", type=Path)
    mixed_slack.add_argument("--max-speed", type=float, default=1.18)
    mixed_slack.add_argument(
        "--rubberband-backend", choices=["auto", "ffmpeg", "cli", "pyrubberband"], default="auto"
    )
    redub_final = subparsers.add_parser(
        "redub-finalize", help="seal and master one returned selective retry for review"
    )
    redub_final.add_argument("source_request", type=Path)
    redub_final.add_argument("source_result", type=Path)
    redub_final.add_argument("target_request", type=Path)
    redub_final.add_argument("retry", type=Path)
    redub_final.add_argument("job", type=Path)
    redub_final.add_argument("activity_json", type=Path)
    redub_final.add_argument("destination", type=Path)
    redub_final.add_argument("--vocals-wav", type=Path, required=True)
    redub_final.add_argument("--ambient-wav", type=Path, required=True)
    redub_final.add_argument("--derived-vad-root", type=Path)
    redub_final.add_argument("--max-speed", type=float, default=1.18)
    redub_final.add_argument(
        "--rubberband-backend", choices=["auto", "ffmpeg", "cli", "pyrubberband"], default="auto"
    )
    stage_a_measure = subparsers.add_parser(
        "stage-a-measure-source-slack",
        help="plan and measure source-bound slack candidates on CPU for review",
    )
    stage_a_measure.add_argument("request_bundle", type=Path)
    stage_a_measure.add_argument("result_bundle", type=Path)
    stage_a_measure.add_argument("job", type=Path)
    stage_a_measure.add_argument("activity_json", type=Path)
    stage_a_measure.add_argument("destination", type=Path)
    stage_a_measure.add_argument("--derived-vad-root", type=Path)
    stage_a_measure.add_argument(
        "--rubberband-backend", choices=["auto", "ffmpeg", "cli", "pyrubberband"], default="auto"
    )
    derived_vad = subparsers.add_parser(
        "stage-a-prepare-vad-audio",
        help="prepare ingest-bound 16 kHz mono audio without running VAD",
    )
    derived_vad.add_argument("job", type=Path)
    derived_vad.add_argument("destination", type=Path)
    master_mix = subparsers.add_parser(
        "master-mix",
        help="apply vocal EQ matching, ambient ducking, and -16 LUFS two-pass loudnorm",
    )
    master_mix.add_argument("--dub-root", type=Path, required=True)
    master_mix.add_argument("--dub-path", required=True)
    master_mix.add_argument("--reference-root", type=Path, required=True)
    master_mix.add_argument("--reference-path", required=True)
    master_mix.add_argument("--ambient-root", type=Path, required=True)
    master_mix.add_argument("--ambient-path", required=True)
    master_mix.add_argument("--intervals-json", type=Path, required=True)
    master_mix.add_argument("destination", type=Path)
    master_mix.add_argument("--duck-db", type=float, default=-5.0)
    master_mix.add_argument("--attack-ms", type=float, default=40.0)
    master_mix.add_argument("--release-ms", type=float, default=250.0)
    master_mix.add_argument("--target-i", type=float, default=-16.0)
    master_mix.add_argument("--target-tp", type=float, default=-1.0)
    master_mix.add_argument("--denoise-noise-floor-db", type=float, default=None)
    ecapa_cal = subparsers.add_parser(
        "ecapa-calibrate",
        help="calibrate ECAPA speaker verification threshold from labeled JSON samples",
    )
    ecapa_cal.add_argument("input_json", type=Path)
    ecapa_cal.add_argument("--max-false-accept-rate", type=float, default=0.05)
    ecapa_cal.add_argument("--min-speakers", type=int, default=2)
    ecapa_cal.add_argument("--output", type=Path)
    ecapa_table = subparsers.add_parser(
        "ecapa-floor-table",
        help="build a direction-scoped speaker floor table from evaluated calibration reports",
    )
    ecapa_table.add_argument("reports", nargs="+", type=Path)
    ecapa_table.add_argument("--output", type=Path, required=True)
    t_route = subparsers.add_parser(
        "translation-route",
        help="inspect direct 3-way translation routing (indic-indic, indic-en, en-indic)",
    )
    t_route.add_argument("src_lang")
    t_route.add_argument("tgt_lang")
    stage_a_synth = subparsers.add_parser(
        "stage-a-synthesize",
        help="run or dry-run Stage A synthesis with an explicit cuda or mlx backend",
    )
    stage_a_synth.add_argument("request_bundle", type=Path)
    stage_a_synth.add_argument("destination", type=Path)
    stage_a_synth.add_argument("--backend", choices=["cuda", "mlx"], required=True)
    stage_a_synth.add_argument("--execute", action="store_true")
    stage_a_synth.add_argument("--compact-texts", type=Path)
    stage_a_synth.add_argument("--dump-raw-tts", action="store_true")
    args = parser.parse_args(argv)
    env_file = getattr(args, "env_file", None)
    if env_file is not None:
        from maya_dub.config import load_env_file

        load_env_file(env_file)
    try:
        config = load_config(args.config)
        if args.command == "dub-local":
            from maya_dub.local_pipeline import LocalPipelineOptions, run_local_pipeline

            english_models = {
                field: getattr(args, "english_" + field) for field in LocalAsrConfig.model_fields
            }
            options = LocalPipelineOptions(
                video=args.video,
                output=args.output,
                source_language=args.source_language,
                target_language=args.target_language,
                asr_model=args.asr_model,
                asr_revision=args.asr_revision,
                asr_fallback=args.asr_fallback,
                asr_fallback_revision=args.asr_fallback_revision,
                english_asr=(
                    LocalAsrConfig.model_validate(english_models)
                    if any(value is not None for value in english_models.values())
                    else None
                ),
                indic_to_english_model=args.indic_to_english_model,
                indic_to_english_revision=args.indic_to_english_revision,
                english_to_indic_model=args.english_to_indic_model,
                english_to_indic_revision=args.english_to_indic_revision,
                translation_python=args.translation_python,
                mimi_dir=args.mimi_dir,
                voice_encoder_dir=args.voice_encoder_dir,
                maya_model_dir=args.maya_model_dir,
                keep_background=args.keep_background,
                execute_metal=args.execute_metal,
                allow_groq=args.allow_groq,
                groq_budget=args.groq_budget,
                groq_retry_reserve=args.groq_retry_reserve,
                groq_polish_share=args.groq_polish_share,
                groq_polish=args.groq_polish,
                mix_profile=args.mix_profile,
                reference_denoise=args.reference_denoise,
                reference_method=args.reference_method,
                reference_mode=args.reference_mode,
                prosody_merge=args.prosody_merge,
                background_mode=args.background_mode,
            )
            video = run_local_pipeline(
                options, config, progress=lambda stage: print(stage, flush=True)
            )
            print(json.dumps({"status": "review_required", "video": str(video)}))
            return 0
        if args.command == "redub-local":
            from maya_dub.segment_redub import redub_local_segments

            if args.edits_file is not None:
                if args.segment_id is not None or args.text is not None:
                    raise ValueError("use an edits file or a single passage and its wording")
                edits = json.loads(args.edits_file.read_text(encoding="utf-8"))
                if not isinstance(edits, dict):
                    raise ValueError("the edits file must map passage IDs to wording")
            elif args.segment_id is not None and args.text is not None:
                edits = {args.segment_id: args.text}
            else:
                raise ValueError("provide an edits file or a passage ID and its wording")
            video = redub_local_segments(
                args.attempt,
                edits,
                config=config,
                mimi_dir=args.mimi_dir,
                voice_encoder_dir=args.voice_encoder_dir,
                maya_model_dir=args.maya_model_dir,
                output=args.output,
                progress=lambda stage: print(stage, flush=True),
            )
            print(json.dumps({"status": "review_required", "video": str(video)}))
            return 0
        if args.command == "transcribe-cpu":
            if args.output.exists() or args.output.is_symlink():
                raise FileExistsError("ASR output already exists")
            if args.output.resolve().is_relative_to(args.model_dir.resolve()):
                raise ValueError("ASR output must not modify the model")
            recognizer = FasterWhisperCPU(
                args.model_dir,
                args.model_id,
                args.model_revision,
                args.language,
                compute_type=args.compute_type,
                cpu_threads=args.cpu_threads,
            )
            draft = transcribe_ingested(args.job, recognizer)
            write_record_new(args.output, draft)
            print(draft.model_dump_json(indent=2))
            return 0
        if args.command == "segment-draft":
            draft = read_record(args.asr_draft, ASRDraft)
            segments = segment_asr_draft(draft, args.group_sizes, args.split_sentences)
            write_record_new(args.output, segments)
            print(segments.model_dump_json(indent=2))
            return 0
        if args.command == "resume-draft":
            from maya_dub.contracts import SourceRecord

            job_source = read_record(args.job / "source.json", SourceRecord)

            def asr_factory():
                if not (args.asr_model_dir and args.asr_model_id and args.asr_model_revision):
                    raise ValueError(
                        "ASR model directory, id and revision are required to create a transcript"
                    )
                return FasterWhisperCPU(
                    args.asr_model_dir,
                    args.asr_model_id,
                    args.asr_model_revision,
                    job_source.source_language,
                    compute_type=args.asr_compute_type,
                    cpu_threads=args.asr_cpu_threads,
                )

            def translator_factory():
                if not (args.translation_model_dir and args.translation_model_revision):
                    raise ValueError(
                        "translation model directory and revision are required to create a draft"
                    )
                from maya_dub.translation_draft import LocalIndicTransTranslator

                return LocalIndicTransTranslator(
                    args.translation_model_dir,
                    args.translation_model_revision,
                    model_id=args.translation_model_id,
                    source_language=job_source.source_language,
                )

            report = resume_draft(
                args.job,
                args.work,
                recognizer_factory=asr_factory,
                translator_factory=translator_factory,
                reference_path=args.reference,
                split_sentences=not args.no_split_sentences,
            )
            print(report.model_dump_json(indent=2))
            return 0
        if args.command == "translate-speech-cpu":
            from maya_dub.translation_draft import (
                FasterWhisperSpeechTranslator,
                translate_asr_speech,
            )

            if args.output.exists() or args.output.is_symlink():
                raise FileExistsError("translation output already exists")
            if args.output.resolve().is_relative_to(args.model_dir.resolve()):
                raise ValueError("translation output must not modify the model")
            translator = FasterWhisperSpeechTranslator(
                args.model_dir,
                args.model_id,
                args.model_revision,
                args.language,
                compute_type=args.compute_type,
                cpu_threads=args.cpu_threads,
            )
            result = translate_asr_speech(
                args.job,
                read_record(args.asr_draft, ASRDraft),
                read_record(args.segmentation, DraftSegmentation),
                translator,
            )
            write_record_new(args.output, result)
            print(result.model_dump_json(indent=2))
            return 0
        if args.command == "translate-indic-cpu":
            if args.output.exists() or args.output.is_symlink():
                raise FileExistsError("translation output already exists")
            if args.output.resolve().is_relative_to(args.model_dir.resolve()):
                raise ValueError("translation output must not modify the model")
            if args.pivot_model_dir is not None and args.output.resolve().is_relative_to(
                args.pivot_model_dir.resolve()
            ):
                raise ValueError("translation output must not modify the pivot model")
            from maya_dub.translation_draft import (
                LocalIndicTransTranslator,
                PivotTranslator,
                translate_segments,
            )

            source, ingest = _verified_ingest(args.job)
            asr_draft = read_record(args.asr_draft, ASRDraft)
            if (
                asr_draft.job_id != source.job_id
                or asr_draft.source_sha256 != source.source_sha256
                or asr_draft.source_interval != source.excerpt
                or asr_draft.audio != ingest.excerpt_audio
            ):
                raise ValueError("ASR draft does not belong to this verified source excerpt")
            segmentation = read_record(args.segmentation, DraftSegmentation)
            if segmentation != segment_asr_draft(
                asr_draft, segmentation.group_sizes, segmentation.split_sentences
            ):
                raise ValueError("segmentation differs from the ASR draft")
            first = LocalIndicTransTranslator(
                args.model_dir,
                args.model_revision,
                model_id=args.model_id,
                source_language=source.source_language,
                target_language="en",
            )
            if args.target_language != "en":
                if not (args.pivot_model_dir and args.pivot_model_id and args.pivot_model_revision):
                    raise ValueError(
                        "non-English target requires --pivot-model-dir, "
                        "--pivot-model-id and --pivot-model-revision"
                    )
                second = LocalIndicTransTranslator(
                    args.pivot_model_dir,
                    args.pivot_model_revision,
                    model_id=args.pivot_model_id,
                    source_language="en",
                    target_language=args.target_language,
                )
                translator = PivotTranslator(first, second)
            else:
                translator = first
            draft = translate_segments(
                source,
                segmentation.transcript,
                segmentation.segments,
                segmentation.source_texts,
                translator,
            )
            write_record_new(args.output, draft)
            print(draft.model_dump_json(indent=2))
            return 0
        if args.command == "translate-auto-cpu":
            from maya_dub.auto_translate import (
                AutoTranslatePolicy,
                Glossary,
                GlossaryTerm,
                PassageInput,
                build_provenance,
                build_translation_draft,
                translate_passages,
            )
            from maya_dub.groq_rewrite import CallLimitedEditor, OpenAITranslationPolisher
            from maya_dub.languages import supports_synthesis
            from maya_dub.translation_draft import LocalIndicTransTranslator

            if args.output.exists() or args.output.is_symlink():
                raise FileExistsError("translation output already exists")
            if args.report.exists() or args.report.is_symlink():
                raise FileExistsError("translation report already exists")
            if not supports_synthesis(args.target_language):
                raise ValueError(f"Maya cannot synthesize target {args.target_language!r}")
            for model_dir in (args.model_dir, args.pivot_model_dir):
                if model_dir is not None and (
                    args.output.resolve().is_relative_to(model_dir.resolve())
                    or args.report.resolve().is_relative_to(model_dir.resolve())
                ):
                    raise ValueError("translation output must not modify a model directory")
            source, segmentation = _verified_segmentation(
                args.job, args.asr_draft, args.segmentation
            )
            translation = config.translation
            source_model_id = args.model_id or translation.indic_to_english_model
            target_model_id = args.pivot_model_id or translation.english_to_indic_model
            source_adapter = None
            source_info = None
            if source.source_language != "en":
                if not (args.model_dir and args.model_revision):
                    raise ValueError(
                        "--model-dir and --model-revision are required for a non-English source"
                    )
                source_adapter = LocalIndicTransTranslator(
                    args.model_dir,
                    args.model_revision,
                    model_id=source_model_id,
                    source_language=source.source_language,
                    target_language="en",
                )
                source_info = source_adapter.provenance()
            target_adapter = None
            target_info = None
            if args.target_language != "en":
                if not (args.pivot_model_dir and args.pivot_model_revision):
                    raise ValueError(
                        "--pivot-model-dir and --pivot-model-revision "
                        "are required for a non-English target"
                    )
                target_adapter = LocalIndicTransTranslator(
                    args.pivot_model_dir,
                    args.pivot_model_revision,
                    model_id=target_model_id,
                    source_language="en",
                    target_language=args.target_language,
                )
                target_info = target_adapter.provenance()
            editor = None
            rewrite = config.rewrite
            if not (args.review_only or rewrite.review_only):
                base_url = args.editor_url or rewrite.base_url
                model = args.editor_model or rewrite.model
                api_key = _os.environ.get(rewrite.api_key_env)
                if args.editor_url or api_key:
                    editor = OpenAITranslationPolisher(
                        OpenAICompatibleProvider(
                            base_url,
                            model,
                            api_key=api_key,
                            allow_external=True,
                        )
                    )
                else:
                    print(
                        f"{rewrite.api_key_env} is not set; continuing review-only. "
                        "Set it to run the live rewrite."
                    )
            if editor is not None and args.editor_call_limit:
                editor = CallLimitedEditor(editor, args.editor_call_limit)
            glossary = read_record(args.glossary, Glossary) if args.glossary else Glossary()
            extra_terms = []
            for raw in args.term:
                parts = [part.strip() for part in raw.split("=")]
                if len(parts) != 3 or not all(parts):
                    raise ValueError("--term must be SOURCE=ENGLISH=TARGET")
                extra_terms.append(
                    GlossaryTerm(
                        source_terms=[parts[0]],
                        english=parts[1],
                        target=parts[2],
                    )
                )
            if extra_terms:
                glossary = Glossary(terms=[*glossary.terms, *extra_terms])
            passages = [
                PassageInput(
                    segment_id=segment.segment_id,
                    source_text=segmentation.source_texts[segment.segment_id],
                    slot_seconds=segment.slot_end_seconds - segment.start_seconds,
                )
                for segment in segmentation.segments.segments
            ]
            report = translate_passages(
                passages,
                source.source_language,
                args.target_language,
                source_adapter,
                target_adapter,
                editor=editor,
                glossary=glossary,
                policy=AutoTranslatePolicy(
                    duration=DurationPolicy(
                        min_speed=translation.min_speed,
                        max_speed=translation.max_speed,
                        max_gap_seconds=1.0,
                    ),
                    **(
                        {"maximum_shorten_attempts": 0, "maximum_expand_attempts": 0}
                        if args.editor_call_limit
                        else {}
                    ),
                ),
            )
            write_record_new(args.report, report)
            if isinstance(editor, CallLimitedEditor):
                (args.report.parent / "translation-editor-usage.json").write_text(
                    json.dumps(
                        {"calls": editor.calls, "limit": editor.limit},
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
            if args.pause_for_review is not None:
                from maya_dub.translation_checkpoint import (
                    build_translation_checkpoint,
                )

                if args.pause_for_review.exists() or args.pause_for_review.is_symlink():
                    raise FileExistsError("review checkpoint already exists")
                provenance = build_provenance(
                    source.source_language,
                    args.target_language,
                    source_info,
                    target_info,
                    editor_method=editor.method() if editor is not None else None,
                )
                draft = build_translation_draft(
                    report,
                    source,
                    segmentation.transcript,
                    segmentation.segments,
                    provenance,
                    allow_flagged=True,
                )
                write_record_new(args.output, draft)
                flagged = {
                    item.segment_id: list(item.notes) for item in report.passages if item.flagged
                }
                checkpoint = build_translation_checkpoint(draft, flagged, report=report)
                write_record_new(args.pause_for_review, checkpoint)
                print(
                    f"Paused for review: edit {args.pause_for_review} then run "
                    "translation-checkpoint-apply; no synthesis request was built."
                )
                return 0
            if report.flagged and not args.allow_flagged:
                raise ValueError(
                    f"{report.flagged} passage(s) are flagged in {args.report}; "
                    "correct them or pass --allow-flagged before synthesis"
                )
            provenance = build_provenance(
                source.source_language,
                args.target_language,
                source_info,
                target_info,
                editor_method=editor.method() if editor is not None else None,
            )
            draft = build_translation_draft(
                report,
                source,
                segmentation.transcript,
                segmentation.segments,
                provenance,
                allow_flagged=args.allow_flagged,
            )
            write_record_new(args.output, draft)
            print(draft.model_dump_json(indent=2))
            return 0
        if args.command == "fidelity-checkpoint":
            from maya_dub.translation_checkpoint import checkpoint_from_fidelity_report
            from maya_dub.translation_draft import TranslationDraft

            draft = read_record(args.draft, TranslationDraft)
            payload = json.loads(args.rewrite_report.read_text(encoding="utf-8"))
            checkpoint = checkpoint_from_fidelity_report(draft, payload)
            write_record_new(args.output, checkpoint)
            print(checkpoint.model_dump_json(indent=2))
            return 0
        if args.command == "translation-checkpoint-apply":
            from maya_dub.translation_checkpoint import (
                TranslationCheckpoint,
                apply_translation_checkpoint,
            )
            from maya_dub.translation_draft import TranslationDraft

            if args.output.exists() or args.output.is_symlink():
                raise FileExistsError("edited draft output already exists")
            draft = read_record(args.draft, TranslationDraft)
            checkpoint = read_record(args.checkpoint, TranslationCheckpoint)
            edited = apply_translation_checkpoint(draft, checkpoint, args.output)
            print(edited.model_dump_json(indent=2))
            return 0
        if args.command == "translate-cpu":
            if args.output.exists() or args.output.is_symlink():
                raise FileExistsError("translation output already exists")
            from maya_dub.translation_draft import LocalNLLBTranslator, translate_segments

            if args.output.resolve().is_relative_to(args.model_dir.resolve()):
                raise ValueError("translation output must not modify the model")
            source, ingest = _verified_ingest(args.job)
            asr_draft = read_record(args.asr_draft, ASRDraft)
            if (
                asr_draft.job_id != source.job_id
                or asr_draft.source_sha256 != source.source_sha256
                or asr_draft.source_interval != source.excerpt
                or asr_draft.audio != ingest.excerpt_audio
            ):
                raise ValueError("ASR draft does not belong to this verified source excerpt")
            segmentation = read_record(args.segmentation, DraftSegmentation)
            if segmentation != segment_asr_draft(
                asr_draft, segmentation.group_sizes, segmentation.split_sentences
            ):
                raise ValueError("segmentation differs from the ASR draft")
            translator = LocalNLLBTranslator(
                args.model_dir,
                args.model_revision,
                model_id=args.model_id,
                source_language=source.source_language,
            )
            result = translate_segments(
                source,
                segmentation.transcript,
                segmentation.segments,
                segmentation.source_texts,
                translator,
            )
            if _verified_ingest(args.job) != (source, ingest):
                raise ValueError("source changed during translation")
            write_record_new(args.output, result)
            print(result.model_dump_json(indent=2))
            return 0
        if args.command == "draft-review-prepare":
            from maya_dub.translation_draft import TranslationDraft

            revision = prepare_draft_review(
                args.job,
                read_record(args.asr_draft, ASRDraft),
                read_record(args.segmentation, DraftSegmentation),
                read_record(args.translation_draft, TranslationDraft),
                read_record(args.reference, ReferenceRecord),
            )
            snapshot = load_snapshot(args.job, revision)
            print(
                json.dumps(
                    {
                        "review_page": str(revision / "review.html"),
                        "revision_dir": str(revision),
                        "inputs_digest": snapshot.inputs_digest,
                    }
                )
            )
            return 0
        if args.command == "assemble-fitted-track":
            track = assemble_fitted_mixed_track(args.mixed_bundle, args.fit, args.destination)
            print(track.model_dump_json(indent=2))
            return 0
        if args.command == "fit-plan":
            print(plan_mixed_fit(args.mixed_bundle, args.max_speed).model_dump_json(indent=2))
            return 0
        if args.command == "fit-mixed-segment":
            policy = SpeedFitPolicy(
                enabled=True,
                speaker_scope=args.speaker_scope,
                maximum_factor=args.max_speed,
                factor_step=args.step,
                maximum_attempts=args.attempts,
                headroom_samples=args.headroom_samples,
            )
            report = fit_mixed_segment(args.mixed_bundle, args.segment_id, policy, args.destination)
            print(report.model_dump_json(indent=2))
            return 0 if report.status != "needs_review" else 3
        if args.command == "fit-result-plan":
            plan = plan_result_fit(
                args.request_bundle,
                args.result_bundle,
                args.max_speed,
                args.gap_seconds,
                strict_slots=args.strict_slots,
            )
            if args.report.exists() or args.report.is_symlink():
                raise FileExistsError("fit plan report already exists")
            write_record_new(args.report, plan)
            print(plan.model_dump_json(indent=2))
            return 0 if plan.feasible else 3
        if args.command == "fit-result-segment":
            plan = read_record(args.plan, ResultFitPlan)
            policy = SpeedFitPolicy(
                enabled=True,
                speaker_scope=args.speaker_scope,
                maximum_factor=plan.max_speed,
                factor_step=args.step,
                maximum_attempts=args.attempts,
                headroom_samples=args.headroom_samples,
            )
            report = fit_result_segment(
                args.request_bundle,
                args.result_bundle,
                plan,
                args.segment_id,
                policy,
                args.destination,
            )
            print(report.model_dump_json(indent=2))
            return 0 if report.status != "needs_review" else 3
        if args.command == "resume-result":
            report = resume_result(
                args.job,
                args.request_bundle,
                args.result_bundle,
                args.work,
                max_speed=args.max_speed,
                speaker_scope=args.speaker_scope,
                gap_seconds=args.gap_seconds,
                strict_slots=args.strict_slots,
                factor_step=args.step,
                attempts=args.attempts,
                policy_job=args.policy,
                music=args.music,
                config=config,
            )
            print(report.model_dump_json(indent=2))
            blocked = report.feasible is False or any(
                stage.status == "blocked" for stage in report.stages
            )
            return 3 if blocked else 0
        if args.command == "assemble-fitted-result-track":
            track = assemble_fitted_result_track(
                args.request_bundle, args.result_bundle, args.plan, args.fit, args.destination
            )
            print(track.model_dump_json(indent=2))
            return 0
        if args.command == "mux-fitted-result-preview":
            preview = mux_fitted_result_preview(
                args.job,
                args.request_bundle,
                args.result_bundle,
                args.plan,
                args.fit,
                args.track,
                args.destination,
                config,
            )
            print(preview.model_dump_json(indent=2))
            return 0
        if args.command in ("mux-mixed-preview", "mux-fitted-preview"):
            preview = mux_mixed_preview(
                args.job,
                args.mixed_bundle,
                args.track,
                args.destination,
                config,
                fit_roots=args.fit if args.command == "mux-fitted-preview" else None,
            )
            print(preview.model_dump_json(indent=2))
            return 0
        if args.command == "seal-mixed-result":
            manifest = seal_mixed_result(
                args.source_request,
                args.source_result,
                args.target_request,
                args.retry,
                args.destination,
            )
            print(manifest.model_dump_json(indent=2))
            return 0
        if args.command == "resume-retry":
            report = resume_retry(
                args.source_request,
                args.source_result,
                args.target_request,
                args.retry,
                args.work,
                max_speed=args.max_speed,
                speaker_scope=args.speaker_scope,
                factor_step=args.step,
                attempts=args.attempts,
                job=args.job,
                config=config,
            )
            print(report.model_dump_json(indent=2))
            blocked = report.feasible is False or any(
                stage.status == "blocked" for stage in report.stages
            )
            return 3 if blocked else 0
        if args.command == "assemble-mixed-track":
            track = assemble_mixed_track(args.mixed_bundle, args.destination)
            print(track.model_dump_json(indent=2))
            return 0
        if args.command == "candidate-review-prepare":
            report = prepare_candidate_review(args.segment_id, args.bundle, args.destination)
            print(
                json.dumps(
                    {
                        "review_page": str(args.destination / "review.html"),
                        "report_digest": digest(report),
                    }
                )
            )
            return 0
        if args.command == "compare-candidates":
            for request_root, result_root in args.bundle:
                for root in (request_root, result_root):
                    if args.report.resolve().is_relative_to(root.resolve()):
                        raise ValueError("candidate report must not modify a sealed bundle")
            report = compare_candidates(args.segment_id, args.bundle)
            write_record_new(args.report, report)
            print(report.model_dump_json(indent=2))
            return 0
        if args.command == "reuse-plan":
            print(
                json.dumps(
                    plan_reuse(args.source_request, args.source_result, args.target_request),
                    indent=2,
                )
            )
            return 0
        if args.command == "fitted-review-prepare":
            package = prepare_fitted_dub_review(
                args.job, args.mixed_bundle, args.track, args.preview, args.fit, args.destination
            )
            print(
                json.dumps(
                    {
                        "review_page": str(args.destination / "review.html"),
                        "package_digest": digest(package),
                    }
                )
            )
            return 0
        if args.command == "background-review-prepare":
            package = prepare_background_dub_review(
                args.job,
                args.request_bundle,
                args.result_bundle,
                args.track,
                args.mix,
                args.preview,
                args.destination,
                plan_path=args.plan,
                fit_roots=args.fit,
            )
            print(
                json.dumps(
                    {
                        "review_page": str(args.destination / "review.html"),
                        "package_digest": digest(package),
                    }
                )
            )
            return 0
        if args.command == "dub-review-prepare":
            package = prepare_dub_review(
                args.job,
                args.request_bundle,
                args.result_bundle,
                args.track,
                args.preview,
                args.destination,
                plan_path=args.plan,
                fit_roots=args.fit,
            )
            print(
                json.dumps(
                    {
                        "review_page": str(args.destination / "review.html"),
                        "package_digest": digest(package),
                    }
                )
            )
            return 0
        if args.command == "dub-review-approve":
            approval = approve_dub_review(
                args.package,
                expected_digest=args.digest,
                reviewer=args.reviewer,
                notes=args.note,
            )
            print(approval.model_dump_json(indent=2))
            return 0
        if args.command == "dub-review-import":
            result = import_dub_feedback(args.package, args.feedback, args.destination)
            print(result.model_dump_json(indent=2))
            return 0
        if args.command == "pause-proposal":
            if any(
                args.report.resolve().is_relative_to(root.resolve())
                for root in (args.job, args.mixed_bundle)
            ):
                raise ValueError("pause proposal must not modify inputs")
            plan = plan_mixed_fit(args.mixed_bundle, 1.5)
            measured = measure_source_pauses(
                args.job, args.mixed_bundle / "target_request", config, args.threshold_dbfs
            )
            report = propose_pauses(plan, measured, args.max_borrow_seconds)
            if plan_mixed_fit(args.mixed_bundle, 1.5) != plan:
                raise ValueError("mixed result changed during pause proposal")
            write_record_new(args.report, report)
            print(report.model_dump_json(indent=2))
            return 0
        if args.command == "source-pause-report":
            if any(
                args.report.resolve().is_relative_to(root.resolve())
                for root in (args.job, args.request_bundle)
            ):
                raise ValueError("source pause report must not modify inputs")
            report = measure_source_pauses(
                args.job, args.request_bundle, config, args.threshold_dbfs
            )
            write_record_new(args.report, report)
            print(report.model_dump_json(indent=2))
            return 0
        if args.command == "placement-report":
            if args.report.resolve().is_relative_to(args.track.resolve()):
                raise ValueError("placement report must not modify input track")
            report = measure_placements(args.track)
            write_record_new(args.report, report)
            print(report.model_dump_json(indent=2))
            return 0
        if args.command == "compare-preview-audio":
            for root in (args.track, args.preview):
                if args.report.resolve().is_relative_to(root.resolve()):
                    raise ValueError("comparison report must not modify inputs")
            report = compare_preview_audio(args.track, args.preview, config)
            write_record_new(args.report, report)
            print(report.model_dump_json(indent=2))
            return 0
        if args.command == "format-srt":
            formatted = format_srt(
                args.srt,
                args.destination,
                max_line_characters=args.max_line_chars,
                max_lines=args.max_lines,
                split_sentences=args.split_sentences,
                min_cue_duration_seconds=args.min_cue_duration,
            )
            if args.report is not None:
                write_record_new(args.report, formatted)
            print(formatted.model_dump_json(indent=2))
            return 0 if formatted.status == "formatted" else 1
        if args.command == "delivery-approve":
            approval = approve_delivery(
                args.delivery,
                expected_digest=args.digest,
                reviewer=args.reviewer,
                notes=args.note,
            )
            print(approval.model_dump_json(indent=2))
            return 0
        if args.command == "package-delivery":
            record = package_delivery(
                args.job,
                args.request_bundle,
                args.speech_preview,
                args.destination,
                background_preview=args.background_preview,
                subtitles=args.subtitles,
            )
            print(record.model_dump_json(indent=2))
            return 0
        if args.command == "voice-match":
            receipt = match_voice(
                args.track,
                args.reference,
                args.destination,
                VoiceMatchPolicy(
                    peak_ceiling_dbfs=args.peak_ceiling_dbfs,
                    max_global_shift_semitones=args.max_shift_semitones,
                ),
            )
            print(receipt.model_dump_json(indent=2))
            return 0
        if args.command == "subtitle-check":
            if args.report.exists() or args.report.is_symlink():
                raise FileExistsError("subtitle report already exists")
            approved = None
            duration = args.media_duration
            if args.request is not None:
                request = validate_request_bundle(args.request)
                texts = {item.segment_id: item.text for item in request.translation.translations}
                approved = [texts[segment.segment_id] for segment in request.segments.segments]
                if duration is None:
                    duration = request.source.excerpt.duration_seconds
            review = review_subtitles(
                args.srt,
                SubtitlePolicy(
                    max_cps=args.max_cps,
                    max_line_characters=args.max_line_chars,
                    max_lines=args.max_lines,
                    media_duration_seconds=duration,
                ),
                approved_texts=approved,
            )
            write_record_new(args.report, review)
            print(review.model_dump_json(indent=2))
            return 0 if review.status == "pass" else 1
        if args.command == "quality-check":
            for root in (args.request_bundle, args.result_bundle):
                if args.report.resolve().is_relative_to(root.resolve()):
                    raise ValueError("quality report must not modify a sealed bundle")
            observations = (
                read_record(args.observations, ContentObservations) if args.observations else None
            )
            policy = QualityPolicy(
                silence_threshold_dbfs=args.silence_threshold_dbfs,
                minimum_peak_dbfs=args.minimum_peak_dbfs,
                minimum_duration_seconds=args.minimum_duration,
                word_error_review_threshold=args.word_error_review_threshold,
            )
            report = analyze_quality(
                validate_request_bundle(args.request_bundle),
                args.result_bundle,
                observations,
                policy,
            )
            write_record_new(args.report, report)
            print(report.model_dump_json(indent=2))
            return 0 if report.status == "technical_checks_passed" else 3
        if args.command == "screen-generated":
            if args.output.exists() or args.output.is_symlink():
                raise FileExistsError("screen output already exists")
            for root in (args.request_bundle, args.result_bundle):
                if args.output.resolve().is_relative_to(root.resolve()):
                    raise ValueError("screen output must not modify a sealed bundle")
            if args.output.resolve().is_relative_to(args.model_dir.resolve()):
                raise ValueError("screen output must not modify the model")
            request = validate_request_bundle(args.request_bundle)
            transcriber = FasterWhisperEnglishScreen(
                args.model_dir,
                args.model_id,
                args.model_revision,
                compute_type=args.compute_type,
                cpu_threads=args.cpu_threads,
            )
            observations = screen_generated_speech(request, args.result_bundle, transcriber)
            write_record_new(args.output, observations)
            print(
                json.dumps(
                    {
                        "observations_digest": digest(observations),
                        "segments": len(observations.segments),
                        "method": transcriber.method(),
                    }
                )
            )
            return 0
        if args.command == "background-policy":
            policy = write_background_policy(
                args.job,
                args.music,
                gain_db=args.gain_db,
                ducking=args.ducking,
                replace=args.replace,
            )
            print(policy.model_dump_json(indent=2))
            return 0
        if args.command == "separate-background":
            separation = separate_background(
                args.job,
                args.destination,
                model=args.model,
                device=args.device,
                config=config,
            )
            print(separation.model_dump_json(indent=2))
            return 0
        if args.command == "mix-background":
            request = validate_request_bundle(args.request_bundle)
            timeline = read_timeline_track(args.track)
            if timeline.request_digest != digest(request):
                raise ValueError("timeline belongs to a different request")
            if describe_audio(args.track, timeline.track.path) != timeline.track:
                raise ValueError("speech track differs from its timeline record")
            gain_db = args.music_gain_db
            ducking = args.ducking
            if args.policy is not None:
                job_policy = load_background_policy(args.policy)
                if job_policy is None:
                    raise ValueError("job has no background policy")
                if job_policy.music == "mute":
                    raise ValueError("job policy is mute; no background mix is allowed")
                if (
                    job_policy.job_id != request.job_id
                    or job_policy.source_sha256 != request.source.source_sha256
                ):
                    raise ValueError("background policy belongs to a different job or source")
                if gain_db is None:
                    gain_db = job_policy.gain_db
                if ducking is None:
                    ducking = job_policy.ducking
            if gain_db is None:
                gain_db = -12.0
            if ducking is None:
                ducking = True
            policy = BackgroundMixPolicy(
                music_gain_db=gain_db,
                ducking_enabled=ducking,
                duck_threshold=args.duck_threshold,
                duck_ratio=args.duck_ratio,
                attack_ms=args.attack_ms,
                release_ms=args.release_ms,
            )
            receipt = mix_background(
                args.track,
                timeline.track.path,
                args.music,
                args.destination,
                policy,
                config,
                job_id=request.job_id,
                request_digest=digest(request),
            )
            print(receipt.model_dump_json(indent=2))
            return 0
        if args.command == "mux-background-preview":
            record = mux_background_preview(
                args.job,
                args.request_bundle,
                args.track,
                args.mix,
                args.destination,
                config,
            )
            print(record.model_dump_json(indent=2))
            return 0
        if args.command == "mux-preview":
            record = mux_preview(
                args.job,
                args.request_bundle,
                args.result_bundle,
                args.track,
                args.destination,
                config,
            )
            print(record.model_dump_json(indent=2))
            return 0
        if args.command == "export-request":
            plan = plan_durations(
                load_snapshot(args.job, args.revision).inputs,
                DurationPolicy(
                    min_speed=1.0, max_speed=1.18, max_gap_seconds=1.0, target_gap_seconds=0.5
                ),
            )
            request = export_request(
                args.job,
                args.revision,
                args.gpu,
                args.wheel,
                args.destination,
                allow_unevaluated=args.allow_unevaluated_language,
                require_duration_fit=args.require_duration_fit and not args.allow_duration_risk,
            )
            print(
                json.dumps(
                    {
                        "request_digest": digest(request),
                        "attempt_id": request.attempt_id,
                        "segments": len(request.segments.segments),
                        "duration_plan": plan.model_dump(mode="json"),
                    }
                )
            )
            return 0
        if args.command == "duration-plan":
            plan = plan_durations(
                _plan_inputs(args.path),
                DurationPolicy(
                    max_speed=args.max_speed,
                    max_gap_seconds=args.max_gap,
                    target_gap_seconds=args.target_gap,
                ),
            )
            if args.report is not None:
                write_record_new(args.report, plan)
            print(plan.model_dump_json(indent=2))
            return 0 if plan.counts["too_long"] == 0 else 3
        if args.command == "duration-compare":
            from maya_dub.duration_model import compare_measured_durations

            report = compare_measured_durations(args.request_bundle, args.result_bundle)
            if args.report is not None:
                for root in (args.request_bundle, args.result_bundle):
                    if args.report.resolve().is_relative_to(root.resolve()):
                        raise ValueError("duration report must be outside sealed input bundles")
                write_record_new(args.report, report)
            print(report.model_dump_json(indent=2))
            return 0
        if args.command == "duration-calibrate":
            report = collect_duration_samples(
                args.root,
                DurationPolicy(
                    max_speed=args.max_speed,
                    max_gap_seconds=args.max_gap,
                    target_gap_seconds=args.target_gap,
                ),
            )
            if args.report is not None:
                write_duration_report(report, args.report)
            print(report.model_dump_json(indent=2))
            return 0
        if args.command == "assemble-track":
            if args.destination.resolve().is_relative_to(args.request_bundle.resolve()):
                raise ValueError("timeline output must not modify the sealed request bundle")
            record = assemble_track(
                validate_request_bundle(args.request_bundle), args.result_bundle, args.destination
            )
            print(record.model_dump_json(indent=2))
            return 0
        if args.command == "timing-check":
            report = analyze_timing(
                read_record(args.inputs, ReviewInputs),
                read_record(args.audio_map, TimingAudioMap),
                args.audio_root,
                TimingPolicy(gap_review_threshold_seconds=args.gap_review_threshold),
            )
            write_record_new(args.report, report)
            print(report.model_dump_json(indent=2))
            return 0 if report.status == "fits_approved_slots" else 3
        if args.command == "reference-extract":
            reference = extract_reference(
                args.job,
                config,
                Interval(start_seconds=args.start, end_seconds=args.end),
                args.transcript_file.read_text(encoding="utf-8"),
            )
            print(reference.model_dump_json(indent=2))
            return 0
        if args.command == "reference-select":
            selection = select_reference(args.job, config, args.transcript, args.output)
            print(selection.model_dump_json(indent=2))
            return 0 if selection.reference else 3
        if args.command == "reference-prepare-24k":
            reference = prepare_maya_reference(
                args.job,
                config,
                Interval(start_seconds=args.start, end_seconds=args.end),
                args.transcript_file.read_text(encoding="utf-8"),
                source_audio_path=args.source_audio,
                sample_format=args.sample_format,
                target_peak_dbtp=args.target_peak_dbtp,
                trim_silence=not args.no_trim_silence,
            )
            print(reference.model_dump_json(indent=2))
            return 0
        if args.command == "reference-composite":
            from maya_dub.composite_reference import ReferenceWindowCandidate

            raw_candidates = json.loads(args.asr_json.read_text(encoding="utf-8"))
            if not isinstance(raw_candidates, list):
                raise ValueError("--asr-json must contain a JSON array of candidate windows")
            candidates = [ReferenceWindowCandidate.model_validate(item) for item in raw_candidates]
            selection = select_composite_reference(
                args.vocals_wav,
                candidates=candidates,
                ambient_wav=args.ambient_wav,
                config=config,
                min_vocal_snr_db=args.min_snr_db,
                trusted_agreement_threshold=args.trusted_threshold,
                output_wav=args.output_wav,
            )
            payload = selection.model_dump_json(indent=2)
            if args.output is not None:
                write_record_new(args.output, selection)
            print(payload)
            return 0 if selection.selected is not None else 3
        if args.command == "sanitize-text":
            if (args.text is None) == (args.input_file is None):
                raise ValueError("provide exactly one of --text or --input-file")
            raw_text = (
                args.text if args.text is not None else args.input_file.read_text(encoding="utf-8")
            )
            hygiene = sanitize_for_tts(raw_text, expand_parentheticals=args.expand_parentheticals)
            print(
                json.dumps(
                    {
                        "text": hygiene.text,
                        "removed_directions": list(hygiene.removed_directions),
                        "expanded_parentheticals": list(hygiene.expanded_parentheticals),
                        "review_annotations": list(hygiene.review_annotations),
                        "requires_review": hygiene.requires_review,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
            return 0
        if args.command == "stage-a-finish-result":
            receipt = finish_stage_a_result(
                args.request_bundle,
                args.result_bundle,
                args.ambient_root,
                args.ambient_path,
                args.destination,
                ffmpeg=config.ffmpeg,
                timeout_seconds=config.media_timeout_seconds,
            )
            print(receipt.model_dump_json(indent=2))
            return 0
        if args.command == "stage-a-prepare":
            segments_record = read_record(args.segments, SegmentsRecord)
            vad_data = json.loads(args.vad_json.read_text(encoding="utf-8"))
            if not isinstance(vad_data, dict) or not isinstance(vad_data.get("intervals"), list):
                raise ValueError("--vad-json must be an object with 'intervals'")
            speech_intervals = [
                SpeechInterval(
                    start_seconds=float(item["start"] if isinstance(item, dict) else item[0]),
                    end_seconds=float(item["end"] if isinstance(item, dict) else item[1]),
                )
                for item in vad_data["intervals"]
            ]
            raw_inputs = json.loads(args.rewrite_inputs_json.read_text(encoding="utf-8"))
            if not isinstance(raw_inputs, list):
                raise ValueError("--rewrite-inputs-json must be a JSON list")
            rewrite_inputs = [
                RewriteInput(
                    segment_id=row["segment_id"],
                    source=row["source"],
                    draft=row["draft"],
                    target_language=row.get("target_language", "en"),
                    active_speech_s=row.get("active_speech_s"),
                )
                for row in raw_inputs
            ]
            report = prepare_stage_a_job(
                args.job,
                segments_record,
                speech_intervals,
                rewrite_inputs,
                _FileRewriteClient(args.rewrite_responses_json),
                args.destination,
                coverage_start_seconds=vad_data.get("coverage_start_seconds"),
                coverage_end_seconds=vad_data.get("coverage_end_seconds"),
                vocals_wav=args.vocals_wav,
                ambient_wav=args.ambient_wav,
                config=config,
                expand_parentheticals=not args.no_expand_parentheticals,
                strict_vad_coverage=args.strict_vad_coverage,
            )
            print(report.model_dump_json(indent=2))
            return 0
        if args.command == "fidelity-groq-draft":
            from dataclasses import asdict

            from pydantic import BaseModel

            from maya_dub.groq_rewrite import GroqRewriteClient
            from maya_dub.rewrite_batch import EmaRateTracker
            from maya_dub.speech_activity import Interval as ActivityInterval
            from maya_dub.speech_activity import SpeechActivityResult
            from maya_dub.translation_draft import TranslationDraft
            from maya_dub.vad_rewrite import prepare_fidelity_vad_draft

            if not args.allow_external_groq:
                raise ValueError(
                    "Groq requires --allow-external-groq to send source and draft text"
                )
            if args.output.exists() or args.output.is_symlink():
                raise ValueError("rewrite output already exists")
            if args.output.resolve().is_relative_to(args.job.resolve()):
                raise ValueError("rewrite output must be outside the job")
            if not args.output.parent.is_dir():
                raise ValueError("rewrite output parent directory must exist")
            api_key = _os.environ.get("GROQ_API_KEY")
            if not api_key:
                raise ValueError("GROQ_API_KEY environment variable is required")
            activity_data = json.loads(args.activity_json.read_text(encoding="utf-8"))
            fields = {
                "audio_sha256",
                "sample_rate",
                "sample_count",
                "original_start_seconds",
                "model_identity",
                "intervals",
            }
            if (
                not isinstance(activity_data, dict)
                or set(activity_data) != fields
                or not isinstance(activity_data["intervals"], list)
                or any(
                    not isinstance(item, dict) or set(item) != {"start", "end"}
                    for item in activity_data["intervals"]
                )
            ):
                raise ValueError("activity JSON must contain exactly the source-bound VAD fields")
            activity = SpeechActivityResult(
                audio_sha256=activity_data["audio_sha256"],
                sample_rate=activity_data["sample_rate"],
                sample_count=activity_data["sample_count"],
                original_start_seconds=activity_data["original_start_seconds"],
                model_identity=activity_data["model_identity"],
                intervals=tuple(
                    ActivityInterval(item["start"], item["end"])
                    for item in activity_data["intervals"]
                ),
            )
            translation = read_record(args.translation_draft, TranslationDraft)
            client = GroqRewriteClient(api_key=api_key, model=args.model, allow_external=True)
            result = prepare_fidelity_vad_draft(
                args.job,
                read_record(args.asr_draft, ASRDraft),
                read_record(args.segmentation, DraftSegmentation),
                translation,
                activity,
                client=client,
                editor_identity=f"groq:{args.model}",
                tracker=EmaRateTracker(translation.translation.target_language),
            )

            def json_default(value):
                if isinstance(value, BaseModel):
                    return value.model_dump(mode="json")
                raise TypeError("unsupported rewrite report value")

            with args.output.open("x", encoding="utf-8") as output:
                json.dump(
                    asdict(result), output, ensure_ascii=False, indent=2, default=json_default
                )
                output.write("\n")
            print(f"Wrote review-required rewrite draft to {args.output}")
            return 0
        if args.command == "stage-a-prepare-vad-audio":
            from maya_dub.speech_activity import prepare_derived_vad_audio

            receipt = prepare_derived_vad_audio(
                args.job,
                args.destination,
                ffmpeg=config.ffmpeg,
                timeout_seconds=config.media_timeout_seconds,
            )
            print(receipt.model_dump_json(indent=2))
            return 0
        if args.command == "stage-a-measure-source-slack":
            from maya_dub.slack_placement import observe_slack
            from maya_dub.source_slack_fit_plan import (
                measure_source_slack_segment,
                plan_source_slack_fit,
                verify_source_slack_receipts,
            )
            from maya_dub.speech_activity import Interval as ActivityInterval
            from maya_dub.speech_activity import SpeechActivityResult

            if any(
                args.destination.resolve().is_relative_to(root.resolve())
                for root in (
                    args.request_bundle,
                    args.result_bundle,
                    args.job,
                    *([args.derived_vad_root] if args.derived_vad_root else []),
                )
            ):
                raise ValueError("measurement destination must be outside all input roots")
            if args.destination.exists() or args.destination.is_symlink():
                raise ValueError("measurement destination already exists")
            raw = json.loads(args.activity_json.read_text(encoding="utf-8"))
            fields = {
                "audio_sha256",
                "sample_rate",
                "sample_count",
                "original_start_seconds",
                "model_identity",
                "intervals",
            }
            if (
                not isinstance(raw, dict)
                or set(raw) != fields
                or not isinstance(raw["intervals"], list)
                or any(
                    not isinstance(item, dict) or set(item) != {"start", "end"}
                    for item in raw["intervals"]
                )
            ):
                raise ValueError("activity JSON must contain exactly the source-bound VAD fields")
            activity = SpeechActivityResult(
                audio_sha256=raw["audio_sha256"],
                sample_rate=raw["sample_rate"],
                sample_count=raw["sample_count"],
                original_start_seconds=raw["original_start_seconds"],
                model_identity=raw["model_identity"],
                intervals=tuple(
                    ActivityInterval(item["start"], item["end"]) for item in raw["intervals"]
                ),
            )
            evidence = observe_slack(
                args.request_bundle, args.job, activity, derived_root=args.derived_vad_root
            )
            plan = plan_source_slack_fit(
                args.request_bundle,
                args.result_bundle,
                args.job,
                activity,
                evidence,
                derived_root=args.derived_vad_root,
            )
            args.destination.mkdir(parents=False, exist_ok=False)
            write_record_new(args.destination / "source-plan.json", plan)
            if not plan.feasible:
                print(json.dumps({"status": "infeasible", "review_required": True}))
                return 3
            roots = []
            for item in plan.items:
                root = args.destination / f"fit-{item.segment_id}"
                measure_source_slack_segment(
                    args.request_bundle,
                    args.result_bundle,
                    args.job,
                    activity,
                    evidence,
                    plan,
                    item.segment_id,
                    root,
                    backend=args.rubberband_backend,
                    ffmpeg=config.ffmpeg,
                    timeout_seconds=config.media_timeout_seconds,
                    derived_root=args.derived_vad_root,
                )
                roots.append(root)
            receipts, _ = verify_source_slack_receipts(
                args.request_bundle,
                args.result_bundle,
                args.job,
                activity,
                evidence,
                plan,
                roots,
                derived_root=args.derived_vad_root,
            )
            print(
                json.dumps(
                    {
                        "status": "measured",
                        "review_required": True,
                        "plan": str(args.destination / "source-plan.json"),
                        "fit_roots": [str(root) for root in roots],
                        "receipt_digests": {
                            segment_id: digest(receipt) for segment_id, receipt in receipts.items()
                        },
                    }
                )
            )
            return 0
        if args.command in {"mixed-slack-finalize", "redub-finalize"}:
            from maya_dub.mixed_slack import finalize_mixed_slack
            from maya_dub.segment_redub import finalize_single_segment_redub
            from maya_dub.speech_activity import Interval as ActivityInterval
            from maya_dub.speech_activity import SpeechActivityResult

            raw = json.loads(args.activity_json.read_text(encoding="utf-8"))
            fields = {
                "audio_sha256",
                "sample_rate",
                "sample_count",
                "original_start_seconds",
                "model_identity",
                "intervals",
            }
            if (
                not isinstance(raw, dict)
                or set(raw) != fields
                or not isinstance(raw["intervals"], list)
            ):
                raise ValueError("activity JSON must contain exactly the source-bound VAD fields")
            if any(not isinstance(x, dict) or set(x) != {"start", "end"} for x in raw["intervals"]):
                raise ValueError("activity intervals must contain start and end")
            activity = SpeechActivityResult(
                audio_sha256=raw["audio_sha256"],
                sample_rate=raw["sample_rate"],
                sample_count=raw["sample_count"],
                original_start_seconds=raw["original_start_seconds"],
                model_identity=raw["model_identity"],
                intervals=tuple(ActivityInterval(x["start"], x["end"]) for x in raw["intervals"]),
            )
            options = dict(
                vocals_wav=args.vocals_wav,
                ambient_wav=args.ambient_wav,
                derived_root=args.derived_vad_root,
                max_speed=args.max_speed,
                backend=args.rubberband_backend,
                ffmpeg=config.ffmpeg,
                timeout_seconds=config.media_timeout_seconds,
            )
            if args.command == "mixed-slack-finalize":
                report = finalize_mixed_slack(
                    args.mixed, args.job, activity, args.destination, **options
                )
            else:
                report = finalize_single_segment_redub(
                    args.source_request,
                    args.source_result,
                    args.target_request,
                    args.retry,
                    args.job,
                    activity,
                    args.destination,
                    **options,
                )
            print(report.model_dump_json(indent=2))
            return 0
        if args.command == "stage-a-finalize-bound-slack":
            from pydantic import ValidationError

            from maya_dub.speech_activity import Interval as ActivityInterval
            from maya_dub.speech_activity import SpeechActivityResult

            if args.fit_root and args.fit_plan is None:
                raise ValueError("--fit-root requires --fit-plan")
            fit_plan = None
            if args.fit_plan is not None:
                try:
                    fit_plan = read_record(args.fit_plan, AsymmetricResultPlan)
                except ValidationError:
                    try:
                        fit_plan = read_record(args.fit_plan, SlackAsymmetricResultPlan)
                    except ValidationError:
                        fit_plan = read_record(args.fit_plan, SourceSlackFitPlan)
            raw = json.loads(args.activity_json.read_text(encoding="utf-8"))
            fields = {
                "audio_sha256",
                "sample_rate",
                "sample_count",
                "original_start_seconds",
                "model_identity",
                "intervals",
            }
            if (
                not isinstance(raw, dict)
                or set(raw) != fields
                or not isinstance(raw["intervals"], list)
            ):
                raise ValueError("activity JSON must contain exactly the source-bound VAD fields")
            if any(
                not isinstance(item, dict) or set(item) != {"start", "end"}
                for item in raw["intervals"]
            ):
                raise ValueError("activity intervals must contain start and end")
            activity = SpeechActivityResult(
                audio_sha256=raw["audio_sha256"],
                sample_rate=raw["sample_rate"],
                sample_count=raw["sample_count"],
                original_start_seconds=raw["original_start_seconds"],
                model_identity=raw["model_identity"],
                intervals=tuple(
                    ActivityInterval(item["start"], item["end"]) for item in raw["intervals"]
                ),
            )
            report = finalize_bound_slack_diagnostic(
                args.request_bundle,
                args.result_bundle,
                args.job,
                activity,
                args.destination,
                vocals_wav=args.vocals_wav,
                ambient_wav=args.ambient_wav,
                fit_plan=fit_plan,
                fit_roots=args.fit_root,
                derived_root=args.derived_vad_root,
                pitch_f0_observations=(
                    json.loads(args.pitch_f0_json.read_text(encoding="utf-8"))
                    if args.pitch_f0_json is not None
                    else None
                ),
                pitch_backend=args.pitch_backend,
                ffmpeg=config.ffmpeg,
                timeout_seconds=config.media_timeout_seconds,
            )
            print(report.model_dump_json(indent=2))
            return 0
        if args.command == "stage-a-finalize":
            allow_slack = None
            vad_offsets = None
            next_gaps = None
            if args.slack_json is not None:
                slack_data = json.loads(args.slack_json.read_text(encoding="utf-8"))
                if not isinstance(slack_data, dict):
                    raise ValueError("--slack-json must be a JSON object")
                allow_slack = slack_data.get("allow_slack_borrowing")
                vad_offsets = slack_data.get("vad_onset_offsets_s")
                next_gaps = slack_data.get("next_gaps_s")
            report = finalize_stage_a_dub(
                args.request_bundle,
                args.result_bundle,
                args.destination,
                vocals_wav=args.vocals_wav,
                ambient_wav=args.ambient_wav,
                vad_onset_offsets_s=vad_offsets,
                next_gaps_s=next_gaps,
                allow_slack_borrowing=allow_slack,
                qc_report_path=args.qc_report,
                denoise_noise_floor_db=args.denoise_noise_floor_db,
                pitch_f0_observations=(
                    json.loads(args.pitch_f0_json.read_text(encoding="utf-8"))
                    if args.pitch_f0_json is not None
                    else None
                ),
                ffmpeg=config.ffmpeg,
                backend=args.rubberband_backend,
                timeout_seconds=config.media_timeout_seconds,
            )
            print(report.model_dump_json(indent=2))
            return 0
        if args.command == "asymmetric-fit-plan":
            if args.slack_json is not None:
                slack_data = json.loads(args.slack_json.read_text(encoding="utf-8"))
                if not isinstance(slack_data, dict):
                    raise ValueError("slack JSON must be an object")
                allowed = {"allow_slack_borrowing", "vad_onset_offsets_s"}
                if set(slack_data) - allowed:
                    raise ValueError("slack JSON has unsupported fields")
                allow_slack = slack_data.get("allow_slack_borrowing", True)
                offsets = slack_data.get("vad_onset_offsets_s", {})
                if not isinstance(allow_slack, bool):
                    raise ValueError("allow_slack_borrowing must be a boolean")
                if not isinstance(offsets, dict):
                    raise ValueError("vad_onset_offsets_s must be an object")
                request = validate_request_bundle(args.request_bundle)
                segment_ids = {s.segment_id for s in request.segments.segments}
                if set(offsets) - segment_ids:
                    raise ValueError("vad_onset_offsets_s contains unknown segment IDs")
                for offset in offsets.values():
                    if (
                        isinstance(offset, bool)
                        or not isinstance(offset, (int, float))
                        or not math.isfinite(offset)
                        or offset < 0
                    ):
                        raise ValueError("VAD onset offsets must be finite nonnegative numbers")
                plan = plan_asymmetric_result_with_slack(
                    args.request_bundle,
                    args.result_bundle,
                    allow_slack_borrowing=allow_slack,
                    vad_onset_offsets_s=offsets,
                )
            else:
                plan = plan_asymmetric_result(args.request_bundle, args.result_bundle)
            write_record_new(args.output, plan)
            print(plan.model_dump_json(indent=2))
            return 0 if plan.feasible else 3
        if args.command == "master-mix":
            raw_intervals = json.loads(args.intervals_json.read_text(encoding="utf-8"))
            if not isinstance(raw_intervals, list):
                raise ValueError("--intervals-json must be a list of [start, end] pairs")
            speech_intervals = [(float(pair[0]), float(pair[1])) for pair in raw_intervals]
            receipt = master_dub_mix(
                dub_root=args.dub_root,
                dub_vocals=describe_audio(args.dub_root, args.dub_path),
                reference_root=args.reference_root,
                reference_vocals=describe_audio(args.reference_root, args.reference_path),
                ambient_root=args.ambient_root,
                ambient=describe_audio(args.ambient_root, args.ambient_path),
                destination=args.destination,
                speech_intervals=speech_intervals,
                duck_db=args.duck_db,
                attack_ms=args.attack_ms,
                release_ms=args.release_ms,
                target_i=args.target_i,
                target_tp=args.target_tp,
                denoise_noise_floor_db=args.denoise_noise_floor_db,
                ffmpeg=config.ffmpeg,
                timeout_seconds=config.media_timeout_seconds,
            )
            print(receipt.model_dump_json(indent=2))
            return 0
        if args.command == "ecapa-calibrate":
            from dataclasses import asdict

            from maya_dub.ecapa_calibration import CalibrationSample, calibrate_ecapa_threshold

            raw = json.loads(args.input_json.read_text(encoding="utf-8"))
            if not isinstance(raw, dict) or not isinstance(raw.get("samples"), list):
                raise ValueError("input_json must be a JSON object with a 'samples' list")
            samples = [CalibrationSample(**item) for item in raw["samples"]]
            raw_heldout = raw.get("heldout_samples")
            heldout = (
                [CalibrationSample(**item) for item in raw_heldout]
                if raw_heldout is not None
                else None
            )
            cal_result = calibrate_ecapa_threshold(
                samples,
                heldout_samples=heldout,
                max_false_accept_rate=args.max_false_accept_rate,
                min_speakers=args.min_speakers,
            )
            rendered = json.dumps(asdict(cal_result), indent=2)
            if args.output is not None:
                if args.output.exists() or args.output.is_symlink():
                    raise FileExistsError(f"calibration output already exists: {args.output}")
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(rendered + "\n", encoding="utf-8")
            print(rendered)
            return 0
        if args.command == "ecapa-floor-table":
            from maya_dub.ecapa_calibration import build_floor_table

            if args.output.exists() or args.output.is_symlink():
                raise FileExistsError(f"floor table already exists: {args.output}")
            reports = [json.loads(path.read_text(encoding="utf-8")) for path in args.reports]
            table = build_floor_table(reports)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(table, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            print(f"Wrote {args.output} with {len(table['directions'])} calibrated direction(s).")
            return 0
        if args.command == "translation-route":
            from dataclasses import asdict

            from maya_dub.translation_router import select_translation_direction

            route = select_translation_direction(args.src_lang, args.tgt_lang)
            print(json.dumps(asdict(route), indent=2))
            return 0
        if args.command == "timing-expand":
            policy = ExpansionPolicy(
                words_per_second=args.words_per_second,
                duration_model=args.duration_model,
                threshold_seconds=args.threshold,
                target_gap_seconds=args.target_gap,
            )
            snapshot = load_snapshot(args.job, args.revision)
            targets = plan_expansion(snapshot.inputs, policy)
            if not targets:
                raise ValueError("no passage exceeds the underrun threshold")
            if args.proposals and (args.base_url or args.model):
                raise ValueError("choose a proposals file or an LLM endpoint, not both")
            if args.proposals:
                proposals = load_expansion_proposals(args.proposals)
                provider = f"proposals file {args.proposals.name}"
            elif args.base_url and args.model:
                import os

                llm = OpenAICompatibleProvider(
                    args.base_url,
                    args.model,
                    api_key=os.environ.get(args.api_key_env),
                    allow_external=args.allow_external_llm,
                )
                proposals = llm.propose(targets, snapshot.inputs)
                provider = llm.method()
            else:
                raise ValueError("provide --proposals or both --base-url and --model")
            revision = apply_expansion(
                args.job,
                args.revision,
                proposals,
                policy=policy,
                provider=provider,
                report_path=args.report,
            )
            print(
                json.dumps(
                    {
                        "review_page": str(revision / "review.html"),
                        "revision_dir": str(revision),
                        "targets": [target.model_dump(mode="json") for target in targets],
                    },
                    indent=2,
                )
            )
            return 0
        if args.command == "timing-condense":
            policy = CondensePolicy(
                max_speed=args.max_speed,
                max_gap_seconds=args.max_gap,
                target_gap_seconds=args.target_gap,
                maximum_extra_fraction=args.maximum_extra,
                minimum_fraction=args.minimum_fraction,
            )
            snapshot = load_snapshot(args.job, args.revision)
            targets = plan_condensation(snapshot.inputs, policy)
            if not targets:
                raise ValueError("no passage is predicted too long for its slot")
            if args.proposals and (args.base_url or args.model):
                raise ValueError("choose a proposals file or an LLM endpoint, not both")
            if args.proposals:
                proposals = load_condense_proposals(args.proposals)
                provider = f"proposals file {args.proposals.name}"
            elif args.base_url and args.model:
                import os

                llm = OpenAICompatibleProvider(
                    args.base_url,
                    args.model,
                    api_key=os.environ.get(args.api_key_env),
                    allow_external=args.allow_external_llm,
                )
                adapter = CondenseProviderAdapter(llm)
                proposals = adapter.propose(targets, snapshot.inputs)
                provider = adapter.method()
            else:
                raise ValueError("provide --proposals or both --base-url and --model")
            revision = apply_condensation(
                args.job,
                args.revision,
                proposals,
                policy=policy,
                provider=provider,
                report_path=args.report,
            )
            print(
                json.dumps(
                    {
                        "review_page": str(revision / "review.html"),
                        "revision_dir": str(revision),
                        "targets": [target.model_dump(mode="json") for target in targets],
                    },
                    indent=2,
                )
            )
            return 0
        if args.command == "underrun-review-prepare":
            revision = prepare_underrun_review(
                args.job,
                args.request_bundle,
                args.track,
                threshold_seconds=args.threshold,
                target_gap_seconds=args.target_gap,
            )
            snapshot = load_snapshot(args.job, revision)
            print(
                json.dumps(
                    {
                        "review_page": str(revision / "review.html"),
                        "revision_dir": str(revision),
                        "inputs_digest": snapshot.inputs_digest,
                    }
                )
            )
            return 0
        if args.command == "strict-slot-retry-prepare":
            revision = prepare_strict_slot_retry(args.job, args.request_bundle, args.plan)
            snapshot = load_snapshot(args.job, revision)
            print(
                json.dumps(
                    {
                        "review_page": str(revision / "review.html"),
                        "revision_dir": str(revision),
                        "inputs_digest": snapshot.inputs_digest,
                    }
                )
            )
            return 0
        if args.command == "redub-segment-prepare":
            from maya_dub.segment_redub import prepare_segment_redub

            revision = prepare_segment_redub(
                args.job,
                args.request_bundle,
                args.segment_id,
                args.text,
                note=args.note,
            )
            snapshot = load_snapshot(args.job, revision)
            print(
                json.dumps(
                    {
                        "revision_dir": str(revision),
                        "review_page": str(revision / "review.html"),
                        "inputs_digest": snapshot.inputs_digest,
                    },
                    indent=2,
                )
            )
            return 0
        if args.command in ("review-prepare", "review-import"):
            if args.command == "review-prepare":
                inputs = read_record(args.inputs, ReviewInputs)
                revision = prepare_review(args.job, inputs, issues=args.issue, notes=args.note)
            else:
                revision = apply_review_edits(
                    args.job, args.revision, read_record(args.corrections, ReviewEdits)
                )
            snapshot = load_snapshot(args.job, revision)
            print(
                json.dumps(
                    {
                        "revision_dir": str(revision),
                        "review_page": str(revision / "review.html"),
                        "inputs_digest": snapshot.inputs_digest,
                    },
                    indent=2,
                )
            )
            return 0
        if args.command == "review-approve":
            review = approve_review(
                args.job,
                args.revision,
                expected_digest=args.digest,
                reviewer=args.reviewer,
                notes=args.note,
            )
            print(review.model_dump_json(indent=2))
            return 0
        if args.command == "inspect":
            metadata, _ = inspect_media(args.video, config)
            print(metadata.model_dump_json(indent=2))
            return 0
        if args.command == "languages":
            print(
                json.dumps(
                    {
                        "synthesis_targets": sorted(SYNTHESIS_LANGUAGES),
                        "pairs": [
                            {
                                "source": pair.source,
                                "target": pair.target,
                                "source_name": language_name(pair.source),
                                "target_name": language_name(pair.target),
                                "status": pair.status,
                                "source_code": pair.source_code,
                                "target_code": pair.target_code,
                                "translators": list(pair.translators),
                                "synthesis": list(pair.synthesis),
                                "notes": list(pair.notes),
                            }
                            for pair in all_pairs()
                        ],
                    },
                    indent=2,
                )
            )
            return 0
        if args.command == "ingest":
            require_pair(
                args.language,
                "en",
                allow_unevaluated=args.allow_unevaluated_language,
            )
            directory, report = ingest_video(
                args.video,
                config,
                language=args.language,
                speaker_count=args.speaker_count,
                excerpt=Interval(start_seconds=args.start, end_seconds=args.end),
                allow_unevaluated=args.allow_unevaluated_language,
            )
            if args.background_music is not None:
                write_background_policy(directory, args.background_music)
            print(
                json.dumps(
                    {
                        "job_dir": str(directory),
                        "status": report.status,
                        "source_sha256": report.source.source_sha256,
                        "preview": str(directory / report.preview.path),
                    },
                    indent=2,
                )
            )
            return 0
        if args.command == "job-status":
            from maya_dub.jobs import inspect_job

            record = inspect_job(
                args.job,
                asr=args.asr,
                segmentation=args.segmentation,
                translation=args.translation,
                request=args.request,
                result=args.result,
            )
            print(record.model_dump_json(indent=2))
            return 0 if all(stage.status != "invalid" for stage in record.stages) else 3
        if args.command == "schema":
            print(json.dumps(SCHEMAS[args.record].model_json_schema(), indent=2))
            return 0
        if args.command == "bundle-unpack":
            extract_zip(args.archive, args.destination)
            print("Extracted; run validate-request or validate-result before using these files.")
            return 0
        if args.command == "validate-request":
            request = validate_request_bundle(args.bundle)
            print(json.dumps({"valid": True, "request_digest": digest(request)}))
            return 0
        if args.command == "validate-result":
            request = validate_request_bundle(args.request_bundle)
            result = validate_result_bundle(
                request, args.result_bundle, require_complete=not args.allow_partial
            )
            print(
                json.dumps(
                    {
                        "valid": True,
                        "status": result.status,
                        "generation_complete": result.status == "complete",
                        "result_digest": digest(result),
                    }
                )
            )
            return 0
        if args.command == "web":
            serve(config, args.host, args.port)
            return 0
        if args.command == "backends":
            capabilities = all_backend_capabilities(config=config)
            payload = {name: cap.model_dump() for name, cap in capabilities.items()}
            if args.json:
                print(json.dumps(payload, indent=2))
            else:
                for name, cap in capabilities.items():
                    status = "available" if cap.available else f"unavailable ({cap.reason})"
                    print(f"{name}: {status}")
            return 0
        if args.command == "stage-a-synthesize":
            request = validate_request_bundle(args.request_bundle)
            capabilities = inspect_backend_capabilities(args.backend, config=config)
            capabilities.require_reference_clone(request.translation.target_language)
            if not args.execute:
                print(
                    json.dumps(
                        {
                            "executed": False,
                            "backend": args.backend,
                            "request_digest": digest(request),
                            "capabilities": capabilities.model_dump(),
                        },
                        indent=2,
                    )
                )
                return 0
            compact_texts = None
            if args.compact_texts is not None:
                loaded_compact = json.loads(args.compact_texts.read_text(encoding="utf-8"))
                if not isinstance(loaded_compact, dict):
                    raise ValueError("--compact-texts must be a JSON object")
                compact_texts = loaded_compact
            receipts = run_backend_synthesis(
                args.request_bundle,
                args.destination,
                args.backend,
                config=config,
                capabilities=capabilities,
                dump_raw_tts=args.dump_raw_tts,
                compact_texts=compact_texts,
            )
            print(
                json.dumps(
                    {
                        "executed": True,
                        "backend": args.backend,
                        "request_digest": digest(request),
                        "segment_count": len(receipts),
                        "receipts": [receipt.model_dump(mode="json") for receipt in receipts],
                    },
                    indent=2,
                )
            )
            return 0
        receipt = diagnose(config)
    except (OSError, ValueError, yaml.YAMLError, zipfile.BadZipFile, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(receipt, indent=2))
    else:
        print(f"Local environment: {'ready' if receipt['ok'] else 'needs attention'}")
        print(f"Python: {receipt['python']['version']} ({receipt['python']['path']})")
        for name, tool in receipt["tools"].items():
            print(f"{name}: {tool.get('version', tool.get('error'))}")
        for name, backend in receipt.get("backends", {}).items():
            status = "available" if backend["available"] else f"unavailable ({backend['reason']})"
            print(f"Backend {name}: {status}")
        print(f"Artifacts: {receipt['artifacts_dir']}")
        print(receipt["scope"])
    return 0 if receipt["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
