"""Offline measurements of a validated synthesis result's original WAVs.

These observations do not certify speech quality or identify the cause of an
artifact. Speaker verification is strictly opt-in and local-only.
"""

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from maya_dub.bundles.io import contained_file, validate_request_bundle, validate_result_bundle
from maya_dub.contracts import digest
from maya_dub.qc_metrics import compute_f0_median, trim_silence
from maya_dub.speaker_verifier import load_speaker_verifier


class EmbeddingSpeakerVerifier(Protocol):
    def embedding(self, wav: Sequence[float], sample_rate: int) -> object: ...

    def similarity(self, wav: Sequence[float], sample_rate: int, reference: object) -> float: ...


def _read_trimmed_mono(path: Path) -> tuple[list[float], int]:
    try:
        import soundfile as sf
    except ImportError as exc:
        raise ValueError("install the optional voice dependencies for diagnostics") from exc
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    samples = audio.mean(axis=1).tolist()
    return trim_silence(samples, sample_rate), sample_rate


def _measure(path: Path) -> dict:
    try:
        import soundfile as sf
    except ImportError as exc:
        raise ValueError("install the optional voice dependencies for diagnostics") from exc
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    # Measurements use a channel average; the source file is never modified.
    samples = audio.mean(axis=1)
    trimmed = trim_silence(samples, sample_rate)
    return {
        "duration_s": len(samples) / sample_rate,
        "channels": audio.shape[1],
        "trimmed_duration_s": len(trimmed) / sample_rate,
        "f0_median_hz": compute_f0_median(trimmed, sample_rate) if len(trimmed) else None,
    }


def diagnose_raw_tts(
    request_dir: Path,
    result_dir: Path,
    *,
    speaker_verifier: EmbeddingSpeakerVerifier | None = None,
    speaker_model_dir: Path | None = None,
) -> dict:
    """Measure originals without writing into or modifying either validated bundle."""
    if speaker_verifier is not None and speaker_model_dir is not None:
        raise ValueError("pass either speaker_verifier or speaker_model_dir, not both")
    verifier = (
        load_speaker_verifier(speaker_model_dir)
        if speaker_model_dir is not None
        else speaker_verifier
    )
    request = validate_request_bundle(request_dir)
    result = validate_result_bundle(request, result_dir, require_complete=True)
    reference_path = contained_file(request_dir, request.reference.audio.path)
    reference = _measure(reference_path)
    ref_embedding = None
    if verifier is not None:
        ref_samples, ref_sr = _read_trimmed_mono(reference_path)
        if len(ref_samples):
            ref_embedding = verifier.embedding(ref_samples, ref_sr)
    slots = {s.segment_id: s.available_seconds for s in request.segments.segments}
    segments = []
    for segment in result.segments:
        if segment.audio is None:
            raise ValueError("complete result is missing audio")
        seg_path = contained_file(result_dir, segment.audio.path)
        measured = _measure(seg_path)
        similarity: float | None = None
        if verifier is not None and ref_embedding is not None:
            seg_samples, seg_sr = _read_trimmed_mono(seg_path)
            if len(seg_samples):
                similarity = float(verifier.similarity(seg_samples, seg_sr, ref_embedding))
        segments.append(
            {
                "segment_id": segment.segment_id,
                "source_language": request.translation.source_language,
                "target_language": request.translation.target_language,
                "slot_duration_s": slots[segment.segment_id],
                "raw_tts_path": segment.audio.path,
                "raw_tts_sha256": segment.audio.sha256,
                "raw_tts_duration_s": measured["duration_s"],
                "raw_tts_channels": measured["channels"],
                "trimmed_tts_duration_s": measured["trimmed_duration_s"],
                "ref_f0_median_hz": reference["f0_median_hz"],
                "tts_f0_median_hz": measured["f0_median_hz"],
                "active_speech_s": None,
                "applied_tempo": None,
                "speaker_similarity": similarity,
                "ecapa_cos_sim": similarity,
            }
        )
    # Reject input changes during processing rather than report stale measurements.
    if validate_request_bundle(request_dir) != request:
        raise ValueError("request changed during diagnostics")
    if validate_result_bundle(request, result_dir, require_complete=True) != result:
        raise ValueError("result changed during diagnostics")
    limitations = (
        "Periodic-frame detection is heuristic; pitch may include non-speech or noisy frames. "
        "A full-clip median cannot rule out localized pitch drift. "
        + (
            "Source VAD and final applied tempo were not measured."
            if verifier is not None
            else "Speaker similarity, source VAD, and final applied tempo were not measured."
        )
    )
    return {
        "request_digest": digest(request),
        "result_digest": digest(result),
        "reference_sha256": request.reference.audio.sha256,
        "reference_channels": reference["channels"],
        "method": (
            "YIN 65-450 Hz; RMS > 0.005 and normalized autocorrelation >= 0.5 "
            "with at least 3 periodic frames; amplitude trim threshold 0.001, 30 ms pad"
        ),
        "limitations": limitations,
        "segments": segments,
    }


def compare_processed(report: dict, processed_dir: Path, timing_file: Path) -> dict:
    """Compare locally supplied preview WAVs; timing metadata is self-reported."""
    timing = json.loads(timing_file.read_text())
    if (
        timing.get("request_digest") != report["request_digest"]
        or timing.get("result_digest") != report["result_digest"]
    ):
        raise ValueError("timing metadata does not match diagnostic bundles")
    timing_rows = {row["segment_id"]: row for row in timing["segments"]}
    observations = []
    for raw in report["segments"]:
        segment_id = raw["segment_id"]
        path = contained_file(processed_dir, f"{segment_id}-adjusted.wav")
        before = hashlib.sha256(path.read_bytes()).hexdigest()
        measured = _measure(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != before:
            raise ValueError("processed WAV changed during measurement")
        observations.append(
            {
                "segment_id": segment_id,
                "sha256": before,
                "duration_s": measured["duration_s"],
                "f0_median_hz": measured["f0_median_hz"],
                "tempo_from_metadata": timing_rows[segment_id]["tempo"],
            }
        )
    return {
        "note": "Timing metadata is self-reported; processed audio correspondence is unverified. "
        "Medians do not establish cause of localized voice changes.",
        "segments": observations,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("output", type=Path, help="new JSON report outside both bundles")
    parser.add_argument("--processed-dir", type=Path)
    parser.add_argument("--timing-json", type=Path)
    parser.add_argument("--speaker-model-dir", type=Path)
    args = parser.parse_args()
    if (args.processed_dir is None) != (args.timing_json is None):
        parser.error("--processed-dir and --timing-json must be supplied together")
    output = args.output.resolve()
    for root in (args.request.resolve(), args.result.resolve()):
        if output == root or root in output.parents:
            parser.error("output must be outside input bundles")
    report = diagnose_raw_tts(args.request, args.result, speaker_model_dir=args.speaker_model_dir)
    if args.processed_dir is not None:
        report["processed_preview"] = compare_processed(
            report, args.processed_dir, args.timing_json
        )
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
