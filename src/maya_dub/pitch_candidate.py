"""Measure voice pitch and build reviewable pitch and voice corrections."""

from __future__ import annotations

import math
import statistics
import wave
from collections.abc import Sequence
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from maya_dub.asymmetric_fit import (
    AsymmetricResultPlan,
    _sample,
    validate_asymmetric_result_plan,
    verify_asymmetric_receipts,
)
from maya_dub.background import read_timeline_track
from maya_dub.bundles.io import (
    contained_file,
    describe_audio,
    describe_file,
    read_record,
    validate_request_bundle,
    write_record_new,
)
from maya_dub.contracts import (
    AudioAsset,
    Contract,
    FileAsset,
    Identifier,
    Sha256,
    Versioned,
    digest,
)
from maya_dub.qc_metrics import compute_f0_median
from maya_dub.rubberband import (
    RubberbandBackend,
    compute_pitch_correction_semitones,
    stretch_rubberband,
)
from maya_dub.slack_assembly import SlackAssemblyReceipt
from maya_dub.timeline import TimelineTrack


class PitchCandidate(Contract):
    record_type: Literal["maya_pitch_candidate"] = "maya_pitch_candidate"
    schema_version: Literal["1.0"] = "1.0"
    plan_digest: Sha256
    segment_id: Identifier
    input_audio: AudioAsset
    segment_f0_hz: float
    target_f0_hz: float
    pitch_semitones: float
    backend: Literal["ffmpeg", "cli", "pyrubberband"]
    backend_version: str
    output: AudioAsset
    review_required: Literal[True] = True


class PitchTimelineReceipt(Contract):
    record_type: Literal["maya_pitch_timeline"] = "maya_pitch_timeline"
    schema_version: Literal["1.0"] = "1.0"
    plan_digest: Sha256
    baseline_track_digest: Sha256
    baseline_audio: AudioAsset
    candidates: dict[str, Sha256]
    output: AudioAsset
    review_required: Literal[True] = True


def _input_for_segment(request_root, result_root, plan, fit_roots, segment_id):
    plan = validate_asymmetric_result_plan(request_root, result_root, plan)
    fits = verify_asymmetric_receipts(request_root, result_root, plan, fit_roots)
    item = next((item for item in plan.items if item.segment_id == segment_id), None)
    if item is None:
        raise ValueError("segment is not in the plan")
    if item.status == "unchanged":
        return plan, item, result_root, item.source_audio
    report = fits[segment_id]
    root = next(
        root
        for root in fit_roots
        if read_record(root / "asymmetric-fit.json", type(report)).segment_id == segment_id
    )
    assert report.candidate is not None
    return plan, item, root, report.candidate


def create_pitch_candidate(
    request_root: Path,
    result_root: Path,
    plan: AsymmetricResultPlan,
    fit_roots: list[Path],
    segment_id: str,
    destination: Path,
    *,
    segment_f0_hz: float,
    target_f0_hz: float,
    backend: RubberbandBackend = "auto",
    ffmpeg: str = "ffmpeg",
    rubberband_cli: str = "rubberband",
    timeout_seconds: float = 600,
) -> PitchCandidate:
    """Make a measured candidate; supplied F0s are observations, not verified evidence."""
    if any(not math.isfinite(f0) or f0 <= 0 for f0 in (segment_f0_hz, target_f0_hz)):
        raise ValueError("F0 observations must be finite and positive")
    shift = compute_pitch_correction_semitones(segment_f0_hz, target_f0_hz)
    if shift == 0:
        raise ValueError("pitch difference is within the correction deadband")
    plan, item, root, audio = _input_for_segment(
        request_root, result_root, plan, fit_roots, segment_id
    )
    if any(
        destination.resolve().is_relative_to(path.resolve())
        for path in [request_root, result_root, *fit_roots]
    ):
        raise ValueError("pitch destination must be outside all input roots")
    destination.mkdir(parents=False, exist_ok=False)
    transformed = stretch_rubberband(
        audio_root=root,
        audio=audio,
        destination=destination / "audio",
        tempo=1.0,
        pitch_semitones=shift,
        backend=backend,
        ffmpeg=ffmpeg,
        rubberband_cli=rubberband_cli,
        timeout_seconds=timeout_seconds,
    )
    measured = describe_audio(destination / "audio", transformed.audio.path)
    if (
        measured != transformed.audio
        or transformed.tempo != 1.0
        or transformed.pitch_semitones != shift
        or (measured.sample_rate, measured.channels, measured.sample_width_bytes)
        != (audio.sample_rate, audio.channels, audio.sample_width_bytes)
        or measured.sample_count != audio.sample_count
        or measured.sample_count > item.slot_samples
    ):
        raise ValueError("pitch candidate does not match settings, format or strict slot")
    if _input_for_segment(request_root, result_root, plan, fit_roots, segment_id)[3] != audio:
        raise ValueError("pitch input changed during processing")
    report = PitchCandidate(
        plan_digest=digest(plan),
        segment_id=segment_id,
        input_audio=audio,
        segment_f0_hz=segment_f0_hz,
        target_f0_hz=target_f0_hz,
        pitch_semitones=shift,
        backend=transformed.backend,
        backend_version=transformed.ffmpeg_version,
        output=measured.model_copy(update={"path": f"audio/{measured.path}"}),
    )
    write_record_new(destination / "pitch-candidate.json", report)
    return report


def verify_pitch_candidate(
    request_root: Path,
    result_root: Path,
    plan: AsymmetricResultPlan,
    fit_roots: list[Path],
    candidate_root: Path,
) -> PitchCandidate:
    """Check candidate identity and slot bounds; this does not verify audible quality or F0."""
    report = read_record(candidate_root / "pitch-candidate.json", PitchCandidate)
    plan, item, _, audio = _input_for_segment(
        request_root, result_root, plan, fit_roots, report.segment_id
    )
    if (
        report.plan_digest != digest(plan)
        or report.input_audio != audio
        or report.segment_f0_hz <= 0
        or report.target_f0_hz <= 0
        or report.pitch_semitones == 0
        or report.pitch_semitones
        != compute_pitch_correction_semitones(report.segment_f0_hz, report.target_f0_hz)
        or not report.backend_version
        or report.output.sample_count != audio.sample_count
        or report.output.sample_count > item.slot_samples
        or (report.output.sample_rate, report.output.channels, report.output.sample_width_bytes)
        != (audio.sample_rate, audio.channels, audio.sample_width_bytes)
        or describe_audio(candidate_root, report.output.path) != report.output
    ):
        raise ValueError("pitch candidate is unbound, changed or outside its strict slot")
    return report


def assemble_pitch_timeline(
    request_root: Path,
    result_root: Path,
    plan: AsymmetricResultPlan,
    fit_roots: list[Path],
    baseline_root: Path,
    baseline: TimelineTrack,
    candidate_roots: list[Path],
    destination: Path,
) -> AudioAsset:
    """Replace verified strict-slot PCM with same-length candidates, retaining baseline audio."""
    plan = validate_asymmetric_result_plan(request_root, result_root, plan)
    verify_asymmetric_receipts(request_root, result_root, plan, fit_roots)
    request = validate_request_bundle(request_root)
    if (
        baseline.request_digest != plan.request_digest
        or baseline.result_digest != plan.result_digest
    ):
        raise ValueError("baseline track does not match plan")
    if (
        baseline.timeline != request.source.excerpt
        or baseline.sample_rate != plan.sample_rate
        or (baseline.track.sample_rate, baseline.track.channels, baseline.track.sample_width_bytes)
        != (plan.sample_rate, 1, 2)
        or baseline.track.sample_count
        != _sample(
            request.source.excerpt.end_seconds,
            request.source.excerpt.start_seconds,
            plan.sample_rate,
        )
    ):
        raise ValueError("baseline audio format or excerpt differs from plan")
    if describe_audio(baseline_root, baseline.track.path) != baseline.track:
        raise ValueError("baseline track changed")
    roots = [request_root, result_root, *fit_roots, baseline_root, *candidate_roots]
    if any(destination.resolve().is_relative_to(root.resolve()) for root in roots):
        raise ValueError("pitch timeline destination must be outside all input roots")
    reports = {}
    for root in candidate_roots:
        report = verify_pitch_candidate(request_root, result_root, plan, fit_roots, root)
        if report.segment_id in reports:
            raise ValueError("duplicate pitch candidate")
        reports[report.segment_id] = (root, report)
    if not reports:
        raise ValueError("pitch timeline requires candidates")
    placements = {placement.segment_id: placement for placement in baseline.placements}
    items = {item.segment_id: item for item in plan.items}
    if len(placements) != len(baseline.placements) or set(placements) != set(items):
        raise ValueError("baseline placement set differs from plan")
    # A caller-supplied track and its own hash are not proof of plan provenance.
    # Check every placed segment and every gap against the validated inputs.
    with wave.open(str(contained_file(baseline_root, baseline.track.path)), "rb") as source:
        cursor = 0
        for item in plan.items:
            placement = placements[item.segment_id]
            _, _, source_root, audio = _input_for_segment(
                request_root, result_root, plan, fit_roots, item.segment_id
            )
            if (
                placement.excerpt_start_sample != item.slot_start_sample
                or placement.excerpt_end_sample != item.slot_start_sample + audio.sample_count
                or placement.audio_sha256 != audio.sha256
                or item.slot_start_sample < cursor
            ):
                raise ValueError("baseline placement differs from verified plan")
            remaining = item.slot_start_sample - cursor
            while remaining:
                count = min(remaining, 65536)
                if source.readframes(count) != b"\x00\x00" * count:
                    raise ValueError("baseline gap is not silent")
                remaining -= count
            with wave.open(str(contained_file(source_root, audio.path)), "rb") as original:
                remaining = audio.sample_count
                while remaining:
                    count = min(remaining, 65536)
                    if source.readframes(count) != original.readframes(count):
                        raise ValueError("baseline PCM differs from verified input")
                    remaining -= count
            cursor = placement.excerpt_end_sample
        remaining = baseline.track.sample_count - cursor
        if remaining < 0:
            raise ValueError("baseline exceeds excerpt")
        while remaining:
            count = min(remaining, 65536)
            if source.readframes(count) != b"\x00\x00" * count:
                raise ValueError("baseline gap is not silent")
            remaining -= count
    ordered = []
    for segment_id, (root, report) in reports.items():
        placement, item = placements[segment_id], items[segment_id]
        if (
            placement.excerpt_start_sample != item.slot_start_sample
            or placement.excerpt_end_sample - placement.excerpt_start_sample
            != report.input_audio.sample_count
            or placement.audio_sha256 != report.input_audio.sha256
        ):
            raise ValueError("pitch candidate differs from baseline placement")
        _, _, source_root, audio = _input_for_segment(
            request_root, result_root, plan, fit_roots, segment_id
        )
        ordered.append((placement.excerpt_start_sample, root, report, source_root, audio))
    ordered.sort(key=lambda entry: entry[0])
    destination.mkdir(parents=False, exist_ok=False)
    with (
        wave.open(str(contained_file(baseline_root, baseline.track.path)), "rb") as source,
        wave.open(str(destination / "speech.wav"), "wb") as output,
    ):
        output.setparams(source.getparams())
        cursor = 0
        for start, root, report, source_root, audio in ordered:
            if start < cursor:
                raise ValueError("pitch placements overlap")
            output.writeframesraw(source.readframes(start - cursor))
            with (
                wave.open(str(contained_file(source_root, audio.path)), "rb") as original,
                wave.open(str(contained_file(root, report.output.path)), "rb") as replacement,
            ):
                remaining = audio.sample_count
                while remaining:
                    count = min(remaining, 65536)
                    old = source.readframes(count)
                    if old != original.readframes(count):
                        raise ValueError("baseline PCM differs from verified pitch input")
                    new = replacement.readframes(count)
                    if len(new) != len(old):
                        raise ValueError("pitch candidate PCM length changed")
                    output.writeframesraw(new)
                    remaining -= count
            cursor = start + audio.sample_count
        while chunk := source.readframes(65536):
            output.writeframesraw(chunk)
    output_asset = describe_audio(destination, "speech.wav")
    if output_asset.sample_count != baseline.track.sample_count:
        raise ValueError("pitch timeline length differs from baseline")
    if describe_audio(baseline_root, baseline.track.path) != baseline.track:
        raise ValueError("baseline track changed during assembly")
    for root, report in reports.values():
        if verify_pitch_candidate(request_root, result_root, plan, fit_roots, root) != report:
            raise ValueError("pitch candidate changed during assembly")
    write_record_new(
        destination / "pitch-timeline.json",
        PitchTimelineReceipt(
            plan_digest=digest(plan),
            baseline_track_digest=digest(baseline),
            baseline_audio=baseline.track,
            candidates={key: digest(report) for key, (_, report) in reports.items()},
            output=output_asset,
        ),
    )
    return output_asset


# Review-only, input-bound CPU pitch observations; no model inference is performed


# Lightweight pitch windows for localizing possible changes.
@dataclass(frozen=True)
class PitchWindow:
    """Pitch estimate for one time window, without asserting speaker identity."""

    start_seconds: float
    end_seconds: float
    median_hz: float | None
    relative_to_reference: float | None


def measure_pitch_windows(
    wav: Sequence[float],
    sample_rate: int,
    *,
    window_seconds: float = 1.0,
    reference_hz: float | None = None,
) -> tuple[PitchWindow, ...]:
    """Measure non-overlapping windows, reporting unmeasurable windows as None.

    All timestamps are relative to this waveform. The last window may be shorter.
    Numeric differences from the reference are observations, not a quality gate.
    """
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError("sample rate must be a positive integer")
    if not math.isfinite(window_seconds) or window_seconds <= 0:
        raise ValueError("window length must be positive and finite")
    if reference_hz is not None and (not math.isfinite(reference_hz) or reference_hz <= 0):
        raise ValueError("reference pitch must be positive and finite")
    window_samples = round(window_seconds * sample_rate)
    if window_samples < 1:
        raise ValueError("window length is below sample resolution")
    windows = []
    for start in range(0, len(wav), window_samples):
        end = min(len(wav), start + window_samples)
        pitch = compute_f0_median(wav[start:end], sample_rate)
        relative = pitch / reference_hz - 1 if pitch is not None and reference_hz else None
        windows.append(PitchWindow(start / sample_rate, end / sample_rate, pitch, relative))
    return tuple(windows)


class PeriodicityObservation(Contract):
    status: Literal["usable_heuristic", "insufficient_periodicity", "unstable_pitch"]
    windows: int
    periodic_windows: int
    median_hz: float | None
    median_relative_deviation: float | None


class SegmentPitchObservation(Contract):
    segment_id: Identifier
    input_audio: AudioAsset
    observation: PeriodicityObservation
    proposed_shift_semitones: float | None


class PitchObservationReport(Contract):
    record_type: Literal["maya_pitch_observations"] = "maya_pitch_observations"
    schema_version: Literal["1.0"] = "1.0"
    method: Literal["yin_periodicity_windows_v1"] = "yin_periodicity_windows_v1"
    librosa_version: str
    numpy_version: str
    request_digest: Sha256
    result_digest: Sha256
    plan_digest: Sha256
    reference_audio: AudioAsset
    reference: PeriodicityObservation
    segments: list[SegmentPitchObservation]
    review_required: Literal[True] = True
    note: Literal[
        "Periodicity is not speaker identity or proof of speech; do not apply without review."
    ] = "Periodicity is not speaker identity or proof of speech; do not apply without review."


def _observe(root: Path, audio: AudioAsset) -> PeriodicityObservation:
    """Summarize 1 s windows; require at least two stable, periodic observations."""
    import numpy as np

    if audio.channels != 1 or audio.sample_width_bytes != 2 or audio.sample_rate < 8000:
        raise ValueError("pitch observation requires mono PCM16 at 8 kHz or higher")
    if describe_audio(root, audio.path) != audio:
        raise ValueError("pitch observation input differs from its asset record")
    with wave.open(str(contained_file(root, audio.path)), "rb") as source:
        pcm = source.readframes(source.getnframes())
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float64) / 32768.0
    rate = audio.sample_rate
    values = []
    windows = 0
    for start in range(0, len(samples), rate):
        window = samples[start : start + rate]
        if len(window) < rate // 2:
            continue
        windows += 1
        pitch = compute_f0_median(window, rate)
        if pitch is not None and math.isfinite(pitch) and 65 <= pitch <= 450:
            values.append(float(pitch))
    if len(values) < 2 or len(values) * 2 < windows:
        status, median, deviation = "insufficient_periodicity", None, None
    else:
        median = statistics.median(values)
        deviation = statistics.median(abs(value - median) for value in values) / median
        if deviation > 0.15:
            status, median = "unstable_pitch", None
        else:
            status = "usable_heuristic"
    if describe_audio(root, audio.path) != audio:
        raise ValueError("pitch observation input changed during measurement")
    return PeriodicityObservation(
        status=status,
        windows=windows,
        periodic_windows=len(values),
        median_hz=median,
        median_relative_deviation=deviation,
    )


def prepare_pitch_observations(
    request_root: Path,
    result_root: Path,
    plan: AsymmetricResultPlan,
    fit_roots: list[Path],
    *,
    segment_ids: list[str] | None = None,
) -> PitchObservationReport:
    """Measure verified strict-slot inputs and approved reference, without applying a shift."""
    plan = validate_asymmetric_result_plan(request_root, result_root, plan)
    initial_fits = verify_asymmetric_receipts(request_root, result_root, plan, fit_roots)
    request = validate_request_bundle(request_root)
    allowed = {item.segment_id for item in plan.items}
    selected = segment_ids if segment_ids is not None else [item.segment_id for item in plan.items]
    if not selected or len(selected) != len(set(selected)) or not set(selected) <= allowed:
        raise ValueError("segment IDs must be non-empty, unique and present in the plan")
    reference = _observe(request_root, request.reference.audio)
    segments = []
    for segment_id in selected:
        _, _, root, audio = _input_for_segment(
            request_root, result_root, plan, fit_roots, segment_id
        )
        observation = _observe(root, audio)
        shift = None
        if observation.median_hz is not None and reference.median_hz is not None:
            shift = compute_pitch_correction_semitones(observation.median_hz, reference.median_hz)
        segments.append(
            SegmentPitchObservation(
                segment_id=segment_id,
                input_audio=audio,
                observation=observation,
                proposed_shift_semitones=shift,
            )
        )
    if (
        validate_request_bundle(request_root) != request
        or validate_asymmetric_result_plan(request_root, result_root, plan) != plan
        or verify_asymmetric_receipts(request_root, result_root, plan, fit_roots) != initial_fits
    ):
        raise ValueError("pitch inputs changed during measurement")
    return PitchObservationReport(
        librosa_version=version("librosa"),
        numpy_version=version("numpy"),
        request_digest=digest(request),
        result_digest=plan.result_digest,
        plan_digest=digest(plan),
        reference_audio=request.reference.audio,
        reference=reference,
        segments=segments,
    )


# Opt-in pitch candidates for an already validated bound-slack assembly


class SlackPitchObservation(Contract):
    segment_f0_hz: float
    target_f0_hz: float


class SlackPitchSegment(Contract):
    segment_id: Identifier
    input_audio: AudioAsset
    observation: SlackPitchObservation
    semitones: float
    output: AudioAsset
    backend: Literal["ffmpeg", "cli", "pyrubberband"]
    backend_version: str


class SlackPitchReceipt(Contract):
    record_type: Literal["maya_slack_pitch_timeline"] = "maya_slack_pitch_timeline"
    assembly_digest: Sha256
    input_audio: AudioAsset
    segments: list[SlackPitchSegment]
    output: AudioAsset
    review_required: Literal[True] = True
    note: Literal["Supplied F0 observations and audible corrections require review."] = (
        "Supplied F0 observations and audible corrections require review."
    )


def correct_slack_pitch(
    *,
    assembly_root: Path,
    assembly: SlackAssemblyReceipt,
    observations: dict[str, dict[str, float]],
    destination: Path,
    backend: RubberbandBackend = "cli",
    ffmpeg: str = "ffmpeg",
    rubberband_cli: str = "rubberband",
    timeout_seconds: float = 600,
) -> SlackPitchReceipt:
    """Produce a separately receipted timeline; never move or trim a segment.

    Caller must first validate and assemble the source-bound timeline. F0s are
    supplied observations rather than verified estimates and always need review.
    """
    assembly_root, destination = Path(assembly_root), Path(destination)
    if destination.resolve().is_relative_to(assembly_root.resolve()):
        raise ValueError("pitch destination must be outside the assembly root")
    if read_record(assembly_root / "slack-assembly.json", SlackAssemblyReceipt) != assembly:
        raise ValueError("assembly receipt differs from the verified input")
    if describe_audio(assembly_root, assembly.output.path) != assembly.output:
        raise ValueError("assembly audio differs from its receipt")
    by_id = {p.segment_id: p for p in assembly.placements}
    if len(by_id) != len(assembly.placements) or not observations:
        raise ValueError("pitch observations require unique placements and at least one segment")
    if not set(observations).issubset(by_id):
        raise ValueError("pitch observations refer to an unknown segment")
    normalized = {}
    for segment_id, value in observations.items():
        if not isinstance(value, dict) or set(value) != {"segment_f0_hz", "target_f0_hz"}:
            raise ValueError("pitch observations must contain segment and target F0")
        obs = SlackPitchObservation.model_validate(value)
        if any(not math.isfinite(f0) or f0 <= 0 for f0 in (obs.segment_f0_hz, obs.target_f0_hz)):
            raise ValueError("pitch F0 observations must be finite and positive")
        shift = compute_pitch_correction_semitones(obs.segment_f0_hz, obs.target_f0_hz)
        if shift == 0:
            raise ValueError(f"{segment_id}: pitch difference is within the correction deadband")
        normalized[segment_id] = (obs, shift)
    if assembly.output.channels != 1 or assembly.output.sample_width_bytes != 2:
        raise ValueError("pitch correction requires mono PCM16")
    destination.mkdir(parents=False, exist_ok=False)
    reports = []
    replacements = {}
    with wave.open(str(contained_file(assembly_root, assembly.output.path)), "rb") as source:
        for placement in assembly.placements:
            if placement.segment_id not in normalized:
                continue
            segroot = destination / placement.segment_id
            segroot.mkdir()
            input_path = segroot / "input.wav"
            count = placement.end_sample - placement.start_sample
            source.setpos(placement.start_sample)
            data = source.readframes(count)
            if len(data) != count * 2:
                raise ValueError("assembly was truncated during pitch extraction")
            with wave.open(str(input_path), "wb") as out:
                out.setparams((1, 2, assembly.output.sample_rate, 0, "NONE", "not compressed"))
                out.writeframes(data)
            source_asset = describe_audio(segroot, input_path.name)
            obs, shift = normalized[placement.segment_id]
            transformed = stretch_rubberband(
                audio_root=segroot,
                audio=source_asset,
                destination=destination / f"{placement.segment_id}-corrected",
                tempo=1.0,
                pitch_semitones=shift,
                backend=backend,
                ffmpeg=ffmpeg,
                rubberband_cli=rubberband_cli,
                timeout_seconds=timeout_seconds,
            )
            corrected_root = destination / f"{placement.segment_id}-corrected"
            corrected = describe_audio(corrected_root, transformed.audio.path)
            if (
                corrected != transformed.audio
                or transformed.tempo != 1.0
                or transformed.pitch_semitones != shift
                or corrected.sample_count != count
                or (corrected.sample_rate, corrected.channels, corrected.sample_width_bytes)
                != (source_asset.sample_rate, 1, 2)
            ):
                raise ValueError("pitch candidate changed duration, format, or settings")
            if describe_audio(segroot, source_asset.path) != source_asset:
                raise ValueError("pitch candidate input changed during processing")
            replacements[placement.segment_id] = (corrected_root, corrected)
            reports.append(
                SlackPitchSegment(
                    segment_id=placement.segment_id,
                    input_audio=source_asset.model_copy(
                        update={"path": f"{placement.segment_id}/input.wav"}
                    ),
                    observation=obs,
                    semitones=shift,
                    output=corrected.model_copy(
                        update={"path": f"{placement.segment_id}-corrected/{corrected.path}"}
                    ),
                    backend=transformed.backend,
                    backend_version=transformed.ffmpeg_version,
                )
            )
    with (
        wave.open(str(contained_file(assembly_root, assembly.output.path)), "rb") as source,
        wave.open(str(destination / "speech.wav"), "wb") as output,
    ):
        output.setparams(source.getparams())
        cursor = 0
        for placement in assembly.placements:
            if (
                placement.start_sample < cursor
                or placement.end_sample > assembly.output.sample_count
            ):
                raise ValueError("invalid assembly placement")
            output.writeframesraw(source.readframes(placement.start_sample - cursor))
            length = placement.end_sample - placement.start_sample
            if placement.segment_id in replacements:
                root, corrected = replacements[placement.segment_id]
                source.readframes(length)
                with wave.open(str(contained_file(root, corrected.path)), "rb") as replacement:
                    data = replacement.readframes(length)
                    if len(data) != length * 2:
                        raise ValueError("pitch candidate was truncated")
                    output.writeframesraw(data)
            else:
                output.writeframesraw(source.readframes(length))
            cursor = placement.end_sample
        output.writeframesraw(source.readframes(assembly.output.sample_count - cursor))
    output_asset = describe_audio(destination, "speech.wav")
    if output_asset.sample_count != assembly.output.sample_count:
        raise ValueError("pitch timeline duration changed")
    if (
        describe_audio(assembly_root, assembly.output.path) != assembly.output
        or read_record(assembly_root / "slack-assembly.json", SlackAssemblyReceipt) != assembly
    ):
        raise ValueError("pitch source changed during processing")
    for root, asset in replacements.values():
        if describe_audio(root, asset.path) != asset:
            raise ValueError("pitch candidate changed during timeline assembly")
    report = SlackPitchReceipt(
        assembly_digest=digest(assembly),
        input_audio=assembly.output,
        segments=reports,
        output=output_asset,
    )
    write_record_new(destination / "slack-pitch.json", report)
    return report


# Match a finished speech track to a speaker reference without changing speed


class VoiceMatchPolicy(Contract):
    peak_ceiling_dbfs: Annotated[float, Field(ge=-12.0, le=0.0)] = -1.0
    max_global_shift_semitones: Annotated[float, Field(ge=0.0, le=6.0)] = 3.0


class VoiceMatchPassage(Contract):
    segment_id: Identifier
    before_f0_hz: float
    after_f0_hz: float
    before_rms_dbfs: float
    after_rms_dbfs: float
    before_peak_dbfs: float
    after_peak_dbfs: float
    gain_db: float
    limited_samples: int


class VoiceMatchReceipt(Versioned):
    record_type: Literal["maya_voice_match"] = "maya_voice_match"
    track_input: AudioAsset
    reference: FileAsset
    output_audio: AudioAsset
    target_f0_hz: float
    target_rms_dbfs: float
    reference_peak_dbfs: float
    global_pitch_shift_semitones: float
    policy: VoiceMatchPolicy
    passages: list[VoiceMatchPassage]
    speed_changed: bool = False
    notes: list[str]


def _db(value: float) -> float:
    return 20 * math.log10(value) if value > 0 else float("-inf")


def _f0(values, rate: int) -> float:
    import numpy as np
    import parselmouth

    sound = parselmouth.Sound(values.astype(np.float64), sampling_frequency=rate)
    frequencies = sound.to_pitch(time_step=0.01, pitch_floor=60, pitch_ceiling=400).selected_array[
        "frequency"
    ]
    frequencies = frequencies[np.isfinite(frequencies) & (frequencies > 0)]
    return float(np.median(frequencies)) if frequencies.size else 0.0


def _read(path: Path, rate: int):
    import librosa
    import numpy as np
    import soundfile as sf

    values, source_rate = sf.read(path, dtype="float32", always_2d=False)
    if values.ndim > 1:
        values = values.mean(axis=1)
    if source_rate != rate:
        values = librosa.resample(values, orig_sr=source_rate, target_sr=rate)
    return np.asarray(values, dtype=np.float32)


def match_voice(
    track_root: Path,
    reference_path: Path,
    destination: Path,
    policy: VoiceMatchPolicy,
) -> VoiceMatchReceipt:
    """Apply one global pitch shift and per-passage loudness gain.

    The reference supplies the target median F0 and RMS. Each passage receives the
    same global pitch transform; only gain is per-passage. Sample count and speed do
    not change. Pitch shifting can alter texture and requires listening review.
    """
    import librosa
    import numpy as np
    import soundfile as sf

    timeline = read_timeline_track(track_root)
    if destination.exists() or destination.is_symlink():
        raise ValueError("voice-match destination already exists")
    if destination.resolve().is_relative_to(track_root.resolve()):
        raise ValueError("voice-match must not modify the source track")
    audio = describe_audio(track_root, timeline.track.path)
    reference_asset = describe_file(reference_path.parent, reference_path.name)
    source = _read(track_root / timeline.track.path, timeline.sample_rate)
    reference = _read(reference_path, timeline.sample_rate)
    target_f0 = _f0(reference, timeline.sample_rate)
    target_rms = _db(math.sqrt(float(np.mean(reference**2))))
    reference_peak = _db(float(np.max(np.abs(reference))))
    if target_f0 <= 0:
        raise ValueError("reference has no measurable voiced pitch")
    passage_f0 = []
    for row in timeline.placements:
        passage_f0.append(
            _f0(source[row.excerpt_start_sample : row.excerpt_end_sample], timeline.sample_rate)
        )
    global_f0 = float(np.median([value for value in passage_f0 if value > 0]))
    shift = 12 * math.log2(target_f0 / global_f0)
    shift = max(-policy.max_global_shift_semitones, min(policy.max_global_shift_semitones, shift))
    shifted = source
    if abs(shift) >= 0.05:
        shifted = librosa.effects.pitch_shift(source, sr=timeline.sample_rate, n_steps=shift)
        shifted = (
            shifted[: len(source)]
            if len(shifted) >= len(source)
            else np.pad(shifted, (0, len(source) - len(shifted)))
        )
    output = np.zeros_like(shifted)
    ceiling = 10 ** (policy.peak_ceiling_dbfs / 20)
    passages = []
    for row in timeline.placements:
        start = row.excerpt_start_sample
        end = row.excerpt_end_sample
        segment = shifted[start:end].copy()
        before_f0 = _f0(segment, timeline.sample_rate)
        before_rms = _db(math.sqrt(float(np.mean(segment**2))))
        before_peak = _db(float(np.max(np.abs(segment))))
        gain_db = target_rms - before_rms
        segment = segment * (10 ** (gain_db / 20))
        limited = int(np.sum(np.abs(segment) > ceiling))
        segment = np.clip(segment, -ceiling, ceiling)
        output[start:end] = segment
        passages.append(
            VoiceMatchPassage(
                segment_id=row.segment_id,
                before_f0_hz=before_f0,
                after_f0_hz=_f0(segment, timeline.sample_rate),
                before_rms_dbfs=before_rms,
                after_rms_dbfs=_db(math.sqrt(float(np.mean(segment**2)))),
                before_peak_dbfs=before_peak,
                after_peak_dbfs=_db(float(np.max(np.abs(segment)))),
                gain_db=gain_db,
                limited_samples=limited,
            )
        )
    destination.mkdir(parents=True, exist_ok=False)
    try:
        sf.write(destination / "speech.wav", output, timeline.sample_rate, subtype="PCM_16")
        (destination / "subtitles.en.srt").write_bytes(
            (track_root / timeline.subtitles.path).read_bytes()
        )
        receipt = VoiceMatchReceipt(
            schema_version="1.0",
            track_input=audio,
            reference=reference_asset,
            output_audio=describe_audio(destination, "speech.wav"),
            target_f0_hz=target_f0,
            target_rms_dbfs=target_rms,
            reference_peak_dbfs=reference_peak,
            global_pitch_shift_semitones=shift,
            policy=policy,
            passages=passages,
            notes=[
                "One global pitch shift is applied; gain is per passage.",
                "Speed and duration are unchanged.",
                "Pitch shifting can alter vocal texture and requires listening review.",
            ],
        )
        if receipt.output_audio.sample_count != audio.sample_count:
            raise ValueError("voice match changed the sample count")
        write_record_new(destination / "voice-match.json", receipt)
        return receipt
    except BaseException:
        import shutil

        shutil.rmtree(destination, ignore_errors=True)
        raise
