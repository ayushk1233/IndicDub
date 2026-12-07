"""Source-bound, review-only assembly of mixed-attempt speech with measured Rubber Band fit."""

import math
import wave
from decimal import ROUND_FLOOR, Decimal
from pathlib import Path
from typing import Literal

from maya_dub.bundles.io import (
    contained_file,
    describe_audio,
    validate_request_bundle,
    write_record_new,
)
from maya_dub.contracts import AudioAsset, Contract, Identifier, Sha256, digest
from maya_dub.retry_worker import validate_mixed_result
from maya_dub.rubberband import RubberbandBackend, stretch_rubberband
from maya_dub.slack_placement import (
    SamplePlacement,
    SlackEvidence,
    _sample,
    check_slack_placements,
    observe_slack,
    validate_slack_observation,
)
from maya_dub.speech_activity import SpeechActivityResult
from maya_dub.timeline import _zeros


class MixedSlackPlacement(Contract):
    segment_id: Identifier
    origin: Literal["source_result", "target_retry"]
    audio_sha256: Sha256
    start_sample: int
    end_sample: int
    source_audio_sha256: Sha256 | None = None
    tempo: float = 1.0
    transformation: Literal["unchanged", "ffmpeg", "cli", "pyrubberband"] = "unchanged"
    backend_version: str | None = None


class MixedSlackReceipt(Contract):
    record_type: Literal["maya_mixed_slack_diagnostic"] = "maya_mixed_slack_diagnostic"
    schema_version: Literal["1.0"] = "1.0"
    request_digest: Sha256
    mixed_manifest_digest: Sha256
    vad_observation_sha256: Sha256
    excerpt_audio_sha256: Sha256
    placements: list[MixedSlackPlacement]
    output: AudioAsset
    review_required: Literal[True] = True
    note: str = "Unstretched diagnostic; VAD timing and content require review."


class MixedSlackMasterReceipt(Contract):
    record_type: Literal["maya_mixed_slack_master_diagnostic"] = (
        "maya_mixed_slack_master_diagnostic"
    )
    schema_version: Literal["1.0"] = "1.0"
    timeline_digest: Sha256
    fade_digest: Sha256
    master_digest: Sha256
    output: AudioAsset
    review_required: Literal[True] = True


def _find_segment_onset_sample(
    segment,
    activity: SpeechActivityResult,
    origin: float,
    rate: int,
    previous_end: int,
) -> int:
    island = next(
        (
            interval
            for interval in activity.intervals
            if interval.end > segment.start_seconds and interval.start < segment.slot_end_seconds
        ),
        None,
    )
    if island is None:
        raise ValueError(f"{segment.segment_id}: no observed source speech onset")
    onset = max(segment.start_seconds, island.start)
    return max(_sample(onset, origin, rate, ceiling=True), previous_end)


def _measure_mixed_stretch(
    *,
    audio_root: Path,
    audio: AudioAsset,
    segment_id: str,
    start_sample: int,
    budget_end_sample: int,
    low_tempo: float,
    high_tempo: float,
    fit_root: Path,
    backend: RubberbandBackend,
    ffmpeg: str,
    rubberband_cli: str,
    timeout_seconds: float,
) -> tuple[Path, AudioAsset, float, Literal["ffmpeg", "cli", "pyrubberband"], str]:
    capacity = budget_end_sample - start_sample
    needed = audio.sample_count / capacity
    if needed > high_tempo + 1e-12:
        raise ValueError(
            f"{segment_id}: required tempo {needed:.4f} exceeds ceiling {high_tempo:.4f}"
        )
    tempo = max(needed, low_tempo)
    fit_root.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 7):
        attempt_dir = fit_root / f"attempt-{attempt:02d}"
        stretched = stretch_rubberband(
            audio_root=audio_root,
            audio=audio,
            destination=attempt_dir,
            tempo=tempo,
            backend=backend,
            ffmpeg=ffmpeg,
            rubberband_cli=rubberband_cli,
            timeout_seconds=timeout_seconds,
        )
        observed = describe_audio(attempt_dir, stretched.audio.path)
        if (
            observed != stretched.audio
            or stretched.tempo != tempo
            or stretched.pitch_semitones != 0.0
            or not stretched.ffmpeg_version
            or (observed.sample_rate, observed.channels, observed.sample_width_bytes)
            != (audio.sample_rate, audio.channels, audio.sample_width_bytes)
        ):
            raise ValueError(
                f"{segment_id}: measured candidate differs from planned transformation"
            )
        if start_sample + observed.sample_count <= budget_end_sample:
            return attempt_dir, observed, tempo, stretched.backend, stretched.ffmpeg_version
        next_tempo = min(high_tempo, round(tempo + 0.005, 6))
        if next_tempo <= tempo + 1e-9:
            break
        tempo = next_tempo
    raise ValueError(f"{segment_id}: measured candidate exceeds source-bound slack")


def _validate_mixed_slack_inputs(
    mixed_root: Path,
    job: Path,
    activity: SpeechActivityResult,
    evidence: SlackEvidence,
    derived_root: Path | None,
):
    manifest = validate_mixed_result(mixed_root)
    request_root = mixed_root / "target_request"
    request = validate_request_bundle(request_root)
    validate_slack_observation(request_root, job, activity, evidence, derived_root=derived_root)
    if not manifest.segments:
        raise ValueError("no mixed segments to assemble")
    sources: list[tuple[Path, AudioAsset]] = []
    for item in manifest.segments:
        root = mixed_root / ("source_result" if item.origin == "source_result" else "retry")
        if describe_audio(root, item.audio.path) != item.audio:
            raise ValueError(f"{item.segment_id}: mixed audio differs from verified identity")
        sources.append((root, item.audio))
    rate = sources[0][1].sample_rate
    if rate <= 0:
        raise ValueError("candidate sample rate must be positive")
    for _, audio in sources:
        if (audio.sample_rate, audio.channels, audio.sample_width_bytes) != (rate, 1, 2):
            raise ValueError("mixed audio must have one common mono PCM16 format")
    return manifest, request, sources, rate


def assemble_mixed_slack(
    mixed_root: Path,
    job: Path,
    activity: SpeechActivityResult,
    destination: Path,
    *,
    derived_root: Path | None = None,
    max_speed: float = 1.18,
    backend: RubberbandBackend = "auto",
    ffmpeg: str = "ffmpeg",
    rubberband_cli: str = "rubberband",
    timeout_seconds: float = 600,
) -> MixedSlackReceipt:
    """Place verified mixed WAVs at source onsets; stretch bounded overflows via Rubber Band.

    Overflowing passages up to ``max_speed`` (default 1.18x, after source-bound
    slack borrowing) are stretched via ``stretch_rubberband``, measured for exact
    sample counts, and checked against source VAD bounds. Passages exceeding
    ``max_speed`` or adjacent tempo continuity fail without clipping.
    """
    mixed_root, job, destination = map(Path, (mixed_root, job, destination))
    if not math.isfinite(max_speed) or not 1.0 <= max_speed <= 1.18:
        raise ValueError("max_speed must be finite and between 1.0 and 1.18")
    roots = [mixed_root, job, *([Path(derived_root)] if derived_root else [])]
    if any(destination.resolve().is_relative_to(root.resolve()) for root in roots):
        raise ValueError("mixed slack destination must be outside input roots")
    request_root = mixed_root / "target_request"
    evidence = observe_slack(request_root, job, activity, derived_root=derived_root)
    manifest, request, sources, rate = _validate_mixed_slack_inputs(
        mixed_root, job, activity, evidence, derived_root
    )
    if activity.sample_count * rate % activity.sample_rate:
        raise ValueError("excerpt length cannot be represented at candidate sample rate")
    total = activity.sample_count * rate // activity.sample_rate
    origin = request.source.excerpt.start_seconds

    # Pre-check feasibility before creating destination so infeasible plans leave no output.
    pre_end = 0
    pre_tempo: float | None = None
    for segment, observation, (_, audio) in zip(
        request.segments.segments, evidence.observations, sources, strict=True
    ):
        start = _find_segment_onset_sample(segment, activity, origin, rate, pre_end)
        slot_end = _sample(segment.slot_end_seconds, origin, rate)
        max_borrow = int(
            (Decimal(str(observation.max_candidate_borrow_seconds)) * rate).to_integral_value(
                rounding=ROUND_FLOOR
            )
        )
        capacity = slot_end + max_borrow - start
        if start >= slot_end or capacity <= 0:
            raise ValueError(f"{segment.segment_id}: no available source-bound slot capacity")
        if audio.sample_count <= capacity:
            tempo = 1.0
            if pre_tempo is not None and pre_tempo - tempo > 0.1 + 1e-12:
                raise ValueError(f"{segment.segment_id}: natural speed exceeds tempo continuity")
            pre_end = start + audio.sample_count
        else:
            needed = audio.sample_count / capacity
            low = max(1.0, pre_tempo - 0.1) if pre_tempo is not None else 1.0
            high = min(max_speed, pre_tempo + 0.1) if pre_tempo is not None else max_speed
            if needed > high + 1e-12:
                raise ValueError(
                    f"{segment.segment_id}: required tempo {needed:.4f} exceeds ceiling {high:.4f}"
                )
            tempo = max(needed, low)
            pre_end = start + math.ceil(audio.sample_count / tempo)
        pre_tempo = tempo

    destination.mkdir(parents=False, exist_ok=False)
    placed: list[tuple[Path, AudioAsset, MixedSlackPlacement]] = []
    sample_placements: list[SamplePlacement] = []
    cursor = 0
    previous_tempo: float | None = None
    for segment, observation, item, (source_root, source_audio) in zip(
        request.segments.segments, evidence.observations, manifest.segments, sources, strict=True
    ):
        start = _find_segment_onset_sample(segment, activity, origin, rate, cursor)
        slot_end = _sample(segment.slot_end_seconds, origin, rate)
        max_borrow = int(
            (Decimal(str(observation.max_candidate_borrow_seconds)) * rate).to_integral_value(
                rounding=ROUND_FLOOR
            )
        )
        budget_end = slot_end + max_borrow
        capacity = budget_end - start
        if start >= slot_end or capacity <= 0:
            raise ValueError(f"{segment.segment_id}: no available source-bound slot capacity")
        if source_audio.sample_count <= capacity and (
            previous_tempo is None or previous_tempo - 1.0 <= 0.1 + 1e-12
        ):
            placed_root, placed_audio = source_root, source_audio
            tempo = 1.0
            transformation: Literal["unchanged", "ffmpeg", "cli", "pyrubberband"] = "unchanged"
            backend_version: str | None = None
            source_sha: Sha256 | None = None
        else:
            low = max(1.0, previous_tempo - 0.1) if previous_tempo is not None else 1.0
            high = min(max_speed, previous_tempo + 0.1) if previous_tempo is not None else max_speed
            placed_root, placed_audio, tempo, transformation, backend_version = (
                _measure_mixed_stretch(
                    audio_root=source_root,
                    audio=source_audio,
                    segment_id=segment.segment_id,
                    start_sample=start,
                    budget_end_sample=budget_end,
                    low_tempo=low,
                    high_tempo=high,
                    fit_root=destination / "fits" / segment.segment_id,
                    backend=backend,
                    ffmpeg=ffmpeg,
                    rubberband_cli=rubberband_cli,
                    timeout_seconds=timeout_seconds,
                )
            )
            source_sha = source_audio.sha256
        end = start + placed_audio.sample_count
        cursor = end
        previous_tempo = tempo
        sample_placements.append(SamplePlacement(segment.segment_id, start, end))
        placed.append(
            (
                placed_root,
                placed_audio,
                MixedSlackPlacement(
                    segment_id=segment.segment_id,
                    origin=item.origin,
                    audio_sha256=placed_audio.sha256,
                    start_sample=start,
                    end_sample=end,
                    source_audio_sha256=source_sha,
                    tempo=tempo,
                    transformation=transformation,
                    backend_version=backend_version,
                ),
            )
        )

    checked = check_slack_placements(
        request_root,
        job,
        activity,
        evidence,
        sample_rate=rate,
        placements=tuple(sample_placements),
        derived_root=derived_root,
    )
    path = destination / "speech.wav"
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        write_cursor = 0
        for placed_root, placed_audio, placement in placed:
            _zeros(output, placement.start_sample - write_cursor, 2)
            with wave.open(str(contained_file(placed_root, placed_audio.path)), "rb") as src:
                while chunk := src.readframes(65536):
                    output.writeframesraw(chunk)
            write_cursor = placement.end_sample
        _zeros(output, total - write_cursor, 2)
    asset = describe_audio(destination, "speech.wav")
    if (asset.sample_rate, asset.channels, asset.sample_width_bytes, asset.sample_count) != (
        rate,
        1,
        2,
        total,
    ):
        raise ValueError("mixed slack track format or length changed")
    with wave.open(str(path), "rb") as output:
        read_cursor = 0
        for placed_root, placed_audio, placement in placed:
            gap = placement.start_sample - read_cursor
            while gap:
                count = min(gap, 65536)
                if output.readframes(count) != b"\x00\x00" * count:
                    raise ValueError("mixed slack gap is not silent")
                gap -= count
            with wave.open(str(contained_file(placed_root, placed_audio.path)), "rb") as src:
                while chunk := src.readframes(65536):
                    if output.readframes(len(chunk) // 2) != chunk:
                        raise ValueError("mixed slack PCM differs from verified input")
            read_cursor = placement.end_sample
        gap = total - read_cursor
        while gap:
            count = min(gap, 65536)
            if output.readframes(count) != b"\x00\x00" * count:
                raise ValueError("mixed slack tail is not silent")
            gap -= count
    if (
        validate_mixed_result(mixed_root) != manifest
        or describe_audio(destination, "speech.wav") != asset
    ):
        raise ValueError("mixed slack inputs or output changed during assembly")
    validate_slack_observation(request_root, job, activity, evidence, derived_root=derived_root)
    for placed_root, placed_audio, _ in placed:
        if describe_audio(placed_root, placed_audio.path) != placed_audio:
            raise ValueError("placed audio changed during mixed slack assembly")
    any_stretched = any(p.transformation != "unchanged" for _, _, p in placed)
    note = (
        "Measured Rubber Band fit diagnostic; VAD timing and content require review."
        if any_stretched
        else "Unstretched diagnostic; VAD timing and content require review."
    )
    receipt = MixedSlackReceipt(
        request_digest=manifest.target_request_digest,
        mixed_manifest_digest=digest(manifest),
        vad_observation_sha256=checked.vad_observation_sha256,
        excerpt_audio_sha256=checked.excerpt_audio_sha256,
        placements=[p for _, _, p in placed],
        output=asset,
        note=note,
    )
    write_record_new(destination / "mixed-slack.json", receipt)
    return receipt


def finalize_mixed_slack(
    mixed_root: Path,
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
    consistent_passages: bool = False,
    target_f0_hz: float | None = None,
) -> MixedSlackMasterReceipt:
    """Assemble and master a source-bound mixed result (with bounded Rubber Band fit)."""
    from maya_dub.mixer import master_dub_mix
    from maya_dub.slack_assembly import SlackAssemblyPlacement, fade_vocal_edges

    destination, vocals_wav, ambient_wav = map(Path, (destination, vocals_wav, ambient_wav))
    roots = [Path(mixed_root), Path(job), vocals_wav.parent, ambient_wav.parent]
    if derived_root is not None:
        roots.append(Path(derived_root))
    if any(destination.resolve().is_relative_to(root.resolve()) for root in roots):
        raise ValueError("mixed master destination must be outside input roots")
    destination.mkdir(parents=False, exist_ok=False)
    timeline = assemble_mixed_slack(
        mixed_root,
        job,
        activity,
        destination / "timeline",
        derived_root=derived_root,
        max_speed=max_speed,
        backend=backend,
        ffmpeg=ffmpeg,
        rubberband_cli=rubberband_cli,
        timeout_seconds=timeout_seconds,
    )
    placements = [
        SlackAssemblyPlacement(
            segment_id=p.segment_id,
            audio_sha256=p.audio_sha256,
            start_sample=p.start_sample,
            end_sample=p.end_sample,
        )
        for p in timeline.placements
    ]
    fade_source_root = destination / "timeline"
    fade_source_audio = timeline.output
    if consistent_passages:
        from maya_dub.mixer import apply_timeline_consistency

        consistent_root = destination / "consistent-timeline"
        fade_source_audio, _ = apply_timeline_consistency(
            source_root=fade_source_root,
            source=fade_source_audio,
            placements=[(p.segment_id, p.start_sample, p.end_sample) for p in timeline.placements],
            reference_vocals_wav=vocals_wav,
            destination=consistent_root,
            target_f0_hz=target_f0_hz,
            backend=backend,
            ffmpeg=ffmpeg,
            rubberband_cli=rubberband_cli,
            timeout_seconds=timeout_seconds,
        )
        fade_source_root = consistent_root
        placements = [
            SlackAssemblyPlacement(
                segment_id=p.segment_id,
                audio_sha256=fade_source_audio.sha256,
                start_sample=p.start_sample,
                end_sample=p.end_sample,
            )
            for p in timeline.placements
        ]
    fades = fade_vocal_edges(
        source_root=fade_source_root,
        source=fade_source_audio,
        placements=placements,
        destination=destination / "vocal-fades",
    )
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
                p.start_sample / timeline.output.sample_rate,
                p.end_sample / timeline.output.sample_rate,
            )
            for p in timeline.placements
        ],
        constant_ambient=True,
        ffmpeg=ffmpeg,
        timeout_seconds=timeout_seconds,
    )
    if digest(validate_mixed_result(mixed_root)) != timeline.mixed_manifest_digest:
        raise ValueError("mixed result changed during mastering")
    if describe_audio(destination / "timeline", timeline.output.path) != timeline.output:
        raise ValueError("mixed timeline changed during mastering")
    if describe_audio(destination / "vocal-fades", fades.output.path) != fades.output:
        raise ValueError("mixed faded audio changed during mastering")
    receipt = MixedSlackMasterReceipt(
        timeline_digest=digest(timeline),
        fade_digest=digest(fades),
        master_digest=digest(master),
        output=master.output.model_copy(update={"path": f"master/{master.output.path}"}),
    )
    write_record_new(destination / "mixed-slack-master.json", receipt)
    return receipt
