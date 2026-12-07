"""Review-only PCM assembly for a source-bound slack proposal."""

import math
import wave
from pathlib import Path
from typing import Literal

from maya_dub.asymmetric_fit import AsymmetricResultPlan, SlackAsymmetricResultPlan
from maya_dub.bundles.io import contained_file, describe_audio, read_record, write_record_new
from maya_dub.contracts import AudioAsset, Contract, Identifier, Sha256, digest
from maya_dub.slack_placement import (
    BoundSlackProposal,
    MeasuredSlackCandidate,
    SlackEvidence,
    propose_bound_slack_placements,
)
from maya_dub.source_slack_fit_plan import (
    SourceSlackFitPlan,
    SourceSlackMeasuredReceipt,
    verify_source_slack_receipts,
)
from maya_dub.speech_activity import SpeechActivityResult
from maya_dub.timeline import _zeros


class SlackAssemblyPlacement(Contract):
    segment_id: Identifier
    audio_sha256: Sha256
    start_sample: int
    end_sample: int


class SlackAssemblyReceipt(Contract):
    record_type: Literal["maya_slack_diagnostic_assembly"] = "maya_slack_diagnostic_assembly"
    schema_version: Literal["1.0"] = "1.0"
    request_digest: Sha256
    result_digest: Sha256
    fit_plan_digest: Sha256 | None
    excerpt_audio_sha256: Sha256
    vad_observation_sha256: Sha256
    placements: list[SlackAssemblyPlacement]
    output: AudioAsset
    review_required: Literal[True] = True
    note: Literal["Diagnostic only: VAD may miss speech; content and timing require review."] = (
        "Diagnostic only: VAD may miss speech; content and timing require review."
    )


def assemble_bound_slack_track(
    request_root: Path,
    result_root: Path,
    job: Path,
    activity: SpeechActivityResult,
    evidence: SlackEvidence,
    candidates: tuple[MeasuredSlackCandidate, ...],
    proposal: BoundSlackProposal,
    destination: Path,
    *,
    plan: AsymmetricResultPlan | SlackAsymmetricResultPlan | None = None,
    fit_roots: tuple[Path, ...] = (),
    derived_root: Path | None = None,
) -> SlackAssemblyReceipt:
    """Write and verify the exact PCM proposal; this does not approve the dub."""

    def rebuild() -> BoundSlackProposal:
        return propose_bound_slack_placements(
            request_root,
            result_root,
            job,
            activity,
            evidence,
            candidates,
            plan=plan,
            fit_roots=fit_roots,
            derived_root=derived_root,
        )

    if rebuild() != proposal:
        raise ValueError("slack proposal differs from validated current inputs")
    roots = [request_root, result_root, job, *fit_roots, *(c.audio_root for c in candidates)]
    if derived_root is not None:
        roots.append(derived_root)
    if any(destination.resolve().is_relative_to(root.resolve()) for root in roots):
        raise ValueError("slack assembly destination must be outside input roots")
    checked = proposal.proposal.placement_check
    rate = checked.sample_rate
    # The source VAD covers the exact full excerpt and therefore sets its length.
    # Compute duration in samples without rounding beyond the verified coverage.
    if activity.sample_count * rate % activity.sample_rate:
        raise ValueError("excerpt length cannot be represented exactly at candidate sample rate")
    timeline_samples = activity.sample_count * rate // activity.sample_rate
    destination.mkdir(parents=False, exist_ok=False)
    output_path = destination / "speech.wav"
    with wave.open(str(output_path), "wb") as output:
        output.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        cursor = 0
        for placement, candidate in zip(checked.placements, candidates, strict=True):
            _zeros(output, placement.start_sample - cursor, 2)
            with wave.open(
                str(contained_file(candidate.audio_root, candidate.audio.path)), "rb"
            ) as source:
                if source.getparams()[:4] != (1, 2, rate, candidate.audio.sample_count):
                    raise ValueError("candidate WAV header changed during assembly")
                while data := source.readframes(65536):
                    output.writeframesraw(data)
            cursor = placement.end_sample
        _zeros(output, timeline_samples - cursor, 2)
    asset = describe_audio(destination, output_path.name)
    if (asset.sample_rate, asset.channels, asset.sample_width_bytes, asset.sample_count) != (
        rate,
        1,
        2,
        timeline_samples,
    ):
        raise ValueError("assembled track format or duration differs from source excerpt")
    with wave.open(str(output_path), "rb") as assembled:
        cursor = 0
        for placement, candidate in zip(checked.placements, candidates, strict=True):
            remaining = placement.start_sample - cursor
            while remaining:
                count = min(remaining, 65536)
                if assembled.readframes(count) != b"\x00\x00" * count:
                    raise ValueError("assembled gap is not silent")
                remaining -= count
            with wave.open(
                str(contained_file(candidate.audio_root, candidate.audio.path)), "rb"
            ) as source:
                while expected := source.readframes(65536):
                    if assembled.readframes(len(expected) // 2) != expected:
                        raise ValueError("assembled PCM differs from bound candidate")
            cursor = placement.end_sample
        remaining = timeline_samples - cursor
        while remaining:
            count = min(remaining, 65536)
            if assembled.readframes(count) != b"\x00\x00" * count:
                raise ValueError("assembled gap is not silent")
            remaining -= count
    if rebuild() != proposal or describe_audio(destination, output_path.name) != asset:
        raise ValueError("slack assembly inputs or track changed during processing")
    receipt = SlackAssemblyReceipt(
        request_digest=proposal.request_digest,
        result_digest=proposal.result_digest,
        fit_plan_digest=proposal.fit_plan_digest,
        excerpt_audio_sha256=checked.excerpt_audio_sha256,
        vad_observation_sha256=checked.vad_observation_sha256,
        placements=[
            SlackAssemblyPlacement(
                segment_id=p.segment_id,
                audio_sha256=c.audio.sha256,
                start_sample=p.start_sample,
                end_sample=p.end_sample,
            )
            for p, c in zip(checked.placements, candidates, strict=True)
        ],
        output=asset,
    )
    write_record_new(destination / "slack-assembly.json", receipt)
    return receipt


def assemble_source_slack_track(
    request_root: Path,
    result_root: Path,
    job: Path,
    activity: SpeechActivityResult,
    evidence: SlackEvidence,
    plan: SourceSlackFitPlan,
    fit_roots: tuple[Path, ...],
    destination: Path,
    *,
    derived_root: Path | None = None,
) -> SlackAssemblyReceipt:
    """Assemble verified, measured source-slack candidates for human review."""
    from maya_dub.bundles.io import read_record
    from maya_dub.contracts import digest

    roots = (request_root, result_root, job, *fit_roots, *([derived_root] if derived_root else []))
    if any(destination.resolve().is_relative_to(root.resolve()) for root in roots):
        raise ValueError("slack assembly destination must be outside input roots")
    verified, checked = verify_source_slack_receipts(
        request_root,
        result_root,
        job,
        activity,
        evidence,
        plan,
        list(fit_roots),
        derived_root=derived_root,
    )
    receipt_roots = {
        read_record(
            root / "source-slack-measured.json", SourceSlackMeasuredReceipt
        ).segment_id: root
        for root in fit_roots
    }
    rate = checked.sample_rate
    if activity.sample_count * rate % activity.sample_rate:
        raise ValueError("excerpt length cannot be represented exactly at candidate sample rate")
    timeline_samples = activity.sample_count * rate // activity.sample_rate
    destination.mkdir(parents=False, exist_ok=False)
    output_path = destination / "speech.wav"
    with wave.open(str(output_path), "wb") as output:
        output.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        cursor = 0
        for placement in checked.placements:
            item = verified[placement.segment_id]
            root = (
                result_root
                if item.transformation == "unchanged"
                else receipt_roots[item.segment_id]
            )
            _zeros(output, placement.start_sample - cursor, 2)
            with wave.open(str(contained_file(root, item.output_audio.path)), "rb") as source:
                if source.getparams()[:4] != (1, 2, rate, item.output_audio.sample_count):
                    raise ValueError("candidate WAV header changed during assembly")
                while data := source.readframes(65536):
                    output.writeframesraw(data)
            cursor = placement.end_sample
        _zeros(output, timeline_samples - cursor, 2)
    asset = describe_audio(destination, output_path.name)
    if (asset.sample_rate, asset.channels, asset.sample_width_bytes, asset.sample_count) != (
        rate,
        1,
        2,
        timeline_samples,
    ):
        raise ValueError("assembled track format or duration differs from source excerpt")
    with wave.open(str(output_path), "rb") as assembled:
        cursor = 0
        for placement in checked.placements:
            item = verified[placement.segment_id]
            root = (
                result_root
                if item.transformation == "unchanged"
                else receipt_roots[item.segment_id]
            )
            remaining = placement.start_sample - cursor
            while remaining:
                count = min(remaining, 65536)
                if assembled.readframes(count) != b"\x00\x00" * count:
                    raise ValueError("assembled gap is not silent")
                remaining -= count
            with wave.open(str(contained_file(root, item.output_audio.path)), "rb") as source:
                while expected := source.readframes(65536):
                    if assembled.readframes(len(expected) // 2) != expected:
                        raise ValueError("assembled PCM differs from measured candidate")
            cursor = placement.end_sample
        remaining = timeline_samples - cursor
        while remaining:
            count = min(remaining, 65536)
            if assembled.readframes(count) != b"\x00\x00" * count:
                raise ValueError("assembled gap is not silent")
            remaining -= count
    after = verify_source_slack_receipts(
        request_root,
        result_root,
        job,
        activity,
        evidence,
        plan,
        list(fit_roots),
        derived_root=derived_root,
    )
    if after != (verified, checked) or describe_audio(destination, output_path.name) != asset:
        raise ValueError("slack assembly inputs or track changed during processing")
    report = SlackAssemblyReceipt(
        request_digest=plan.request_digest,
        result_digest=plan.result_digest,
        fit_plan_digest=digest(plan),
        excerpt_audio_sha256=checked.excerpt_audio_sha256,
        vad_observation_sha256=checked.vad_observation_sha256,
        placements=[
            SlackAssemblyPlacement(
                segment_id=p.segment_id,
                audio_sha256=verified[p.segment_id].output_audio.sha256,
                start_sample=p.start_sample,
                end_sample=p.end_sample,
            )
            for p in checked.placements
        ],
        output=asset,
    )
    write_record_new(destination / "slack-assembly.json", report)
    return report


# Apply and record fades at verified passage edges.


class VocalFadeReceipt(Contract):
    """Keep the verified source and the separately transformed output distinct."""

    source: AudioAsset
    output: AudioAsset
    fade_ms: float
    placements: list[SlackAssemblyPlacement]
    review_required: bool = True


def fade_vocal_edges(
    *,
    source_root: Path,
    source: AudioAsset,
    placements: list[SlackAssemblyPlacement],
    destination: Path,
    fade_ms: float = 65.0,
) -> VocalFadeReceipt:
    """Fade each placement against the underlying mix without moving PCM samples.

    This does not overlap adjacent voices or alter the verified assembly. Very
    short clips use at most half their duration at each edge. Listening review
    remains necessary because fades can soften speech onsets and endings.
    """

    import numpy as np

    if not math.isfinite(fade_ms) or not 50 <= fade_ms <= 80:
        raise ValueError("fade_ms must be finite and between 50 and 80")
    if source.channels != 1 or source.sample_width_bytes != 2:
        raise ValueError("vocal fades require mono PCM16")
    if destination.resolve().is_relative_to(source_root.resolve()):
        raise ValueError("fade destination must be outside source root")
    if describe_audio(source_root, source.path) != source:
        raise ValueError("vocal fade input differs from its asset record")
    cursor = 0
    for placement in placements:
        if not cursor <= placement.start_sample < placement.end_sample <= source.sample_count:
            raise ValueError("fade placements must be ordered, non-overlapping and in bounds")
        cursor = placement.end_sample
    with wave.open(str(contained_file(source_root, source.path)), "rb") as wav:
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").copy()
    fade_samples = max(1, round(source.sample_rate * fade_ms / 1000))
    for placement in placements:
        start, end = placement.start_sample, placement.end_sample
        length = min(fade_samples, (end - start) // 2)
        if length:
            curve = np.linspace(0.0, 1.0, length, endpoint=True)
            samples[start : start + length] = np.rint(samples[start : start + length] * curve)
            samples[end - length : end] = np.rint(samples[end - length : end] * curve[::-1])
    destination.mkdir(parents=False, exist_ok=False)
    output_path = destination / "faded.wav"
    with wave.open(str(output_path), "wb") as wav:
        wav.setparams((1, 2, source.sample_rate, 0, "NONE", "not compressed"))
        wav.writeframes(samples.astype("<i2").tobytes())
    output = describe_audio(destination, output_path.name)
    if output.sample_count != source.sample_count:
        raise ValueError("vocal fade changed the timeline duration")
    if describe_audio(source_root, source.path) != source:
        raise ValueError("vocal fade input changed during processing")
    receipt = VocalFadeReceipt(source=source, output=output, fade_ms=fade_ms, placements=placements)
    write_record_new(destination / "vocal-fades.json", receipt)
    return receipt


class CrossfadeBoundary(Contract):
    """Sample-accurate metadata for one overlapping vocal crossfade."""

    outgoing_segment_id: Identifier
    incoming_segment_id: Identifier
    start_sample: int
    end_sample: int
    overlap_samples: int
    duration_ms: float


class VocalCrossfadeReceipt(Contract):
    """Structured receipt for opt-in overlapping vocal crossfades after verified assembly."""

    record_type: Literal["maya_vocal_crossfade_timeline"] = "maya_vocal_crossfade_timeline"
    schema_version: Literal["1.0"] = "1.0"
    assembly_digest: Sha256 | None = None
    source: AudioAsset
    output: AudioAsset
    crossfade_ms: float
    requested_crossfade_samples: int
    crossfades: list[CrossfadeBoundary]
    placements: list[SlackAssemblyPlacement]
    peak_sample_abs: int
    clipped_samples: int = 0
    review_required: Literal[True] = True


def crossfade_vocal_passages(
    *,
    source_root: Path,
    source: AudioAsset,
    placements: list[SlackAssemblyPlacement],
    destination: Path,
    crossfade_ms: float = 65.0,
    assembly: SlackAssemblyReceipt | None = None,
) -> VocalCrossfadeReceipt:
    """Apply opt-in 50-80 ms overlapping linear crossfades to adjacent passages.

    Operates on an already verified assembly without altering standard assembly's
    exact-PCM / non-overlap checks. Only directly adjacent passages (zero gap)
    are overlapped; non-adjacent passages keep their original sample positions.
    """

    import numpy as np

    if not math.isfinite(crossfade_ms) or not 50.0 <= crossfade_ms <= 80.0:
        raise ValueError("crossfade_ms must be finite and between 50 and 80")
    if source.channels != 1 or source.sample_width_bytes != 2:
        raise ValueError("vocal crossfades require mono PCM16")
    if destination.resolve().is_relative_to(source_root.resolve()):
        raise ValueError("crossfade destination must be outside source root")
    if describe_audio(source_root, source.path) != source:
        raise ValueError("vocal crossfade input differs from its asset record")
    assembly_digest: Sha256 | None = None
    if assembly is not None:
        if read_record(source_root / "slack-assembly.json", SlackAssemblyReceipt) != assembly:
            raise ValueError("assembly receipt differs from the verified input")
        if assembly.output != source or assembly.placements != placements:
            raise ValueError("assembly receipt does not match source audio or placements")
        assembly_digest = digest(assembly)
    cursor = 0
    for placement in placements:
        if not cursor <= placement.start_sample < placement.end_sample <= source.sample_count:
            raise ValueError("crossfade placements must be ordered, non-overlapping and in bounds")
        cursor = placement.end_sample
    with wave.open(str(contained_file(source_root, source.path)), "rb") as wav:
        source_samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(
            np.float64
        )
    requested_samples = max(1, round(source.sample_rate * crossfade_ms / 1000.0))
    output_samples = np.zeros(source.sample_count, dtype=np.float64)
    crossfades: list[CrossfadeBoundary] = []
    updated_placements: list[SlackAssemblyPlacement] = []
    prev_orig: SlackAssemblyPlacement | None = None
    prev_new_end = 0
    prev_overlap = 0
    for placement in placements:
        seg = source_samples[placement.start_sample : placement.end_sample]
        seg_len = len(seg)
        overlap = 0
        if prev_orig is not None and placement.start_sample == prev_orig.end_sample:
            prev_available = (prev_orig.end_sample - prev_orig.start_sample) - prev_overlap
            overlap = min(requested_samples, prev_available, seg_len)
        if overlap > 0 and prev_orig is not None:
            new_start = prev_new_end - overlap
            new_end = new_start + seg_len
            fade_in = (
                np.array([0.5], dtype=np.float64)
                if overlap == 1
                else np.linspace(0.0, 1.0, overlap, endpoint=True, dtype=np.float64)
            )
            fade_out = 1.0 - fade_in
            output_samples[new_start:prev_new_end] = (
                output_samples[new_start:prev_new_end] * fade_out + seg[:overlap] * fade_in
            )
            if overlap < seg_len:
                output_samples[prev_new_end:new_end] = seg[overlap:]
            crossfades.append(
                CrossfadeBoundary(
                    outgoing_segment_id=prev_orig.segment_id,
                    incoming_segment_id=placement.segment_id,
                    start_sample=new_start,
                    end_sample=prev_new_end,
                    overlap_samples=overlap,
                    duration_ms=overlap * 1000.0 / source.sample_rate,
                )
            )
        else:
            new_start = placement.start_sample
            new_end = placement.end_sample
            output_samples[new_start:new_end] = seg
        updated_placements.append(
            SlackAssemblyPlacement(
                segment_id=placement.segment_id,
                audio_sha256=placement.audio_sha256,
                start_sample=new_start,
                end_sample=new_end,
            )
        )
        prev_orig = placement
        prev_new_end = new_end
        prev_overlap = overlap
    rounded = np.rint(output_samples)
    clipped_samples = int(np.count_nonzero((rounded < -32768) | (rounded > 32767)))
    pcm16 = np.clip(rounded, -32768, 32767).astype("<i2")
    peak_sample_abs = int(np.max(np.abs(pcm16.astype(np.int32)))) if pcm16.size else 0
    destination.mkdir(parents=False, exist_ok=False)
    output_path = destination / "crossfaded.wav"
    with wave.open(str(output_path), "wb") as wav:
        wav.setparams((1, 2, source.sample_rate, 0, "NONE", "not compressed"))
        wav.writeframes(pcm16.tobytes())
    output = describe_audio(destination, output_path.name)
    if output.sample_count != source.sample_count:
        raise ValueError("vocal crossfade changed the timeline duration")
    if describe_audio(source_root, source.path) != source:
        raise ValueError("vocal crossfade input changed during processing")
    if assembly is not None:
        if read_record(source_root / "slack-assembly.json", SlackAssemblyReceipt) != assembly:
            raise ValueError("assembly receipt changed during crossfade processing")
    receipt = VocalCrossfadeReceipt(
        assembly_digest=assembly_digest,
        source=source,
        output=output,
        crossfade_ms=crossfade_ms,
        requested_crossfade_samples=requested_samples,
        crossfades=crossfades,
        placements=updated_placements,
        peak_sample_abs=peak_sample_abs,
        clipped_samples=clipped_samples,
    )
    write_record_new(destination / "vocal-crossfades.json", receipt)
    return receipt
