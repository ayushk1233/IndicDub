"""Plan diagnostic speech placements and measure their rendered timeline."""

import json
import math
import wave
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from maya_dub.bundles.io import (
    contained_file,
    describe_audio,
    describe_file,
    read_record,
    validate_request_bundle,
)
from maya_dub.contracts import Contract, Identifier, Interval, Seconds, Sha256, digest
from maya_dub.retry_worker import validate_mixed_result
from maya_dub.timeline import MixedTimelineTrack, TimelineTrack
from maya_dub.timing import TimingReport
from maya_dub.timing import _sample_offset as _sample


class PlannedPlacement(Contract):
    segment_id: Identifier
    audio_sha256: Sha256
    origin: Literal["source_result", "target_retry"]
    source_start_seconds: Seconds
    source_end_seconds: Seconds
    original_slot_end_seconds: Seconds
    requested_start_seconds: Seconds
    actual_start_sample: Annotated[int, Field(ge=0)]
    actual_end_sample: Annotated[int, Field(gt=0)]
    shift_samples: int
    crosses_original_slot: bool
    next_placement_gap_samples: Annotated[int, Field(ge=0)] | None


class DiagnosticPlacementPlan(Contract):
    record_type: Literal["maya_diagnostic_placement_plan"] = "maya_diagnostic_placement_plan"
    schema_version: Literal["1.0"] = "1.0"
    mixed_manifest_digest: Sha256
    request_digest: Sha256
    source_sha256: Sha256
    timeline: Interval
    original_excerpt: Interval
    sample_rate: Annotated[int, Field(gt=0)]
    timeline_samples: Annotated[int, Field(gt=0)]
    placements: list[PlannedPlacement] = Field(min_length=1)
    source_speech_clearance_verified: Literal[False] = False
    source_continuation_checked: Literal[False] = False
    human_review_required: Literal[True] = True
    authorizes_assembly: Literal[False] = False
    notes: list[str]


def plan_diagnostic_placements(
    mixed_root: Path, starts: dict[str, float], timeline_end_seconds: float
) -> DiagnosticPlacementPlan:
    """Measure explicit starts against the audio and source duration, without approval.

    Collision checks cover the generated clips only. They cannot establish that a
    source interval is silent or that speech after the excerpt may be displaced.
    """
    manifest = validate_mixed_result(mixed_root)
    request = validate_request_bundle(mixed_root / "target_request")
    source = request.source
    segments = request.segments.segments
    expected = {segment.segment_id for segment in segments}
    if set(starts) != expected:
        raise ValueError("explicit start required for every segment")
    timeline = Interval(
        start_seconds=source.excerpt.start_seconds, end_seconds=timeline_end_seconds
    )
    if timeline.end_seconds > source.media_duration_seconds:
        raise ValueError("diagnostic timeline exceeds source media duration")
    by_id = {segment.segment_id: segment for segment in manifest.segments}
    if set(by_id) != expected or len(by_id) != len(manifest.segments):
        raise ValueError("mixed manifest does not cover request segments")
    formats = {
        (item.audio.sample_rate, item.audio.channels, item.audio.sample_width_bytes)
        for item in manifest.segments
    }
    if len(formats) != 1:
        raise ValueError("diagnostic placement requires identical audio formats")
    rate, channels, width = formats.pop()
    if channels != 1 or width != 2:
        raise ValueError("diagnostic placement requires mono PCM16")
    total = _sample(timeline.end_seconds, timeline.start_seconds, rate)
    rows = []
    previous_end = 0
    for segment in segments:
        item = by_id[segment.segment_id]
        proposed = starts[segment.segment_id]
        if not isinstance(proposed, float) or not math.isfinite(proposed):
            raise ValueError("placement starts must be finite float seconds")
        start = _sample(proposed, timeline.start_seconds, rate)
        end = start + item.audio.sample_count
        original_start = _sample(segment.start_seconds, timeline.start_seconds, rate)
        original_slot_end = _sample(segment.slot_end_seconds, timeline.start_seconds, rate)
        if start < 0 or start < previous_end:
            raise ValueError("proposed clips overlap or start before the timeline")
        if end > total:
            raise ValueError("proposed speech extends beyond diagnostic timeline")
        rows.append(
            PlannedPlacement(
                segment_id=segment.segment_id,
                audio_sha256=item.audio.sha256,
                origin=item.origin,
                source_start_seconds=segment.start_seconds,
                source_end_seconds=segment.end_seconds,
                original_slot_end_seconds=segment.slot_end_seconds,
                requested_start_seconds=proposed,
                actual_start_sample=start,
                actual_end_sample=end,
                shift_samples=start - original_start,
                crosses_original_slot=end > original_slot_end,
                next_placement_gap_samples=None,
            )
        )
        previous_end = end
    rows = [
        row.model_copy(
            update={
                "next_placement_gap_samples": (
                    rows[index + 1].actual_start_sample - row.actual_end_sample
                    if index + 1 < len(rows)
                    else None
                )
            }
        )
        for index, row in enumerate(rows)
    ]
    if validate_mixed_result(mixed_root) != manifest:
        raise ValueError("mixed package changed while preparing placement")
    return DiagnosticPlacementPlan(
        mixed_manifest_digest=digest(manifest),
        request_digest=digest(request),
        source_sha256=source.source_sha256,
        timeline=timeline,
        original_excerpt=source.excerpt,
        sample_rate=rate,
        timeline_samples=total,
        placements=rows,
        notes=[
            "Generated clip collision checks do not check source speech or visual cues.",
            "Source continuation and any extended or shifted placement need human review.",
            "This diagnostic plan does not authorize assembly or approve the final dub.",
        ],
    )


# Measure and verify placements on an assembled track.


class PlacementMeasurement(Contract):
    segment_id: Identifier
    start_sample: int
    end_sample: int
    slot_samples: int
    audio_samples: int
    padding_samples: int
    overrun_samples: int
    following_gap_samples: int
    following_gap_is_silent: bool


class PlacementReport(Contract):
    record_type: Literal["maya_placement_measurement"] = "maya_placement_measurement"
    schema_version: Literal["1.0"] = "1.0"
    timeline_digest: Sha256
    track_sha256: Sha256
    sample_rate: int
    leading_gap_samples: int
    leading_gap_is_silent: bool
    segments: list[PlacementMeasurement]
    source_silence_verified: Literal[False] = False
    human_review_required: Literal[True] = True


def measure_placements(root: Path) -> PlacementReport:
    """Read the assembled track; measured output gaps are not source-pause evidence."""
    kind = json.loads((root / "timeline.json").read_text())["record_type"]
    if kind == "maya_timeline_track":
        timeline = read_record(root / "timeline.json", TimelineTrack)
    elif kind == "maya_mixed_timeline_track":
        timeline = read_record(root / "timeline.json", MixedTimelineTrack)
    else:
        raise ValueError("unsupported timeline record type")
    timing = read_record(contained_file(root, timeline.timing_report.path), TimingReport)
    if describe_audio(root, timeline.track.path) != timeline.track:
        raise ValueError("timeline track changed")
    if describe_file(root, timeline.timing_report.path) != timeline.timing_report:
        raise ValueError("timing report changed")
    if (
        timing.sample_rate != timeline.sample_rate
        or timing.timeline_samples != timeline.track.sample_count
    ):
        raise ValueError("timing and timeline lengths differ")
    if len(timeline.placements) != len(timing.segments) or not timeline.placements:
        raise ValueError("timing and timeline coverage differ")
    with wave.open(str(root / timeline.track.path), "rb") as track:
        if (track.getnchannels(), track.getsampwidth(), track.getframerate()) != (
            1,
            2,
            timeline.sample_rate,
        ):
            raise ValueError("placement measurement requires mono PCM16")

        def silent(start: int, end: int) -> bool:
            track.setpos(start)
            remaining = end - start
            while remaining:
                count = min(remaining, 65536)
                data = track.readframes(count)
                if len(data) != count * 2:
                    raise ValueError("truncated timeline audio")
                if any(data):
                    return False
                remaining -= count
            return True

        rows = []
        cursor = 0
        for index, (placement, timing_row) in enumerate(
            zip(timeline.placements, timing.segments, strict=True)
        ):
            start, end = placement.excerpt_start_sample, placement.excerpt_end_sample
            next_start = (
                timeline.placements[index + 1].excerpt_start_sample
                if index + 1 < len(timeline.placements)
                else timeline.track.sample_count
            )
            if (
                placement.segment_id != timing_row.segment_id
                or timing_row.audio is None
                or placement.audio_sha256 != timing_row.audio.sha256
                or start != timing_row.start_sample
                or end != timing_row.proposed_end_sample
                or end - start != timing_row.audio.sample_count
                or not 0 <= cursor <= start < end <= next_start <= timeline.track.sample_count
            ):
                raise ValueError("placement differs from timing record or overlaps")
            slot = timing_row.slot_end_sample - start
            if slot <= 0:
                raise ValueError("invalid slot")
            rows.append(
                PlacementMeasurement(
                    segment_id=placement.segment_id,
                    start_sample=start,
                    end_sample=end,
                    slot_samples=slot,
                    audio_samples=end - start,
                    padding_samples=max(0, slot - (end - start)),
                    overrun_samples=max(0, end - start - slot),
                    following_gap_samples=next_start - end,
                    following_gap_is_silent=silent(end, next_start),
                )
            )
            cursor = end
        leading = timeline.placements[0].excerpt_start_sample
        leading_silent = silent(0, leading)
    if (
        describe_audio(root, timeline.track.path) != timeline.track
        or describe_file(root, timeline.timing_report.path) != timeline.timing_report
        or read_record(root / "timeline.json", type(timeline)) != timeline
    ):
        raise ValueError("inputs changed during placement measurement")
    return PlacementReport(
        timeline_digest=digest(timeline),
        track_sha256=timeline.track.sha256,
        sample_rate=timeline.sample_rate,
        leading_gap_samples=leading,
        leading_gap_is_silent=leading_silent,
        segments=rows,
    )
