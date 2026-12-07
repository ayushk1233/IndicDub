"""Inspect, ingest and condition local media while preserving the original.

Ingestion verifies the input video and extracts an excerpt. Conditioning applies
a single measured gain, retaining the original excerpt and its processing receipt.
"""

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from maya_dub.bundles.io import (
    canonical_bytes,
    describe_audio,
    describe_file,
    write_record_new,
)
from maya_dub.config import AppConfig
from maya_dub.contracts import (
    AudioAsset,
    Contract,
    FileAsset,
    Identifier,
    Interval,
    PositiveSeconds,
    Sha256,
    SourceRecord,
    Text,
    Versioned,
    new_id,
)
from maya_dub.jobs import create_job
from maya_dub.languages import require_pair

SUPPORTED_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".mpeg", ".mpg"}
LOCAL_PROTOCOLS = "file,pipe"  # Never let a supplied playlist fetch remote media.


class MediaMetadata(Versioned):
    container: Text
    duration_seconds: PositiveSeconds
    video_index: Annotated[int, Field(ge=0)]
    audio_index: Annotated[int, Field(ge=0)]
    video_codec: Text
    audio_codec: Text
    width: Annotated[int, Field(gt=0)]
    height: Annotated[int, Field(gt=0)]
    frame_rate: PositiveSeconds
    sample_rate: Annotated[int, Field(gt=0, le=384000)]
    channels: Annotated[int, Field(ge=1, le=2)]
    audio_duration_seconds: PositiveSeconds
    container_start_seconds: float
    video_start_seconds: float
    audio_start_seconds: float


class AudioInspection(Versioned):
    peak_dbfs: float
    rms_dbfs: float
    silence_threshold_dbfs: float
    minimum_silence_seconds: PositiveSeconds
    silences: list[Interval]  # Absolute original-media seconds.


class IngestRecord(Versioned):
    status: Literal["prepared_for_review"]
    source: SourceRecord
    media: MediaMetadata
    source_copy: FileAsset
    full_audio: AudioAsset
    excerpt_audio: AudioAsset
    preview: FileAsset
    preview_media: MediaMetadata
    inspection: AudioInspection
    declared_speaker_count: Literal[1]
    speaker_language_review: Literal["required"]
    processing: list[Text]

    @model_validator(mode="after")
    def immutable_snapshot_identity(self) -> Self:
        if (
            self.source_copy.sha256 != self.source.source_sha256
            or self.source_copy.size_bytes != self.source.size_bytes
            or self.media.duration_seconds != self.source.media_duration_seconds
        ):
            raise ValueError("ingestion snapshot/source identity mismatch")
        return self


def _run(
    command: list[str], timeout: float, log: Path | None = None
) -> subprocess.CompletedProcess:
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        if log is not None:
            log.write_text(str(exc), encoding="utf-8")
        raise ValueError(f"media tool failed: {exc}") from exc
    if log is not None:
        log.write_text(
            json.dumps(
                {
                    "command": command,
                    "exit_code": result.returncode,
                    "stdout": result.stdout,
                    "stderr": result.stderr,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    if result.returncode:
        raise ValueError(f"media tool exited {result.returncode}: {result.stderr[-3000:]}")
    return result


def _audio_packet_end(path: Path, config: AppConfig) -> float | None:
    """Measure the true audio end from packet timestamps without decoding.

    Some containers (notably WebM/Vorbis) omit the audio stream duration, and the
    container duration can exceed the audio by a second. Packet PTS plus duration
    is accurate and cheap; return ``None`` when packets carry no usable times.
    """
    try:
        result = _run(
            [
                config.ffprobe,
                "-v",
                "error",
                "-protocol_whitelist",
                LOCAL_PROTOCOLS,
                "-select_streams",
                "a:0",
                "-show_entries",
                "packet=pts_time,duration_time",
                "-of",
                "csv=p=0",
                str(path),
            ],
            config.tool_timeout_seconds,
        )
    except ValueError:
        return None
    end = 0.0
    for line in result.stdout.splitlines():
        parts = line.strip().split(",")
        if len(parts) < 2:
            continue
        try:
            pts = float(parts[0])
            duration = float(parts[1])
        except ValueError:
            continue
        if not math.isfinite(pts) or not math.isfinite(duration):
            continue
        end = max(end, pts + duration)
    return end if end > 0 else None


def inspect_media(path: Path, config: AppConfig) -> tuple[MediaMetadata, dict]:
    path = path.expanduser().resolve(strict=True)
    if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError("provide a local supported video file (e.g. MP4, MOV, MKV, WebM)")
    result = _run(
        [
            config.ffprobe,
            "-v",
            "error",
            "-protocol_whitelist",
            LOCAL_PROTOCOLS,
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            str(path),
        ],
        config.tool_timeout_seconds,
    )
    try:
        raw = json.loads(result.stdout)
        videos = [
            s
            for s in raw["streams"]
            if s.get("codec_type") == "video"
            and not s.get("disposition", {}).get("attached_pic", 0)
        ]
        audios = [s for s in raw["streams"] if s.get("codec_type") == "audio"]
        if len(videos) != 1 or len(audios) != 1:
            raise ValueError("initial input requires exactly one video and one audio stream")
        video, audio = videos[0], audios[0]
        raw_audio_duration = audio.get("duration")
        if raw_audio_duration in (None, "N/A"):
            measured = _audio_packet_end(path, config)
            audio_duration_seconds = (
                measured if measured is not None else float(raw["format"]["duration"])
            )
        else:
            audio_duration_seconds = float(raw_audio_duration)
        metadata = MediaMetadata(
            schema_version="1.0",
            container=raw["format"]["format_name"],
            duration_seconds=float(raw["format"]["duration"]),
            video_index=video["index"],
            audio_index=audio["index"],
            video_codec=video["codec_name"],
            audio_codec=audio["codec_name"],
            width=video["width"],
            height=video["height"],
            frame_rate=float(Fraction(video["avg_frame_rate"])),
            sample_rate=int(audio["sample_rate"]),
            channels=audio["channels"],
            audio_duration_seconds=audio_duration_seconds,
            container_start_seconds=float(raw["format"].get("start_time", "0")),
            video_start_seconds=float(video.get("start_time", "0")),
            audio_start_seconds=float(audio.get("start_time", "0")),
        )
    except (KeyError, TypeError, ZeroDivisionError) as exc:
        raise ValueError(f"unsupported/incomplete media metadata: {exc}") from exc
    return metadata, raw


def _sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while data := handle.read(1024 * 1024):
            hasher.update(data)
    return hasher.hexdigest()


def _replace_record(path: Path, record: SourceRecord) -> None:
    """Atomically replace a record that ingestion is still finalising."""
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(canonical_bytes(record) + b"\n")
    os.replace(temporary, path)


def _inspection(log: str, excerpt: Interval) -> AudioInspection:
    overall = log.rsplit("Overall", 1)[-1]
    metrics = {}
    for name in ("Peak", "RMS"):
        match = re.search(rf"{name} level dB:\s*([-+\w.]+)", overall)
        if match is None:
            raise ValueError(f"FFmpeg did not report overall {name} level")
        metrics[name] = float(match.group(1))
    silences = []
    start = None
    for kind, value in re.findall(r"silence_(start|end):\s*([-+\d.eE]+)", log):
        timestamp = min(
            excerpt.end_seconds, max(excerpt.start_seconds, excerpt.start_seconds + float(value))
        )
        if kind == "start":
            start = timestamp
        elif start is not None and timestamp > start:
            silences.append(Interval(start_seconds=start, end_seconds=timestamp))
            start = None
    if start is not None and start < excerpt.end_seconds:
        silences.append(Interval(start_seconds=start, end_seconds=excerpt.end_seconds))
    return AudioInspection(
        schema_version="1.0",
        peak_dbfs=metrics["Peak"],
        rms_dbfs=metrics["RMS"],
        silence_threshold_dbfs=-40.0,
        minimum_silence_seconds=0.3,
        silences=silences,
    )


def ingest_video(
    path: Path,
    config: AppConfig,
    *,
    language: str,
    speaker_count: int,
    excerpt: Interval,
    job_id: str | None = None,
    allow_unevaluated: bool = False,
) -> tuple[Path, IngestRecord]:
    """Prepare an immutable source snapshot and a playable diagnostic excerpt.

    Speaker count/language are declared inputs, not inferred by ffprobe. Listening
    review is required before approving a synthesis request.
    """
    if speaker_count != 1:
        raise ValueError("multi-speaker input is unsupported; select a single-speaker excerpt")
    # English-source preview jobs may target an Indic language later. The
    # original ingestion contract otherwise continues to require source->en.
    if language != "en" or not allow_unevaluated:
        require_pair(language, "en", allow_unevaluated=allow_unevaluated)
    path = path.expanduser().resolve(strict=True)
    metadata, raw = inspect_media(path, config)
    # WebM/VP9 commonly starts the video stream a few milliseconds after zero. Origins
    # within one video frame do not require a timeline shift; larger offsets do.
    origins = (
        metadata.container_start_seconds,
        metadata.video_start_seconds,
        metadata.audio_start_seconds,
    )
    if any(not math.isfinite(value) or abs(value) > 1 / metadata.frame_rate for value in origins):
        raise ValueError("source stream start times exceed one video frame; normalize the file")
    shifted_origins = any(value != 0 for value in origins)
    if excerpt.end_seconds > metadata.duration_seconds:
        raise ValueError("excerpt ends after source video")
    if excerpt.end_seconds > metadata.audio_duration_seconds + 1 / metadata.frame_rate:
        raise ValueError("excerpt extends past available source audio")
    source = SourceRecord(
        schema_version="1.0",
        job_id=job_id or new_id("job"),
        source_sha256=_sha256(path),
        original_filename=path.name,
        size_bytes=path.stat().st_size,
        media_duration_seconds=metadata.duration_seconds,
        excerpt=excerpt,
        source_language=language,
    )
    directory = create_job(config.artifacts_dir, source)
    media = directory / "media"
    media.mkdir()
    (media / "probe.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")
    copied = media / ("original" + path.suffix.lower())
    shutil.copyfile(path, copied)
    source_copy = describe_file(directory, copied.relative_to(directory).as_posix())
    if source_copy.sha256 != source.source_sha256 or source_copy.size_bytes != source.size_bytes:
        raise ValueError("source changed while copying; preserved incomplete job for inspection")
    base = [
        config.ffmpeg,
        "-v",
        "error",
        "-nostdin",
        "-n",
        "-xerror",
        "-protocol_whitelist",
        LOCAL_PROTOCOLS,
        "-i",
        str(copied),
    ]
    timeout = config.media_timeout_seconds
    # Validate all packets, including picture; a successful probe is not enough.
    _run(
        [
            *base,
            "-map",
            f"0:{metadata.video_index}",
            "-map",
            f"0:{metadata.audio_index}",
            "-f",
            "null",
            "-",
        ],
        timeout,
        media / "decode.log.json",
    )
    _run(
        [
            *base,
            "-map",
            f"0:{metadata.audio_index}",
            "-vn",
            "-c:a",
            "pcm_s24le",
            str(media / "source.wav"),
        ],
        timeout,
        media / "extract-full.log.json",
    )
    full_audio = describe_audio(directory, "media/source.wav")
    # Codec end-trim (notably Opus/Vorbis in WebM) can leave the decoded audio a
    # few milliseconds shorter than the container, packet or requested end.
    # Clamp to what actually decoded and republish the source record so the
    # recorded timeline matches the real audio instead of failing the run.
    if excerpt.end_seconds > full_audio.duration_seconds:
        if full_audio.duration_seconds <= excerpt.start_seconds:
            raise ValueError("excerpt starts after available source audio")
        excerpt = excerpt.model_copy(update={"end_seconds": full_audio.duration_seconds})
        source = source.model_copy(update={"excerpt": excerpt})
        _replace_record(directory / "source.json", source)
    start, duration = str(excerpt.start_seconds), str(excerpt.duration_seconds)
    _run(
        [
            config.ffmpeg,
            "-v",
            "error",
            "-nostdin",
            "-n",
            "-i",
            str(media / "source.wav"),
            "-ss",
            start,
            "-t",
            duration,
            "-c:a",
            "pcm_s24le",
            str(media / "excerpt-original.wav"),
        ],
        timeout,
        media / "extract-excerpt.log.json",
    )
    conditioning = condition_excerpt(
        directory,
        original_relative="media/excerpt-original.wav",
        processed_relative="media/excerpt.wav",
        job_id=source.job_id,
        source_sha256=source.source_sha256,
        config=config,
    )
    excerpt_audio = conditioning.processed
    if (excerpt_audio.sample_rate, excerpt_audio.channels) != (
        metadata.sample_rate,
        metadata.channels,
    ):
        raise ValueError("audio extraction unexpectedly changed sample rate/channel count")
    if abs(excerpt_audio.duration_seconds - excerpt.duration_seconds) > (
        1024 / metadata.sample_rate + 1e-9
    ):
        raise ValueError("excerpt audio duration differs from selected timeline")
    _run(
        [
            *base,
            "-ss",
            start,
            "-t",
            duration,
            "-map",
            f"0:{metadata.video_index}",
            "-map",
            f"0:{metadata.audio_index}",
            "-map_metadata",
            "-1",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            *(
                ["-af", f"volume={conditioning.applied_gain_db:g}dB"]
                if conditioning.applied_gain_db
                else []
            ),
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(media / "preview.mp4"),
        ],
        timeout,
        media / "preview.log.json",
    )
    preview_metadata, preview_raw = inspect_media(media / "preview.mp4", config)
    (media / "preview-probe.json").write_text(json.dumps(preview_raw, indent=2), encoding="utf-8")
    tolerance = 1 / metadata.frame_rate + 1024 / metadata.sample_rate
    if abs(preview_metadata.duration_seconds - excerpt.duration_seconds) > tolerance:
        raise ValueError("preview duration exceeds one video frame plus one AAC frame tolerance")
    if (
        abs(preview_metadata.video_start_seconds) > 1 / metadata.frame_rate + 1e-6
        or abs(preview_metadata.audio_start_seconds) > 1024 / metadata.sample_rate + 1e-6
    ):
        raise ValueError("preview stream origins exceed frame/encoder tolerance")
    analysis = _run(
        [
            config.ffmpeg,
            "-v",
            "info",
            "-nostdin",
            "-i",
            str(media / "excerpt.wav"),
            "-af",
            "silencedetect=noise=-40dB:d=0.3,astats=metadata=0:reset=0",
            "-f",
            "null",
            "-",
        ],
        timeout,
        media / "analysis.log.json",
    )
    report = IngestRecord(
        schema_version="1.0",
        status="prepared_for_review",
        source=source,
        media=metadata,
        source_copy=source_copy,
        full_audio=full_audio,
        excerpt_audio=excerpt_audio,
        preview=describe_file(directory, "media/preview.mp4"),
        preview_media=preview_metadata,
        inspection=_inspection(analysis.stderr, excerpt),
        declared_speaker_count=1,
        speaker_language_review="required",
        processing=[
            "Original video copied byte-for-byte; original Downloads file left intact.",
            "Source audio decoded to 24-bit PCM; original sample rate/channels retained.",
            f"Excerpt {excerpt.start_seconds}–{excerpt.end_seconds}s on original timeline.",
            (
                f"Excerpt conditioned with {conditioning.applied_gain_db:+.1f} dB linear "
                f"gain to about {conditioning.policy.target_lufs:.1f} LUFS; the untouched "
                "excerpt is media/excerpt-original.wav."
                if conditioning.applied_gain_db
                else "Excerpt left at its original level; no gain was needed."
            ),
            (
                "Stream origins within one video frame were preserved; no timeline shift applied."
                if shifted_origins
                else "All streams start at zero."
            ),
            "No denoising, compression, equalization, resampling or channel conversion applied.",
            "Preview picture re-encoded H.264 CRF 18; audio encoded AAC 192k; diagnostic only.",
            "Full-stream decode passed; language/speaker count still need human review.",
        ],
    )
    write_record_new(directory / "ingest.json", report)
    return directory, report


# Measure and condition the excerpt for speech models.
_JSON_BLOCK = re.compile(r"\{[^{}]*\"input_i\"[^{}]*\}", re.DOTALL)


class PreprocessPolicy(Contract):
    """Target level and peak limits for excerpt conditioning."""

    target_lufs: Annotated[float, Field(ge=-40, le=-10)] = -20.0
    peak_ceiling_dbfs: Annotated[float, Field(ge=-6, le=0)] = -1.0
    maximum_gain_db: Annotated[float, Field(ge=0, le=36)] = 24.0
    minimum_change_db: Annotated[float, Field(ge=0, le=3)] = 0.5
    quiet_warning_lufs: Annotated[float, Field(ge=-60, le=-20)] = -30.0


class AudioPreprocessReport(Versioned):
    """Bind the applied gain and measured levels to the original and output audio."""

    record_type: Literal["maya_audio_preprocess"] = "maya_audio_preprocess"
    job_id: Identifier
    source_sha256: Sha256
    original: AudioAsset
    processed: AudioAsset
    policy: PreprocessPolicy
    input_lufs: float
    input_true_peak_dbfs: float
    output_lufs: float
    output_true_peak_dbfs: float
    applied_gain_db: float
    status: Literal["unchanged", "gain_applied", "limited_by_peak"]
    notes: list[str]


def measure_loudness(path: Path, config: AppConfig) -> tuple[float, float]:
    """Return integrated LUFS and true peak (dBTP) using FFmpeg's BS.1770 meter."""
    from maya_dub.media import _run

    result = _run(
        [
            config.ffmpeg,
            "-hide_banner",
            "-nostdin",
            "-i",
            str(path),
            "-af",
            "loudnorm=I=-20:TP=-1:print_format=json",
            "-f",
            "null",
            "-",
        ],
        config.media_timeout_seconds,
    )
    match = _JSON_BLOCK.search(result.stderr)
    if match is None:
        raise ValueError("loudness measurement did not return a JSON summary")
    data = json.loads(match.group(0))
    try:
        lufs = float(data["input_i"])
        peak = float(data["input_tp"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("loudness measurement returned unusable values") from error
    if not math.isfinite(lufs) or not math.isfinite(peak):
        raise ValueError("excerpt is silent or too quiet to measure")
    return lufs, peak


def _apply_gain(
    source: Path, destination: Path, gain_db: float, config: AppConfig, log: Path
) -> None:
    from maya_dub.media import _run

    _run(
        [
            config.ffmpeg,
            "-v",
            "error",
            "-nostdin",
            "-n",
            "-i",
            str(source),
            "-af",
            f"volume={gain_db:g}dB",
            "-c:a",
            "pcm_s24le",
            str(destination),
        ],
        config.media_timeout_seconds,
        log,
    )


def condition_excerpt(
    job: Path,
    *,
    original_relative: str,
    processed_relative: str,
    job_id: str,
    source_sha256: str,
    config: AppConfig,
    policy: PreprocessPolicy | None = None,
) -> AudioPreprocessReport:
    """Give the excerpt a usable speech level and record both versions."""
    policy = policy or PreprocessPolicy()
    original_path = job / original_relative
    processed_path = job / processed_relative
    input_lufs, input_peak = measure_loudness(original_path, config)
    gain = policy.target_lufs - input_lufs
    limited = False
    if input_peak + gain > policy.peak_ceiling_dbfs:
        gain = policy.peak_ceiling_dbfs - input_peak
        limited = True
    gain = max(-policy.maximum_gain_db, min(policy.maximum_gain_db, gain))
    if abs(gain) < policy.minimum_change_db:
        gain = 0.0
        status: Literal["unchanged", "gain_applied", "limited_by_peak"] = "unchanged"
        shutil.copyfile(original_path, processed_path)
    else:
        _apply_gain(original_path, processed_path, gain, config, job / "media/preprocess.log.json")
        status = "limited_by_peak" if limited else "gain_applied"
    output_lufs, output_peak = measure_loudness(processed_path, config)
    notes = [
        "One linear gain applied to the excerpt; no denoise, compression, EQ or resampling.",
        "The untouched excerpt is kept as media/excerpt-original.wav with its own hash.",
    ]
    if input_lufs < policy.quiet_warning_lufs:
        notes.append(
            "Input was very quiet; gain was applied, but listen for noise or room tone "
            "that becomes audible at the new level."
        )
    if limited:
        notes.append(f"Gain was limited by the {policy.peak_ceiling_dbfs:+.1f} dBFS peak ceiling.")
    if input_peak > -0.1:
        notes.append(
            "Source already reached full scale; existing clipping cannot be undone by attenuation."
        )
    report = AudioPreprocessReport(
        schema_version="1.0",
        job_id=job_id,
        source_sha256=source_sha256,
        original=describe_audio(job, original_relative),
        processed=describe_audio(job, processed_relative),
        policy=policy,
        input_lufs=input_lufs,
        input_true_peak_dbfs=input_peak,
        output_lufs=output_lufs,
        output_true_peak_dbfs=output_peak,
        applied_gain_db=round(gain, 3),
        status=status,
        notes=notes,
    )
    write_record_new(job / "preprocess.json", report)
    return report


def load_preprocess(job: Path) -> AudioPreprocessReport | None:
    path = job / "preprocess.json"
    if not path.is_file():
        return None
    return AudioPreprocessReport.model_validate_json(path.read_text(encoding="utf-8"))
