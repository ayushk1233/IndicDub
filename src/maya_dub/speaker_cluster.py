"""Non-gated, CPU-only multi-speaker clustering over speech intervals.

Uses caller-supplied ``SpeakerVerifier.embedding(...)`` vectors and
``sklearn.cluster.AgglomerativeClustering`` (cosine distance, average linkage).
Enforces the repository's single-speaker reconciliation policy by default:
when multiple speakers are detected and ``allow_multi_speaker=False``,
automatic multi-voice dubbing is rejected with ``review_required=True``.
"""

from __future__ import annotations

import math
import wave
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from maya_dub.contracts import Interval

DEFAULT_DISTANCE_THRESHOLD = 0.60
MIN_CLUSTER_DURATION_S = 1.5
INTERJECTION_MAX_DURATION_S = 2.5

SpeakerAction = Literal["dub", "pass_through_duck", "review_required"]


class SpeakerEmbedder(Protocol):
    """Minimal protocol satisfied by ``LocalSpeakerVerifier`` and test fakes."""

    def embedding(self, wav: Sequence[float], sample_rate: int) -> object: ...


@dataclass(frozen=True)
class ClusteredSegment:
    """One speech interval assigned to a clustered speaker and routing action."""

    interval: Interval
    speaker_id: str
    duration_seconds: float
    is_primary_speaker: bool
    action: SpeakerAction
    register_voice: bool


@dataclass(frozen=True)
class SpeakerProfile:
    """Summary of one clustered speaker across the analyzed intervals."""

    speaker_id: str
    total_duration_seconds: float
    segment_count: int
    is_primary: bool
    sustained: bool
    register_voice: bool


@dataclass(frozen=True)
class SpeakerClusterResult:
    """Clustering outcome and single-/multi-speaker policy decision."""

    speaker_count: int
    multi_speaker_detected: bool
    allow_multi_speaker: bool
    review_required: bool
    auto_dub_allowed: bool
    primary_speaker_id: str
    speakers: tuple[SpeakerProfile, ...]
    segments: tuple[ClusteredSegment, ...]


def _validate_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _to_mono_array(wav: Sequence[float]):
    import numpy as np

    audio = np.asarray(wav, dtype=float)
    if audio.ndim == 2 and audio.shape[1] in (1, 2):
        audio = audio.mean(axis=1)
    elif audio.ndim != 1:
        raise ValueError("speaker audio must be mono or stereo samples")
    if audio.size == 0 or not np.all(np.isfinite(audio)):
        raise ValueError("speaker audio must be non-empty and finite")
    return audio


def cluster_speakers(
    intervals: Sequence[Interval],
    wav: Sequence[float],
    sample_rate: int,
    verifier: SpeakerEmbedder,
    *,
    allow_multi_speaker: bool = False,
    distance_threshold: float = DEFAULT_DISTANCE_THRESHOLD,
    interjection_threshold_seconds: float = INTERJECTION_MAX_DURATION_S,
    min_cluster_duration_seconds: float = MIN_CLUSTER_DURATION_S,
) -> SpeakerClusterResult:
    """Cluster speech intervals by speaker embedding and apply multi-speaker policy.

    When ``allow_multi_speaker`` is False (default), detecting more than one
    speaker sets ``review_required=True`` and ``auto_dub_allowed=False``.
    When ``allow_multi_speaker`` is True, sustained secondary speakers are marked
    for separate ``MayaStreamAdapter.register_voice`` registration while short
    or isolated interjections (``< 2.5 s``) are marked ``pass_through_duck``.
    """
    import numpy as np
    from sklearn.cluster import AgglomerativeClustering

    if not intervals:
        raise ValueError("at least one speech interval is required")
    _validate_positive_int(sample_rate, "sample_rate")
    if (
        isinstance(distance_threshold, bool)
        or not isinstance(distance_threshold, (int, float))
        or not math.isfinite(distance_threshold)
        or not 0.0 < distance_threshold <= 2.0
    ):
        raise ValueError("distance_threshold must be finite and in (0.0, 2.0]")
    if (
        isinstance(interjection_threshold_seconds, bool)
        or not isinstance(interjection_threshold_seconds, (int, float))
        or not math.isfinite(interjection_threshold_seconds)
        or interjection_threshold_seconds < 0.0
    ):
        raise ValueError("interjection_threshold_seconds must be finite and non-negative")
    if (
        isinstance(min_cluster_duration_seconds, bool)
        or not isinstance(min_cluster_duration_seconds, (int, float))
        or not math.isfinite(min_cluster_duration_seconds)
        or min_cluster_duration_seconds <= 0
    ):
        raise ValueError("min_cluster_duration_seconds must be finite and positive")

    audio = _to_mono_array(wav)
    total_frames = audio.shape[0]
    total_duration = total_frames / sample_rate

    embeddings = []
    durations: list[float] = []
    for interval in intervals:
        if interval.start_seconds < 0.0 or interval.end_seconds > total_duration + 1e-9:
            raise ValueError("speech interval falls outside audio bounds")
        start_idx = round(interval.start_seconds * sample_rate)
        end_idx = min(total_frames, round(interval.end_seconds * sample_rate))
        if end_idx <= start_idx:
            raise ValueError("speech interval is shorter than one audio sample")
        segment_audio = audio[start_idx:end_idx]
        vec = np.asarray(verifier.embedding(segment_audio, sample_rate), dtype=float).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if vec.size == 0 or not np.all(np.isfinite(vec)) or norm <= 1e-12:
            raise ValueError("speaker verifier returned an invalid embedding")
        embeddings.append(vec / norm)
        durations.append(interval.duration_seconds)

    long_indices = [i for i, dur in enumerate(durations) if dur >= min_cluster_duration_seconds]
    if len(intervals) == 1:
        raw_labels = [0]
    elif len(long_indices) >= 2:
        long_matrix = np.vstack([embeddings[i] for i in long_indices])
        clustering = AgglomerativeClustering(
            n_clusters=None,
            metric="cosine",
            linkage="average",
            distance_threshold=float(distance_threshold),
        )
        long_labels = [int(label) for label in clustering.fit_predict(long_matrix)]
        raw_labels = [-1] * len(intervals)
        centroids: dict[int, object] = {}
        for idx_pos, orig_idx in enumerate(long_indices):
            lbl = long_labels[idx_pos]
            raw_labels[orig_idx] = lbl
            centroids[lbl] = (
                embeddings[orig_idx]
                if lbl not in centroids
                else centroids[lbl] + embeddings[orig_idx]
            )
        for lbl, vec_sum in list(centroids.items()):
            c_norm = float(np.linalg.norm(vec_sum))
            centroids[lbl] = vec_sum / (c_norm if c_norm > 1e-12 else 1.0)
        for i in range(len(intervals)):
            if raw_labels[i] == -1:
                raw_labels[i] = max(
                    centroids,
                    key=lambda lbl: float(np.dot(embeddings[i], centroids[lbl])),
                )
    elif len(long_indices) == 1:
        raw_labels = [0] * len(intervals)
    else:
        matrix = np.vstack(embeddings)
        clustering = AgglomerativeClustering(
            n_clusters=None,
            metric="cosine",
            linkage="average",
            distance_threshold=float(distance_threshold),
        )
        raw_labels = [int(label) for label in clustering.fit_predict(matrix)]

    cluster_stats: dict[int, tuple[float, float]] = {}
    for idx, label in enumerate(raw_labels):
        prev_dur, first_start = cluster_stats.get(label, (0.0, intervals[idx].start_seconds))
        cluster_stats[label] = (
            prev_dur + durations[idx],
            min(first_start, intervals[idx].start_seconds),
        )

    ordered_clusters = sorted(
        cluster_stats,
        key=lambda label: (-cluster_stats[label][0], cluster_stats[label][1], label),
    )
    label_to_speaker_id = {
        label: f"spk-{rank:02d}" for rank, label in enumerate(ordered_clusters, start=1)
    }
    primary_speaker_id = "spk-01"
    speaker_count = len(ordered_clusters)
    multi_speaker_detected = speaker_count > 1

    if multi_speaker_detected and not allow_multi_speaker:
        speakers = tuple(
            SpeakerProfile(
                speaker_id=label_to_speaker_id[label],
                total_duration_seconds=round(cluster_stats[label][0], 6),
                segment_count=sum(1 for raw in raw_labels if raw == label),
                is_primary=(label_to_speaker_id[label] == primary_speaker_id),
                sustained=cluster_stats[label][0] >= interjection_threshold_seconds,
                register_voice=False,
            )
            for label in ordered_clusters
        )
        segments = tuple(
            ClusteredSegment(
                interval=interval,
                speaker_id=label_to_speaker_id[raw_labels[idx]],
                duration_seconds=durations[idx],
                is_primary_speaker=(label_to_speaker_id[raw_labels[idx]] == primary_speaker_id),
                action="review_required",
                register_voice=False,
            )
            for idx, interval in enumerate(intervals)
        )
        return SpeakerClusterResult(
            speaker_count=speaker_count,
            multi_speaker_detected=True,
            allow_multi_speaker=False,
            review_required=True,
            auto_dub_allowed=False,
            primary_speaker_id=primary_speaker_id,
            speakers=speakers,
            segments=segments,
        )

    speaker_profiles: dict[str, SpeakerProfile] = {}
    for label in ordered_clusters:
        speaker_id = label_to_speaker_id[label]
        total_dur, _ = cluster_stats[label]
        seg_durations = [durations[i] for i, raw in enumerate(raw_labels) if raw == label]
        is_primary = speaker_id == primary_speaker_id
        has_sustained_turn = any(dur >= interjection_threshold_seconds for dur in seg_durations)
        sustained = is_primary or (
            total_dur >= interjection_threshold_seconds and has_sustained_turn
        )
        speaker_profiles[speaker_id] = SpeakerProfile(
            speaker_id=speaker_id,
            total_duration_seconds=round(total_dur, 6),
            segment_count=len(seg_durations),
            is_primary=is_primary,
            sustained=sustained,
            register_voice=sustained,
        )

    segments_list: list[ClusteredSegment] = []
    for idx, interval in enumerate(intervals):
        speaker_id = label_to_speaker_id[raw_labels[idx]]
        profile = speaker_profiles[speaker_id]
        dur = durations[idx]
        if profile.is_primary:
            action: SpeakerAction = "dub"
        elif profile.sustained and dur >= interjection_threshold_seconds:
            action = "dub"
        else:
            action = "pass_through_duck"
        segments_list.append(
            ClusteredSegment(
                interval=interval,
                speaker_id=speaker_id,
                duration_seconds=dur,
                is_primary_speaker=profile.is_primary,
                action=action,
                register_voice=profile.register_voice and action == "dub",
            )
        )

    return SpeakerClusterResult(
        speaker_count=speaker_count,
        multi_speaker_detected=multi_speaker_detected,
        allow_multi_speaker=allow_multi_speaker,
        review_required=False,
        auto_dub_allowed=True,
        primary_speaker_id=primary_speaker_id,
        speakers=tuple(speaker_profiles[label_to_speaker_id[label]] for label in ordered_clusters),
        segments=tuple(segments_list),
    )


def cluster_wav_speakers(
    audio_path: Path,
    intervals: Sequence[Interval],
    verifier: SpeakerEmbedder,
    *,
    allow_multi_speaker: bool = False,
    distance_threshold: float = DEFAULT_DISTANCE_THRESHOLD,
    interjection_threshold_seconds: float = INTERJECTION_MAX_DURATION_S,
    min_cluster_duration_seconds: float = MIN_CLUSTER_DURATION_S,
) -> SpeakerClusterResult:
    """Load an uncompressed PCM WAV file and cluster its speech intervals."""
    import numpy as np

    with wave.open(str(audio_path), "rb") as handle:
        if handle.getcomptype() != "NONE":
            raise ValueError("speaker clustering requires uncompressed WAV audio")
        sample_rate = handle.getframerate()
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        frames = handle.readframes(handle.getnframes())
    if width == 2:
        samples = np.frombuffer(frames, dtype=np.int16).astype(float) / 32768.0
    elif width == 4:
        samples = np.frombuffer(frames, dtype=np.int32).astype(float) / 2147483648.0
    else:
        raise ValueError(f"unsupported WAV sample width: {width} bytes")
    if channels > 1:
        samples = samples.reshape(-1, channels)
    return cluster_speakers(
        intervals,
        samples,
        sample_rate,
        verifier,
        allow_multi_speaker=allow_multi_speaker,
        distance_threshold=distance_threshold,
        interjection_threshold_seconds=interjection_threshold_seconds,
        min_cluster_duration_seconds=min_cluster_duration_seconds,
    )
