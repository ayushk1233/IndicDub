"""Offline technical and transcript diagnostics; never a listening verdict."""

import array
import re
import sys
import unicodedata
import wave
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from maya_dub.bundles.io import contained_file, describe_audio, validate_result_bundle
from maya_dub.contracts import (
    Contract,
    Identifier,
    Sha256,
    SynthesisRequest,
    Text,
    Versioned,
    canonical_bytes,
    digest,
)


class TranscriptObservation(Contract):
    audio_sha256: Sha256
    text: str
    method: Text


class ContentObservations(Versioned):
    record_type: Literal["maya_content_observations"]
    request_digest: Sha256
    segments: dict[Identifier, TranscriptObservation]


class GeneratedSpeechTranscriber:
    """Injected English recognizer for generated audio; no model is loaded here."""

    def method(self) -> str:
        raise NotImplementedError

    def transcribe(self, path: Path) -> str:
        raise NotImplementedError


def screen_generated_speech(
    request: SynthesisRequest,
    result_root: Path,
    transcriber: GeneratedSpeechTranscriber,
    require_complete: bool = True,
) -> ContentObservations:
    """Transcribe each generated WAV and bind raw text to its exact audio hash.

    This is a fallible ASR observation, not a content pass, listening review or
    correction. The caller decides how to compare it with approved text.
    """
    request = SynthesisRequest.model_validate_json(canonical_bytes(request))
    result = validate_result_bundle(request, result_root, require_complete=require_complete)
    method = transcriber.method()
    if not isinstance(method, str) or not method.strip():
        raise ValueError("transcriber must describe its method")
    segments = {}
    for segment in result.segments:
        if segment.audio is None:
            continue
        if describe_audio(result_root, segment.audio.path) != segment.audio:
            raise ValueError("generated audio differs from the result record")
        text = transcriber.transcribe(contained_file(result_root, segment.audio.path))
        if not isinstance(text, str):
            raise ValueError("transcriber must return text")
        if describe_audio(result_root, segment.audio.path) != segment.audio:
            raise ValueError("generated audio changed during screening")
        segments[segment.segment_id] = TranscriptObservation(
            audio_sha256=segment.audio.sha256,
            text=text.strip(),
            method=method,
        )
    return ContentObservations(
        schema_version="1.0",
        record_type="maya_content_observations",
        request_digest=digest(request),
        segments=segments,
    )


class FasterWhisperEnglishScreen(GeneratedSpeechTranscriber):
    """Optional local CPU English recognizer over the generated lossless WAVs."""

    def __init__(
        self,
        model_dir: Path,
        model_id: str,
        model_revision: str,
        *,
        compute_type: str = "int8",
        beam_size: int = 5,
        cpu_threads: int = 0,
    ):
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise ValueError(
                "install the optional draft dependencies for the ASR content screen"
            ) from exc
        if compute_type not in ("int8", "float32"):
            raise ValueError("unsupported compute type")
        self.model_id = model_id
        self.model_revision = model_revision
        self.model = WhisperModel(
            str(model_dir),
            device="cpu",
            compute_type=compute_type,
            cpu_threads=cpu_threads,
            num_workers=1,
            local_files_only=True,
        )
        self.beam_size = beam_size

    def method(self) -> str:
        return (
            f"faster-whisper English transcription; {self.model_id}@{self.model_revision}; "
            "CPU; ASR screen only"
        )

    def transcribe(self, path: Path) -> str:
        parts, _ = self.model.transcribe(
            str(path),
            language="en",
            task="transcribe",
            beam_size=self.beam_size,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        return " ".join(part.text.strip() for part in parts if part.text.strip())


class QualityPolicy(Contract):
    silence_threshold_dbfs: Annotated[float, Field(ge=-100, le=0)] = -40.0
    minimum_peak_dbfs: Annotated[float, Field(ge=-100, le=0)] = -40.0
    minimum_duration_seconds: Annotated[float, Field(ge=0, le=5)] = 0.05
    word_error_review_threshold: Annotated[float, Field(ge=0)] = 0.0


class SegmentQuality(Contract):
    segment_id: Identifier
    status: Literal["missing_audio", "needs_review", "technical_checks_passed"]
    audio_sha256: Sha256 | None = None
    sample_rate: int | None = None
    sample_count: int | None = None
    peak_dbfs: float | None = None
    clipped_samples: int | None = None
    leading_below_threshold_seconds: float | None = None
    trailing_below_threshold_seconds: float | None = None
    observed_text: str | None = None
    observation_method: str | None = None
    reference_tokens: list[str] | None = None
    observed_tokens: list[str] | None = None
    substitutions: int | None = None
    deletions: int | None = None
    insertions: int | None = None
    word_error_rate: float | None = None
    content_status: Literal["not_provided", "matches", "needs_review"]
    flags: list[str]


class QualityReport(Versioned):
    record_type: Literal["maya_quality_report"]
    request_digest: Sha256
    result_digest: Sha256
    observations_digest: Sha256 | None
    policy: QualityPolicy
    status: Literal["partial", "needs_review", "technical_checks_passed"]
    segments: list[SegmentQuality]
    human_listening_verified: Literal[False]
    speech_content_verified: Literal[False]
    notes: list[str]


_CONTRACTIONS = {
    "can't": ("cannot",),
    "won't": ("will", "not"),
    "don't": ("do", "not"),
    "doesn't": ("does", "not"),
    "didn't": ("did", "not"),
    "isn't": ("is", "not"),
    "aren't": ("are", "not"),
    "wasn't": ("was", "not"),
    "weren't": ("were", "not"),
    "it's": ("it", "is"),
    "that's": ("that", "is"),
    "i'm": ("i", "am"),
    "you're": ("you", "are"),
    "we're": ("we", "are"),
    "they're": ("they", "are"),
    "i've": ("i", "have"),
    "we've": ("we", "have"),
    "you've": ("you", "have"),
    "i'll": ("i", "will"),
    "you'll": ("you", "will"),
    "we'll": ("we", "will"),
}


def normalize_words(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    tokens = re.findall(r"[^\W_]+(?:'[^\W_]+)*", text, flags=re.UNICODE)
    return [word for token in tokens for word in _CONTRACTIONS.get(token, (token,))]


def word_edits(reference: list[str], observed: list[str]) -> tuple[int, int, int]:
    """Return substitutions/deletions/insertions on a deterministic minimum-edit path."""
    if not reference or len(reference) > 500 or len(observed) > 500:
        raise ValueError(
            "content comparison requires 1–500 reference and at most 500 observed words"
        )
    # Each cell keeps (total, substitutions, deletions, insertions); tuple ordering
    # breaks ties consistently without implying a unique semantic explanation.
    row = [(i, 0, 0, i) for i in range(len(observed) + 1)]
    for i, left in enumerate(reference, 1):
        next_row = [(i, 0, i, 0)]
        for j, right in enumerate(observed, 1):
            diagonal = row[j - 1]
            deletion = row[j]
            insertion = next_row[j - 1]
            changed = int(left != right)
            options = [
                (diagonal[0] + changed, diagonal[1] + changed, diagonal[2], diagonal[3]),
                (deletion[0] + 1, deletion[1], deletion[2] + 1, deletion[3]),
                (insertion[0] + 1, insertion[1], insertion[2], insertion[3] + 1),
            ]
            next_row.append(min(options))
        row = next_row
    _, substitutions, deletions, insertions = row[-1]
    return substitutions, deletions, insertions


def _measure_pcm(path: Path, threshold_dbfs: float) -> tuple[float, int, int, int, int, int]:
    """Peak, full-scale count, edge samples and sample extremes for mono PCM16."""
    import math

    threshold = 32768 * 10 ** (threshold_dbfs / 20)
    peak = clipped = count = 0
    lowest, highest = 32767, -32768
    first = last = None
    try:
        with wave.open(str(path), "rb") as audio:
            if (
                audio.getnchannels() != 1
                or audio.getsampwidth() != 2
                or audio.getcomptype() != "NONE"
            ):
                raise ValueError("quality diagnostics require mono PCM16 WAV")
            while data := audio.readframes(65536):
                samples = array.array("h")
                samples.frombytes(data)
                if sys.byteorder != "little":
                    samples.byteswap()
                for value in samples:
                    amplitude = abs(value)
                    peak = max(peak, amplitude)
                    lowest = min(lowest, value)
                    highest = max(highest, value)
                    clipped += value in (-32768, 32767)
                    if amplitude >= threshold:
                        if first is None:
                            first = count
                        last = count
                    count += 1
    except wave.Error as exc:
        raise ValueError("quality diagnostics require standard mono PCM16 WAV") from exc
    if not peak or count == 0:
        raise ValueError("empty or silent audio")
    leading = first if first is not None else count
    trailing = count - 1 - last if last is not None else count
    return 20 * math.log10(peak / 32768), clipped, leading, trailing, lowest, highest


def analyze_quality(
    request: SynthesisRequest,
    result_root: Path,
    observations: ContentObservations | None = None,
    policy: QualityPolicy | None = None,
) -> QualityReport:
    request = SynthesisRequest.model_validate_json(canonical_bytes(request))
    policy = QualityPolicy.model_validate_json(canonical_bytes(policy or QualityPolicy()))
    result = validate_result_bundle(request, result_root, require_complete=False)
    if observations is not None:
        observations = ContentObservations.model_validate_json(canonical_bytes(observations))
        if observations.request_digest != digest(request):
            raise ValueError("content observations belong to another request")
        requested = {segment.segment_id for segment in request.segments.segments}
        if set(observations.segments) - requested:
            raise ValueError("content observations contain unknown segment IDs")
    translations = {item.segment_id: item.text for item in request.translation.translations}
    results = {item.segment_id: item for item in result.segments}
    rows = []
    for segment in request.segments.segments:
        item = results[segment.segment_id]
        obs = observations.segments.get(segment.segment_id) if observations else None
        if item.audio is None:
            if obs is not None:
                raise ValueError("observation cannot refer to missing segment audio")
            rows.append(
                SegmentQuality(
                    segment_id=segment.segment_id,
                    status="missing_audio",
                    content_status="not_provided",
                    flags=["missing_audio"],
                )
            )
            continue
        if obs is not None and obs.audio_sha256 != item.audio.sha256:
            raise ValueError("content observation belongs to different audio")
        peak, clipped, leading, trailing, lowest, highest = _measure_pcm(
            contained_file(result_root, item.audio.path), policy.silence_threshold_dbfs
        )
        if describe_audio(result_root, item.audio.path) != item.audio:
            raise ValueError("audio changed during quality analysis")
        flags = []
        if clipped:
            flags.append("full_scale_samples")
        if lowest == highest:
            flags.append("constant_audio")
        if peak < policy.minimum_peak_dbfs:
            flags.append("low_peak")
        if item.audio.duration_seconds < policy.minimum_duration_seconds:
            flags.append("short_audio")
        extras = {}
        content_status = "not_provided"
        if obs is not None:
            expected = normalize_words(translations[segment.segment_id])
            actual = normalize_words(obs.text)
            substitutions, deletions, insertions = word_edits(expected, actual)
            wer = (substitutions + deletions + insertions) / len(expected)
            content_status = (
                "needs_review" if wer > policy.word_error_review_threshold else "matches"
            )
            if content_status == "needs_review":
                flags.append("transcript_difference")
            extras = dict(
                observed_text=obs.text,
                observation_method=obs.method,
                reference_tokens=expected,
                observed_tokens=actual,
                substitutions=substitutions,
                deletions=deletions,
                insertions=insertions,
                word_error_rate=wer,
            )
        else:
            flags.append("content_not_checked")
        rows.append(
            SegmentQuality(
                segment_id=segment.segment_id,
                status="needs_review" if flags else "technical_checks_passed",
                audio_sha256=item.audio.sha256,
                sample_rate=item.audio.sample_rate,
                sample_count=item.audio.sample_count,
                peak_dbfs=peak,
                clipped_samples=clipped,
                leading_below_threshold_seconds=leading / item.audio.sample_rate,
                trailing_below_threshold_seconds=trailing / item.audio.sample_rate,
                content_status=content_status,
                flags=flags,
                **extras,
            )
        )
    status = (
        "partial"
        if any(row.status == "missing_audio" for row in rows)
        else ("needs_review" if any(row.flags for row in rows) else "technical_checks_passed")
    )
    return QualityReport(
        schema_version="1.0",
        record_type="maya_quality_report",
        request_digest=digest(request),
        result_digest=digest(result),
        observations_digest=digest(observations) if observations else None,
        policy=policy,
        status=status,
        segments=rows,
        human_listening_verified=False,
        speech_content_verified=False,
        notes=[
            "Full-scale samples indicate potential clipping, not proof of audible distortion.",
            "Below-threshold edge durations are measurements, not permission to trim.",
            "A constant or low-peak passage is a technical flag, not a quality verdict.",
            "Transcript comparison is a screening observation, not proof of spoken content.",
        ],
    )
