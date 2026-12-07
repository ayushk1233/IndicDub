"""Version 1.0 records and cross-record identity rules for the CPU/GPU boundary."""

import hashlib
import json
import unicodedata
from itertools import pairwise
from typing import Annotated, Literal, Self
from uuid import uuid4

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    field_validator,
    model_serializer,
    model_validator,
)

Identifier = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")]
Sha256 = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
Revision = Annotated[str, StringConstraints(pattern=r"^([a-f0-9]{40}|[a-f0-9]{64})$")]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Language = Annotated[str, StringConstraints(pattern=r"^[a-z]{2,3}(-[A-Za-z0-9]+)*$")]
Seconds = Annotated[float, Field(ge=0)]
PositiveSeconds = Annotated[float, Field(gt=0)]


def safe_relative_path(value: str) -> str:
    """Use one portable, unambiguous POSIX spelling for every bundle member."""
    parts = value.split("/")
    if (
        not value
        or unicodedata.normalize("NFC", value) != value
        or "\\" in value
        or ":" in value
        or any(ord(char) < 32 or ord(char) == 127 for char in value)
        or any(part in ("", ".", "..") or part.endswith((".", " ")) for part in parts)
    ):
        raise ValueError(f"unsafe relative path: {value!r}")
    return value


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)


class Versioned(Contract):
    # Required on read; writers must explicitly declare the wire version.
    schema_version: Literal["1.0"]


def canonical_bytes(record: BaseModel) -> bytes:
    return json.dumps(
        record.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def digest(record: BaseModel) -> str:
    return hashlib.sha256(canonical_bytes(record)).hexdigest()


def new_id(prefix: Literal["job", "attempt"]) -> str:
    if prefix not in ("job", "attempt"):
        raise ValueError("ID prefix must be job or attempt")
    return f"{prefix}-{uuid4().hex}"


class Interval(Contract):
    start_seconds: Seconds
    end_seconds: PositiveSeconds

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if self.end_seconds <= self.start_seconds:
            raise ValueError("end must be after start")
        return self

    @property
    def duration_seconds(self) -> float:
        return self.end_seconds - self.start_seconds


def stable_segment_id(source_sha256: str, interval: Interval) -> str:
    """Text corrections keep the ID; a changed source or cut gets a new ID."""
    identity = f"{source_sha256}:{interval.start_seconds.hex()}:{interval.end_seconds.hex()}"
    return "seg-" + hashlib.sha256(identity.encode("ascii")).hexdigest()[:24]


class FileAsset(Contract):
    path: str
    sha256: Sha256
    size_bytes: Annotated[int, Field(ge=0)]

    _safe_path = field_validator("path")(safe_relative_path)


class AudioAsset(FileAsset):
    format: Literal["wav"]
    sample_rate: Annotated[int, Field(gt=0, le=384000)]
    channels: Annotated[int, Field(ge=1, le=2)]
    sample_width_bytes: Literal[2, 3, 4]
    sample_count: Annotated[int, Field(gt=0)]  # Frames per channel, not interleaved samples.
    duration_seconds: PositiveSeconds

    @model_validator(mode="after")
    def measured_duration(self) -> Self:
        measured = self.sample_count / self.sample_rate
        if abs(self.duration_seconds - measured) > 1e-9:
            raise ValueError("audio duration must equal sample_count / sample_rate")
        return self


class SourceRecord(Versioned):
    job_id: Identifier
    source_sha256: Sha256
    original_filename: Text
    size_bytes: Annotated[int, Field(gt=0)]
    media_duration_seconds: PositiveSeconds
    excerpt: Interval
    source_language: Language

    @model_validator(mode="after")
    def excerpt_within_media(self) -> Self:
        if self.excerpt.end_seconds > self.media_duration_seconds:
            raise ValueError("excerpt extends past source media")
        return self


class JobRecord(Versioned):
    job_id: Identifier
    source_sha256: Sha256


class TranscriptPassage(Interval):
    text: Text


class TranscriptRecord(JobRecord):
    language: Language
    passages: Annotated[list[TranscriptPassage], Field(min_length=1)]
    method: Text  # e.g. manually reviewed, or an ASR model revision in later milestones.


class Segment(Interval):
    segment_id: Identifier
    slot_end_seconds: PositiveSeconds

    @model_validator(mode="after")
    def slot_contains_speech(self) -> Self:
        if self.slot_end_seconds < self.end_seconds:
            raise ValueError("slot ends before source speech ends")
        return self

    @property
    def available_seconds(self) -> float:
        return self.slot_end_seconds - self.start_seconds


def unique_ids(items: list, label: str) -> None:
    ids = [item.segment_id for item in items]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate {label} segment IDs")


class SegmentsRecord(JobRecord):
    segments: Annotated[list[Segment], Field(min_length=1)]

    @model_validator(mode="after")
    def no_collisions(self) -> Self:
        unique_ids(self.segments, "source")
        for previous, current in pairwise(self.segments):
            if previous.slot_end_seconds > current.start_seconds:
                raise ValueError("segments must be ordered with non-overlapping approved slots")
        return self


class TranslationItem(Contract):
    segment_id: Identifier
    text: Text
    compact_text: Text | None = None

    @model_serializer(mode="wrap")
    def serialize_item(self, handler):
        """Keep legacy request and review digests unchanged when no compact text exists."""
        value = handler(self)
        if self.compact_text is None:
            value.pop("compact_text", None)
        return value


class TranslationRecord(JobRecord):
    source_language: Language
    target_language: Language
    translations: Annotated[list[TranslationItem], Field(min_length=1)]
    method: Text

    @model_validator(mode="after")
    def no_duplicates(self) -> Self:
        unique_ids(self.translations, "translation")
        return self


class ReferenceRecord(JobRecord):
    audio: AudioAsset
    source_interval: Interval
    language: Language
    transcript: Text
    processing: list[Text]

    @model_validator(mode="after")
    def initial_reference_policy(self) -> Self:
        if not 3 <= self.audio.duration_seconds <= 10:
            raise ValueError("initial reference must contain 3–10 seconds of speech")
        if abs(self.source_interval.duration_seconds - self.audio.duration_seconds) > (
            1 / self.audio.sample_rate + 1e-9
        ):
            raise ValueError("reference duration differs from its source interval")
        return self


class ReviewRecord(JobRecord):
    transcript_digest: Sha256
    segments_digest: Sha256
    translation_digest: Sha256
    reference_digest: Sha256
    status: Literal["approved", "needs_changes"]
    reviewer: Text
    reviewed_at: AwareDatetime
    notes: list[Text]


def finite_settings(value: dict[str, JsonValue]) -> dict[str, JsonValue]:
    json.dumps(value, allow_nan=False)
    return value


class RuntimeSpec(Contract):
    engine_revision: Revision
    model_id: Literal["maya-research/maya2-native"]
    model_revision: Revision
    precision: Literal["fp16", "bf16", "fp32"]
    seed: Annotated[int, Field(ge=0, le=2**32 - 1)]
    inference_settings: dict[str, JsonValue]
    code: FileAsset
    environment_spec: FileAsset

    _finite_settings = field_validator("inference_settings")(finite_settings)


def check_inventory(inventory: list[FileAsset], required: list[FileAsset]) -> None:
    paths = [asset.path.casefold() for asset in inventory]
    if len(paths) != len(set(paths)):
        raise ValueError("duplicate inventory paths (including case aliases)")
    by_path = {asset.path: asset for asset in inventory}
    for asset in required:
        expected = FileAsset.model_validate(asset.model_dump(include=FileAsset.model_fields.keys()))
        if by_path.get(asset.path) != expected:
            raise ValueError(f"asset absent from inventory or inconsistent: {asset.path}")


class ReviewInputs(Versioned):
    job_id: Identifier
    source: SourceRecord
    transcript: TranscriptRecord
    segments: SegmentsRecord
    translation: TranslationRecord
    reference: ReferenceRecord

    @model_validator(mode="after")
    def consistent_inputs(self) -> Self:
        records = [
            self.source,
            self.transcript,
            self.segments,
            self.translation,
            self.reference,
        ]
        for record in records:
            if record.job_id != self.job_id or record.source_sha256 != self.source.source_sha256:
                raise ValueError("job/source identity mismatch")
        language = self.source.source_language
        if any(
            value != language
            for value in (
                self.transcript.language,
                self.translation.source_language,
                self.reference.language,
            )
        ):
            raise ValueError("source/reference/transcript language mismatch")
        if self.reference.source_interval.end_seconds > self.source.media_duration_seconds:
            raise ValueError("reference extends past source media")
        excerpt = self.source.excerpt
        for passage in self.transcript.passages:
            if (
                passage.start_seconds < excerpt.start_seconds
                or passage.end_seconds > excerpt.end_seconds
            ):
                raise ValueError("transcript outside selected original-media timeline")
        for segment in self.segments.segments:
            if (
                segment.start_seconds < excerpt.start_seconds
                or segment.slot_end_seconds > excerpt.end_seconds
            ):
                raise ValueError("segment outside selected original-media timeline")
        if {s.segment_id for s in self.segments.segments} != {
            t.segment_id for t in self.translation.translations
        }:
            raise ValueError("translation segment IDs differ from requested segments")
        return self


class SynthesisRequest(ReviewInputs):
    attempt_id: Identifier
    review: ReviewRecord
    runtime: RuntimeSpec
    inventory: list[FileAsset]

    @model_validator(mode="after")
    def approved_identity(self) -> Self:
        if (
            self.review.job_id != self.job_id
            or self.review.source_sha256 != self.source.source_sha256
        ):
            raise ValueError("review job/source identity mismatch")
        if self.review.status != "approved":
            raise ValueError("text, boundaries, and reference need approval before synthesis")
        for name in ("transcript", "segments", "translation", "reference"):
            if getattr(self.review, f"{name}_digest") != digest(getattr(self, name)):
                raise ValueError(f"review no longer matches {name}")
        check_inventory(
            self.inventory, [self.reference.audio, self.runtime.code, self.runtime.environment_spec]
        )
        return self


class RuntimeReceipt(Contract):
    engine_revision: Revision
    model_id: Literal["maya-research/maya2-native"]
    model_revision: Revision
    precision: Literal["fp16", "bf16", "fp32"]
    seed: Annotated[int, Field(ge=0, le=2**32 - 1)]
    inference_settings: dict[str, JsonValue]
    code_sha256: Sha256
    environment_spec_sha256: Sha256

    _finite_settings = field_validator("inference_settings")(finite_settings)

    @classmethod
    def from_spec(cls, spec: RuntimeSpec) -> Self:
        return cls(
            **spec.model_dump(exclude={"code", "environment_spec"}),
            code_sha256=spec.code.sha256,
            environment_spec_sha256=spec.environment_spec.sha256,
        )


class SegmentResult(Contract):
    segment_id: Identifier
    status: Literal["succeeded", "failed", "pending"]
    audio: AudioAsset | None = None
    error: Text | None = None

    @model_validator(mode="after")
    def coherent_status(self) -> Self:
        if self.status == "succeeded":
            if self.audio is None or self.error is not None:
                raise ValueError("successful result requires audio and no error")
        elif self.audio is not None or (self.status == "failed" and self.error is None):
            raise ValueError("unsuccessful results cannot carry audio; failures require an error")
        return self


class SynthesisResult(JobRecord):
    attempt_id: Identifier
    request_digest: Sha256
    status: Literal["complete", "partial", "failed"]
    segments: Annotated[list[SegmentResult], Field(min_length=1)]
    actual_runtime: RuntimeReceipt
    dependency_freeze: FileAsset
    logs: FileAsset
    patch_receipts: list[FileAsset]
    recovery_receipts: list[FileAsset]
    inventory: list[FileAsset]

    @model_validator(mode="after")
    def completion_and_inventory(self) -> Self:
        unique_ids(self.segments, "result")
        statuses = [segment.status for segment in self.segments]
        if self.status == "complete" and any(status != "succeeded" for status in statuses):
            raise ValueError("complete result contains unfinished segments")
        if self.status == "partial" and all(status == "succeeded" for status in statuses):
            raise ValueError("all-success result must be marked complete")
        if self.status == "failed" and any(status != "failed" for status in statuses):
            raise ValueError("failed result must explain every failed segment")
        audio = [segment.audio for segment in self.segments if segment.audio is not None]
        if len({asset.path for asset in audio}) != len(audio):
            raise ValueError("each segment must have its own generation file")
        check_inventory(
            self.inventory,
            [
                *audio,
                self.dependency_freeze,
                self.logs,
                *self.patch_receipts,
                *self.recovery_receipts,
            ],
        )
        return self


def validate_result(
    request: SynthesisRequest, result: SynthesisResult, *, require_complete: bool = True
) -> None:
    # Frozen models still contain mutable lists/dicts; validate again at this boundary.
    request = SynthesisRequest.model_validate_json(canonical_bytes(request))
    result = SynthesisResult.model_validate_json(canonical_bytes(result))
    if result.request_digest != digest(request):
        raise ValueError("result belongs to a changed or different request")
    if (result.job_id, result.attempt_id, result.source_sha256) != (
        request.job_id,
        request.attempt_id,
        request.source.source_sha256,
    ):
        raise ValueError("result job/attempt/source identity mismatch")
    if {item.segment_id for item in result.segments} != {
        item.segment_id for item in request.segments.segments
    }:
        raise ValueError("missing or extra result segment IDs")
    if canonical_bytes(result.actual_runtime) != canonical_bytes(
        RuntimeReceipt.from_spec(request.runtime)
    ):
        raise ValueError("actual runtime differs from requested model/settings/precision/code")
    if require_complete and result.status != "complete":
        raise ValueError(f"attempt is {result.status}; assembly requires complete results")


class Placement(Interval):
    segment_id: Identifier
    audio_sha256: Sha256


class AssemblyRecord(JobRecord):
    attempt_id: Identifier
    request_digest: Sha256
    result_digest: Sha256
    timeline: Interval
    placements: Annotated[list[Placement], Field(min_length=1)]
    output: FileAsset
    speech_only_replacement: Literal[True]

    @model_validator(mode="after")
    def no_collisions(self) -> Self:
        unique_ids(self.placements, "placement")
        for placement in self.placements:
            if (
                placement.start_seconds < self.timeline.start_seconds
                or placement.end_seconds > self.timeline.end_seconds
            ):
                raise ValueError("placement outside original-media timeline")
        for previous, current in pairwise(self.placements):
            if previous.end_seconds > current.start_seconds:
                raise ValueError("placements must be ordered and cannot overlap")
        return self


def validate_assembly(
    assembly: AssemblyRecord, request: SynthesisRequest, result: SynthesisResult
) -> None:
    assembly = AssemblyRecord.model_validate_json(canonical_bytes(assembly))
    validate_result(request, result)
    if (
        assembly.job_id,
        assembly.attempt_id,
        assembly.source_sha256,
        assembly.request_digest,
        assembly.result_digest,
        assembly.timeline,
    ) != (
        request.job_id,
        request.attempt_id,
        request.source.source_sha256,
        digest(request),
        digest(result),
        request.source.excerpt,
    ):
        raise ValueError("assembly provenance/timeline mismatch")
    by_id = {segment.segment_id: segment for segment in request.segments.segments}
    audio_by_id = {segment.segment_id: segment.audio for segment in result.segments}
    if {placement.segment_id for placement in assembly.placements} != set(by_id):
        raise ValueError("missing or extra assembly placements")
    for placement in assembly.placements:
        segment, audio = by_id[placement.segment_id], audio_by_id[placement.segment_id]
        if placement.audio_sha256 != audio.sha256:
            raise ValueError("assembly uses different audio")
        if abs(placement.duration_seconds - audio.duration_seconds) > 1 / audio.sample_rate:
            raise ValueError("assembly must preserve complete natural-duration speech")
        if (
            placement.start_seconds < segment.start_seconds
            or placement.end_seconds > segment.slot_end_seconds
        ):
            raise ValueError("unhandled duration overrun or placement outside approved slot")


SCHEMAS = {
    "inputs": ReviewInputs,
    "source": SourceRecord,
    "transcript": TranscriptRecord,
    "segments": SegmentsRecord,
    "translation": TranslationRecord,
    "reference": ReferenceRecord,
    "review": ReviewRecord,
    "request": SynthesisRequest,
    "result": SynthesisResult,
    "assembly": AssemblyRecord,
}
