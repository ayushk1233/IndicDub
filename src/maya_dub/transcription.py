"""Backend-independent, unreviewed ASR drafts with source-relative timestamps.

Recognizers run outside this module. This adapter validates their output against
an already extracted PCM excerpt; it never loads a model or approves transcript text.
"""

from pathlib import Path
from typing import Annotated, Literal, Protocol, Self

from pydantic import Field, JsonValue, model_validator

from maya_dub.bundles.io import describe_audio, describe_file, read_record
from maya_dub.contracts import (
    AudioAsset,
    Contract,
    Identifier,
    Interval,
    Language,
    Revision,
    Sha256,
    SourceRecord,
    Text,
    TranscriptPassage,
    TranscriptRecord,
    Versioned,
)
from maya_dub.media import IngestRecord


class ASRWord(Interval):
    text: str = Field(min_length=1)
    probability: Annotated[float, Field(ge=0, le=1)] | None = None


class RawASRWord(Contract):
    """Unadjusted word-level recognizer observation, including zero-duration words."""

    start_seconds: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    end_seconds: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    text: str = Field(min_length=1)
    probability: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)] | None = None

    @model_validator(mode="after")
    def valid_interval(self) -> Self:
        if self.end_seconds < self.start_seconds:
            raise ValueError("raw word ends before it starts")
        return self


class ASRChunk(Interval):
    text: str = Field(min_length=1)
    words: list[ASRWord] = Field(default_factory=list)
    raw_word_observations: list[RawASRWord] = Field(default_factory=list)
    word_timing_issues: list[Literal["outside_segment", "unordered", "zero_duration"]] = Field(
        default_factory=list
    )

    @model_validator(mode="after")
    def valid_words(self) -> Self:
        previous = self.start_seconds
        for word in self.words:
            if word.start_seconds < previous or word.end_seconds > self.end_seconds:
                raise ValueError("word timestamps must be ordered and inside their chunk")
            previous = word.start_seconds
        if not self.text.strip():
            raise ValueError("chunk text must not be blank")
        if self.raw_word_observations:
            actual = _word_timing_issues(
                self.start_seconds, self.end_seconds, self.raw_word_observations
            )
            if self.word_timing_issues != actual:
                raise ValueError("raw word timing issues do not match observations")
            if actual and self.words:
                raise ValueError("ambiguous raw word timing cannot be marked as validated")
            if not actual and [word.model_dump() for word in self.words] != [
                word.model_dump() for word in self.raw_word_observations
            ]:
                raise ValueError("validated words differ from raw observations")
        elif self.word_timing_issues:
            raise ValueError("word timing issues require raw observations")
        return self


def _word_timing_issues(start: float, end: float, words: list[RawASRWord]) -> list[str]:
    issues = []
    if any(word.start_seconds < start or word.end_seconds > end for word in words):
        issues.append("outside_segment")
    if any(b.start_seconds < a.start_seconds for a, b in zip(words, words[1:], strict=False)):
        issues.append("unordered")
    if any(word.start_seconds == word.end_seconds for word in words):
        issues.append("zero_duration")
    return issues


class ASRProvenance(Contract):
    engine: Text
    engine_version: Text
    model_id: Text
    model_revision: Revision
    model_files_sha256: Sha256
    language: Language
    settings: dict[str, JsonValue]


class ASRDraft(Versioned):
    record_type: Literal["maya_asr_draft"] = "maya_asr_draft"
    status: Literal["unreviewed"] = "unreviewed"
    job_id: Identifier
    source_sha256: Sha256
    audio: AudioAsset
    source_interval: Interval
    provenance: ASRProvenance
    chunks: list[ASRChunk] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_timeline(self) -> Self:
        interval = self.source_interval
        if (
            abs(interval.duration_seconds - self.audio.duration_seconds)
            > 1 / self.audio.sample_rate
        ):
            raise ValueError("excerpt audio duration does not match source interval")
        previous = interval.start_seconds
        for chunk in self.chunks:
            if chunk.start_seconds < previous or chunk.end_seconds > interval.end_seconds:
                raise ValueError("chunks must be ordered and inside the source interval")
            previous = chunk.start_seconds
        return self

    def transcript(self) -> TranscriptRecord:
        """Produce editable source-timed passages; this is not a review approval."""
        return TranscriptRecord(
            schema_version="1.0",
            job_id=self.job_id,
            source_sha256=self.source_sha256,
            language=self.provenance.language,
            passages=[
                TranscriptPassage(
                    start_seconds=chunk.start_seconds,
                    end_seconds=chunk.end_seconds,
                    text=chunk.text,
                )
                for chunk in self.chunks
            ],
            method=(
                f"Unreviewed {self.provenance.engine} {self.provenance.engine_version}; "
                f"{self.provenance.model_id}@{self.provenance.model_revision}"
            ),
        )


def prepare_asr_draft(
    source: SourceRecord,
    audio: AudioAsset,
    source_interval: Interval,
    provenance: ASRProvenance,
    relative_chunks: list[ASRChunk],
) -> ASRDraft:
    """Convert recognizer timestamps from excerpt-relative to original-media seconds.

    The caller must verify audio bytes against its AudioAsset and bind the excerpt to
    the source when cutting it. Returned timestamps and text still require review.
    """
    if source_interval.end_seconds > source.media_duration_seconds:
        raise ValueError("ASR input extends past source")
    if provenance.language != source.source_language:
        raise ValueError("ASR language differs from declared source language")
    offset = source_interval.start_seconds
    chunks = [
        ASRChunk(
            start_seconds=chunk.start_seconds + offset,
            end_seconds=chunk.end_seconds + offset,
            text=chunk.text,
            words=[
                ASRWord(
                    start_seconds=word.start_seconds + offset,
                    end_seconds=word.end_seconds + offset,
                    text=word.text,
                    probability=word.probability,
                )
                for word in chunk.words
            ],
            raw_word_observations=[
                RawASRWord(
                    start_seconds=word.start_seconds + offset,
                    end_seconds=word.end_seconds + offset,
                    text=word.text,
                    probability=word.probability,
                )
                for word in chunk.raw_word_observations
            ],
            word_timing_issues=chunk.word_timing_issues,
        )
        for chunk in relative_chunks
    ]
    return ASRDraft(
        schema_version="1.0",
        job_id=source.job_id,
        source_sha256=source.source_sha256,
        audio=audio,
        source_interval=source_interval,
        provenance=provenance,
        chunks=chunks,
    )


def _verified_ingest(job: Path) -> tuple[SourceRecord, IngestRecord]:
    """Read and recheck the original video and exact excerpt."""
    source = read_record(job / "source.json", SourceRecord)
    ingest = read_record(job / "ingest.json", IngestRecord)
    if job.name != source.job_id or ingest.source != source:
        raise ValueError("ingestion record does not match job source")
    if describe_file(job, ingest.source_copy.path) != ingest.source_copy:
        raise ValueError("source video changed since ingestion")
    if describe_audio(job, ingest.excerpt_audio.path) != ingest.excerpt_audio:
        raise ValueError("ASR excerpt changed since ingestion")
    return source, ingest


def prepare_ingested_asr_draft(
    job: Path, provenance: ASRProvenance, relative_chunks: list[ASRChunk]
) -> ASRDraft:
    """Bind recognizer output to a checked job excerpt and source snapshot."""
    source, ingest = _verified_ingest(job)
    return prepare_asr_draft(
        source, ingest.excerpt_audio, source.excerpt, provenance, relative_chunks
    )


class CPURecognizer(Protocol):
    """Injected local recognizer; implementations must report their actual settings.

    No recognizer, model loading, or download is provided by this protocol.
    """

    def provenance(self) -> ASRProvenance: ...

    def transcribe(self, audio_path: Path, language: str) -> list[ASRChunk]: ...


def transcribe_ingested(job: Path, recognizer: CPURecognizer) -> ASRDraft:
    """Run an injected recognizer on verified local audio and return an unreviewed draft.

    The adapter's CPU setting and model provenance are self-reported, not a hardware
    attestation. Files are checked both before and after recognition; a changed job
    is rejected rather than producing a draft tied to stale input evidence.
    """
    source, ingest = _verified_ingest(job)
    provenance = recognizer.provenance()
    if not isinstance(provenance, ASRProvenance):
        raise ValueError("recognizer must provide typed provenance")
    if provenance.settings.get("device") != "cpu":
        raise ValueError("recognizer must explicitly report CPU execution")
    if provenance.language != source.source_language:
        raise ValueError("ASR language differs from declared source language")
    chunks = recognizer.transcribe(job / ingest.excerpt_audio.path, source.source_language)
    source_after, ingest_after = _verified_ingest(job)
    if source_after != source or ingest_after != ingest:
        raise ValueError("ingestion record changed during recognition")
    if recognizer.provenance() != provenance:
        raise ValueError("recognizer provenance changed during recognition")
    return prepare_asr_draft(source, ingest.excerpt_audio, source.excerpt, provenance, chunks)


def _model_tree_sha256(model_dir: Path) -> str:
    """Hash relative names and file bytes of a complete local model without symlinks."""
    import hashlib
    import os

    if model_dir.is_symlink() or not model_dir.is_dir():
        raise ValueError("ASR model must be a local, non-symlink directory")
    entries = []
    for parent, directories, files in os.walk(model_dir, followlinks=False):
        for name in [*directories, *files]:
            if (Path(parent) / name).is_symlink():
                raise ValueError("ASR model directory must not contain symlinks")
        for name in files:
            path = Path(parent) / name
            if not path.is_file():
                raise ValueError("ASR model assets must be regular files")
            entries.append(path)
    if not {"model.bin", "config.json", "tokenizer.json"}.issubset(
        {p.relative_to(model_dir).as_posix() for p in entries}
    ):
        raise ValueError("local ASR model requires model.bin, config.json and tokenizer.json")
    tree = hashlib.sha256()
    for path in sorted(entries, key=lambda p: p.relative_to(model_dir).as_posix()):
        name = path.relative_to(model_dir).as_posix().encode("utf-8")
        content = hashlib.sha256()
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                content.update(chunk)
        tree.update(len(name).to_bytes(8, "big"))
        tree.update(name)
        tree.update(content.digest())
    return tree.hexdigest()


class FasterWhisperCPU:
    """Run a user-provided, locally cached CTranslate2 Whisper model on CPU only.

    No model download or recognizer execution happens during ordinary CLI imports.
    The declared revision identifies the supplied model source; the content digest
    records actual local files but is not independent proof of that revision.
    """

    def __init__(
        self,
        model_dir: Path,
        model_id: str,
        model_revision: str,
        language: str,
        *,
        compute_type: str = "int8",
        beam_size: int = 5,
        cpu_threads: int = 0,
    ):
        from importlib.metadata import PackageNotFoundError, version

        if compute_type not in {"int8", "float32"}:
            raise ValueError("CPU ASR compute type must be int8 or float32")
        if not 1 <= beam_size <= 10 or not 0 <= cpu_threads <= 256:
            raise ValueError("invalid CPU ASR beam size or thread count")
        self.model_dir = model_dir.expanduser().absolute()
        model_hash = _model_tree_sha256(self.model_dir)
        try:
            engine_version = version("faster-whisper")
        except PackageNotFoundError as exc:
            raise ValueError("install the optional draft dependencies for CPU ASR") from exc
        self._provenance = ASRProvenance(
            engine="faster-whisper",
            engine_version=engine_version,
            model_id=model_id,
            model_revision=model_revision,
            model_files_sha256=model_hash,
            language=language,
            settings={
                "device": "cpu",
                "compute_type": compute_type,
                "beam_size": beam_size,
                "cpu_threads": cpu_threads,
                "word_timestamps": True,
                "task": "transcribe",
                "vad_filter": False,
                "condition_on_previous_text": False,
                "local_files_only": True,
            },
        )

    def provenance(self) -> ASRProvenance:
        if _model_tree_sha256(self.model_dir) != self._provenance.model_files_sha256:
            raise ValueError("ASR model files changed during recognition")
        return self._provenance.model_copy(deep=True)

    def transcribe(self, audio_path: Path, language: str) -> list[ASRChunk]:
        if language != self._provenance.language:
            raise ValueError("ASR language differs from declared source language")
        self.provenance()
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise ValueError("install the optional draft dependencies for CPU ASR") from exc
        settings = self._provenance.settings
        model = WhisperModel(
            str(self.model_dir),
            device="cpu",
            compute_type=settings["compute_type"],
            cpu_threads=settings["cpu_threads"],
            num_workers=1,
            local_files_only=True,
        )
        segments, info = model.transcribe(
            str(audio_path),
            language=language,
            task="transcribe",
            beam_size=settings["beam_size"],
            word_timestamps=True,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        chunks = []
        for segment in segments:
            if not segment.text.strip():
                if segment.words:
                    raise ValueError("recognizer returned words in an empty segment")
                continue
            raw_words = [
                RawASRWord(
                    start_seconds=word.start,
                    end_seconds=word.end,
                    text=word.word,
                    probability=word.probability,
                )
                for word in (segment.words or [])
            ]
            issues = _word_timing_issues(segment.start, segment.end, raw_words)
            chunks.append(
                ASRChunk(
                    start_seconds=segment.start,
                    end_seconds=segment.end,
                    text=segment.text,
                    words=[]
                    if issues
                    else [ASRWord.model_validate(word.model_dump()) for word in raw_words],
                    raw_word_observations=raw_words,
                    word_timing_issues=issues,
                )
            )
        self.provenance()
        if not chunks:
            raise ValueError("recognizer returned no transcribed speech; review input and settings")
        duration = getattr(info, "duration", None) if info is not None else None
        if duration and duration >= 10:
            last_end = max(chunk.end_seconds for chunk in chunks)
            if last_end < 0.25 * duration:
                raise ValueError(
                    f"recognizer covered only {last_end:.1f}s of {duration:.1f}s of audio; "
                    "the draft looks truncated. Review the model, language and excerpt before "
                    "approving text."
                )
        return chunks
