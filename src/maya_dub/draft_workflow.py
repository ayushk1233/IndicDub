"""Turn ASR output into timed passages and prepare drafts for human review.

Segmentation uses transcript timings. Continuation and breath-group suggestions
use punctuation and measured pauses, and require independent review.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal

from maya_dub.bundles.io import describe_audio, read_record, write_record_new
from maya_dub.contracts import (
    Contract,
    Identifier,
    ReferenceRecord,
    ReviewInputs,
    ReviewRecord,
    Segment,
    SegmentsRecord,
    Sha256,
    SourceRecord,
    TranscriptPassage,
    TranscriptRecord,
    digest,
)
from maya_dub.languages import supports_synthesis
from maya_dub.media import IngestRecord
from maya_dub.review import load_snapshot, prepare_review
from maya_dub.transcription import ASRDraft, CPURecognizer, _verified_ingest, transcribe_ingested
from maya_dub.translation_draft import CPUTranslator, TranslationDraft, translate_segments


class DraftSegmentation(Contract):
    """Unreviewed transcript and timed passages bound to the ASR draft."""

    record_type: Literal["maya_draft_segmentation"] = "maya_draft_segmentation"
    schema_version: Literal["1.0"] = "1.0"
    asr_digest: Sha256
    group_sizes: list[int] | None = None
    split_sentences: bool = False
    transcript: TranscriptRecord
    segments: SegmentsRecord
    source_texts: dict[Identifier, str]
    status: Literal["unreviewed"] = "unreviewed"


def _sentence_groups(draft: ASRDraft) -> list[list]:
    """Split each recognizer chunk at punctuation, pauses or a hard duration cap.

    Word timings are the only evidence used. Every produced span keeps absolute
    source times and requires review; a split is not a verified sentence boundary.
    """
    groups = []
    current = []
    for chunk in draft.chunks:
        # A quarantined chunk may have no adjusted words but still exposes raw
        # observations; use them for cuts rather than keeping a 20-second block whole.
        words = chunk.words or [
            word for word in chunk.raw_word_observations if word.end_seconds > word.start_seconds
        ]
        if not words:
            if current:
                groups.append(current)
                current = []
            groups.append([chunk])
            continue
        for index, word in enumerate(words):
            if current and word.end_seconds - current[0].start_seconds > 12.0:
                groups.append(current)
                current = []
            current.append(word)
            next_word = words[index + 1] if index + 1 < len(words) else None
            duration = word.end_seconds - current[0].start_seconds
            gap = next_word.start_seconds - word.end_seconds if next_word is not None else None
            ends_sentence = word.text.strip().endswith((".", "?", "!", "।", "…"))
            pause_break = gap is not None and gap >= 0.6 and duration >= 2.0
            if next_word is None or ends_sentence or pause_break:
                groups.append(current)
                current = []
    if current:
        groups.append(current)

    def is_word_group(group) -> bool:
        return bool(group) and not hasattr(group[0], "words")

    def fragment(group) -> bool:
        if not is_word_group(group):
            return False
        # Sub-second passages cannot hold an English translation or a readable
        # subtitle cue; merge them even when they are complete short sentences.
        return group[-1].end_seconds - group[0].start_seconds < 1.0

    merged: list[list] = []
    for index, group in enumerate(groups):
        if not fragment(group):
            merged.append(group)
            continue
        if merged and is_word_group(merged[-1]):
            combined = merged[-1] + group
            if combined[-1].end_seconds - combined[0].start_seconds <= 14.0:
                merged[-1] = combined
                continue
        if index + 1 < len(groups) and is_word_group(groups[index + 1]):
            groups[index + 1] = group + groups[index + 1]
            continue
        merged.append(group)

    # Sentence splitting alone leaves many two-second passages, which sound choppy
    # when synthesized and are hard to translate with context. Merge neighbouring
    # sentences up to a normal spoken-thought length, but never across a real pause.
    passages: list[list] = []
    for group in merged:
        if passages and is_word_group(passages[-1]) and is_word_group(group):
            previous = passages[-1]
            previous_seconds = previous[-1].end_seconds - previous[0].start_seconds
            group_seconds = group[-1].end_seconds - group[0].start_seconds
            combined_seconds = group[-1].end_seconds - previous[0].start_seconds
            pause = group[0].start_seconds - previous[-1].end_seconds
            if (
                pause < 0.8
                and min(previous_seconds, group_seconds) < 4.0
                and combined_seconds <= 12.0
            ):
                passages[-1] = previous + group
                continue
        passages.append(group)
    return passages


def segment_asr_draft(
    draft: ASRDraft,
    group_sizes: list[int] | None = None,
    split_sentences: bool = False,
) -> DraftSegmentation:
    """Group chunks, or split them at measured sentence/pause edges, for review."""
    draft = ASRDraft.model_validate_json(draft.model_dump_json())
    identity = digest(draft)
    if split_sentences and group_sizes is not None:
        raise ValueError("sentence splitting and explicit chunk grouping are exclusive")
    if group_sizes is not None and (
        not group_sizes
        or any(type(size) is not int or size <= 0 for size in group_sizes)
        or sum(group_sizes) != len(draft.chunks)
    ):
        raise ValueError("group sizes must be positive and cover every ASR chunk exactly")
    transcript_data = draft.transcript()
    segments = []
    texts = {}
    passages = []
    previous_end = None
    if split_sentences:
        spans = _sentence_groups(draft)
        for index, span in enumerate(spans):
            if hasattr(span[0], "words"):
                start, end = span[0].start_seconds, span[0].end_seconds
                text = span[0].text.strip()
            else:
                start = span[0].start_seconds
                end = max(span[-1].end_seconds, start + 1 / draft.audio.sample_rate)
                text = " ".join(word.text.strip() for word in span)
            if previous_end is not None and start < previous_end:
                raise ValueError("sentence spans overlap; correct boundaries before segmentation")
            previous_end = end
            segment_id = "seg-" + sha256(f"{identity}:sentence:{index}".encode()).hexdigest()[:24]
            segments.append(
                Segment(
                    segment_id=segment_id,
                    start_seconds=start,
                    end_seconds=end,
                    slot_end_seconds=end,
                )
            )
            passages.append(TranscriptPassage(start_seconds=start, end_seconds=end, text=text))
            texts[segment_id] = text
    else:
        groups = group_sizes if group_sizes is not None else [1] * len(draft.chunks)
        offset = 0
        for size in groups:
            chunk_group = draft.chunks[offset : offset + size]
            for chunk in chunk_group:
                if previous_end is not None and chunk.start_seconds < previous_end:
                    raise ValueError("ASR chunks overlap; correct boundaries before segmentation")
                previous_end = chunk.end_seconds
            key = str(offset) if size == 1 else f"{offset}-{offset + size}"
            segment_id = "seg-" + sha256(f"{identity}:{key}".encode()).hexdigest()[:24]
            text = " ".join(chunk.text.strip() for chunk in chunk_group)
            start = chunk_group[0].start_seconds
            end = chunk_group[-1].end_seconds
            segments.append(
                Segment(
                    segment_id=segment_id,
                    start_seconds=start,
                    end_seconds=end,
                    slot_end_seconds=end,
                )
            )
            passages.append(TranscriptPassage(start_seconds=start, end_seconds=end, text=text))
            texts[segment_id] = passages[-1].text
            offset += size
    transcript = transcript_data.model_copy(update={"passages": passages})
    transcript = TranscriptRecord.model_validate_json(transcript.model_dump_json())
    record = SegmentsRecord(
        schema_version="1.0",
        job_id=draft.job_id,
        source_sha256=draft.source_sha256,
        segments=segments,
    )
    return DraftSegmentation(
        asr_digest=identity,
        group_sizes=group_sizes,
        split_sentences=split_sentences,
        transcript=transcript,
        segments=record,
        source_texts=texts,
    )


# Join text that continues across an ASR passage boundary.
#: Final characters that mark a real sentence edge rather than a continuation.
TERMINAL_MARKERS = frozenset({".", "!", "?", "।", "॥", "…"})

SkipReason = Literal[
    "empty_text",
    "terminal_punctuation",
    "gap_exceeds_max",
    "max_duration_exceeded",
]


@dataclass(frozen=True)
class ContinuationMerge:
    """One merged passage and the source segments it replaced."""

    from_ids: tuple[str, ...]
    to_id: str
    text: str
    start_seconds: float
    end_seconds: float
    slot_end_seconds: float


@dataclass(frozen=True)
class ContinuationSkip:
    """A boundary that was considered but left unmerged, with the reason why."""

    previous_ids: tuple[str, ...]
    next_id: str
    reason: SkipReason
    gap_seconds: float
    combined_slot_seconds: float


@dataclass(frozen=True)
class ContinuationReport:
    """Deterministic record of merges and skipped boundaries."""

    merges: tuple[ContinuationMerge, ...]
    skipped: tuple[ContinuationSkip, ...]


def _validate_max_gap(max_gap_s: float) -> None:
    if isinstance(max_gap_s, bool) or not math.isfinite(max_gap_s) or max_gap_s < 0:
        raise ValueError("max_gap_s must be finite and non-negative")


def text_continues(
    text: str,
    next_text: str,
    gap_s: float,
    *,
    max_gap_s: float = 0.5,
) -> bool:
    """Return whether ``text`` runs into ``next_text`` without a real sentence edge.

    True only when ``text`` does not end in a terminal marker (``. ! ? । ॥ …``),
    ``next_text`` has non-space content, and ``gap_s <= max_gap_s``. No meaning is
    inferred beyond that punctuation and measured-gap evidence.
    """
    _validate_max_gap(max_gap_s)
    if isinstance(gap_s, bool) or not math.isfinite(gap_s):
        raise ValueError("gap_s must be finite")
    stripped = text.rstrip()
    if not stripped or not next_text.strip():
        return False
    if gap_s > max_gap_s:
        return False
    return stripped[-1] not in TERMINAL_MARKERS


def _skip_reason(
    text: str,
    next_text: str,
    gap_s: float,
    combined_slot_seconds: float,
    *,
    max_gap_s: float,
    max_merged_seconds: float,
) -> SkipReason | None:
    stripped = text.rstrip()
    if not stripped or not next_text.strip():
        return "empty_text"
    if stripped[-1] in TERMINAL_MARKERS:
        return "terminal_punctuation"
    if gap_s > max_gap_s:
        return "gap_exceeds_max"
    if combined_slot_seconds > max_merged_seconds:
        return "max_duration_exceeded"
    return None


def merged_segment_id(source_ids: Sequence[str]) -> str:
    """Return a stable ID derived only from the merged source segment IDs."""
    if not source_ids:
        raise ValueError("at least one source segment ID is required")
    identity = ":".join(source_ids)
    return "seg-" + sha256(identity.encode("utf-8")).hexdigest()[:24]


def _joined_text(texts: Sequence[str]) -> str:
    joined = " ".join(part.strip() for part in texts if part.strip())
    if not joined:
        raise ValueError("source text is empty; refusing to merge without text")
    return joined


def merge_continuation_segments(
    segmentation: DraftSegmentation,
    *,
    max_gap_s: float = 0.5,
    max_merged_seconds: float = 12.0,
) -> tuple[DraftSegmentation, ContinuationReport]:
    """Merge adjacent single-speaker passages that continue mid-sentence.

    A merge happens only when the current passage's text does not end in a
    terminal marker, the measured gap is at most ``max_gap_s``, and the combined
    slot duration (including internal gaps) is at most ``max_merged_seconds``.
    Order, source texts, transcript passages, and ASR/job/source identity are
    preserved. Every boundary that is not merged is listed in the report with a
    reason. Overlapping slots are rejected rather than repaired.
    """
    _validate_max_gap(max_gap_s)
    if (
        isinstance(max_merged_seconds, bool)
        or not math.isfinite(max_merged_seconds)
        or max_merged_seconds <= 0
    ):
        raise ValueError("max_merged_seconds must be finite and positive")

    source_segments = list(segmentation.segments.segments)
    passages = segmentation.transcript.passages
    if len(passages) != len(source_segments):
        raise ValueError("transcript passages do not align with segments")

    merged_segments: list[Segment] = []
    merged_passages: list[TranscriptPassage] = []
    merged_texts: dict[str, str] = {}
    merges: list[ContinuationMerge] = []
    skipped: list[ContinuationSkip] = []

    index = 0
    while index < len(source_segments):
        group = [source_segments[index]]
        group_texts = [segmentation.source_texts[source_segments[index].segment_id]]

        while True:
            next_index = index + len(group)
            if next_index >= len(source_segments):
                break
            candidate = source_segments[next_index]
            last = group[-1]
            if candidate.start_seconds < last.slot_end_seconds:
                raise ValueError("segments overlap; correct boundaries before merging")
            gap_s = candidate.start_seconds - last.end_seconds
            combined_slot_seconds = candidate.slot_end_seconds - group[0].start_seconds
            reason = _skip_reason(
                group_texts[-1],
                segmentation.source_texts[candidate.segment_id],
                gap_s,
                combined_slot_seconds,
                max_gap_s=max_gap_s,
                max_merged_seconds=max_merged_seconds,
            )
            if reason is not None:
                skipped.append(
                    ContinuationSkip(
                        previous_ids=tuple(segment.segment_id for segment in group),
                        next_id=candidate.segment_id,
                        reason=reason,
                        gap_seconds=gap_s,
                        combined_slot_seconds=combined_slot_seconds,
                    )
                )
                break
            group.append(candidate)
            group_texts.append(segmentation.source_texts[candidate.segment_id])

        source_ids = tuple(segment.segment_id for segment in group)
        text = _joined_text(group_texts)
        segment_id = source_ids[0] if len(source_ids) == 1 else merged_segment_id(source_ids)
        start_seconds = group[0].start_seconds
        end_seconds = group[-1].end_seconds
        slot_end_seconds = group[-1].slot_end_seconds

        merged_segments.append(
            Segment(
                segment_id=segment_id,
                start_seconds=start_seconds,
                end_seconds=end_seconds,
                slot_end_seconds=slot_end_seconds,
            )
        )
        merged_passages.append(
            TranscriptPassage(
                start_seconds=start_seconds,
                end_seconds=end_seconds,
                text=text,
            )
        )
        merged_texts[segment_id] = text
        if len(source_ids) > 1:
            merges.append(
                ContinuationMerge(
                    from_ids=source_ids,
                    to_id=segment_id,
                    text=text,
                    start_seconds=start_seconds,
                    end_seconds=end_seconds,
                    slot_end_seconds=slot_end_seconds,
                )
            )
        index += len(group)

    transcript = TranscriptRecord.model_validate_json(
        segmentation.transcript.model_copy(update={"passages": merged_passages}).model_dump_json()
    )
    segments = SegmentsRecord(
        schema_version="1.0",
        job_id=segmentation.segments.job_id,
        source_sha256=segmentation.segments.source_sha256,
        segments=merged_segments,
    )
    result = DraftSegmentation(
        asr_digest=segmentation.asr_digest,
        group_sizes=segmentation.group_sizes,
        split_sentences=segmentation.split_sentences,
        transcript=transcript,
        segments=segments,
        source_texts=merged_texts,
    )
    return result, ContinuationReport(merges=tuple(merges), skipped=tuple(skipped))


# Propose breath groups from measured pauses.
@dataclass(frozen=True)
class SpeechInterval:
    start_seconds: float
    end_seconds: float


@dataclass(frozen=True)
class PauseCandidate:
    start_seconds: float
    end_seconds: float
    suggested_cut_seconds: float


@dataclass(frozen=True)
class BreathGroupProposal:
    active_speech_seconds: float
    candidates: tuple[PauseCandidate, ...]
    proposed_cuts_seconds: tuple[float, ...]
    status: str
    review_required: bool = True


def propose_breath_groups(
    start_seconds: float,
    end_seconds: float,
    intervals: list[SpeechInterval],
    *,
    coverage_start_seconds: float | None = None,
    coverage_end_seconds: float | None = None,
    split_after_seconds: float = 10.0,
    min_group_seconds: float = 3.0,
    max_group_seconds: float = 7.5,
    min_pause_seconds: float = 0.35,
) -> BreathGroupProposal:
    """Propose a full segment partition only when all group spans meet the limits.

    Times, including proposals, are original-media seconds. Padded VAD boundaries
    may differ from actual speech. All suggested cuts require phrase/audio review.
    Caller must provide the verified VAD coverage bounds for the full segment;
    missing or partial coverage cannot produce proposed cuts.
    """
    values = (
        start_seconds,
        end_seconds,
        split_after_seconds,
        min_group_seconds,
        max_group_seconds,
        min_pause_seconds,
    )
    if not all(math.isfinite(v) for v in values):
        raise ValueError("timings must be finite")
    if start_seconds < 0 or end_seconds <= start_seconds:
        raise ValueError("invalid segment interval")
    if not (
        0 < min_group_seconds <= max_group_seconds
        and split_after_seconds > 0
        and min_pause_seconds > 0
    ):
        raise ValueError("invalid group or pause limits")
    previous = None
    clipped = []
    for interval in intervals:
        if (
            not math.isfinite(interval.start_seconds)
            or not math.isfinite(interval.end_seconds)
            or interval.start_seconds < 0
            or interval.end_seconds <= interval.start_seconds
        ):
            raise ValueError("invalid speech interval")
        if previous is not None and interval.start_seconds < previous:
            raise ValueError("speech intervals must be ordered and non-overlapping")
        previous = interval.end_seconds
        start = max(interval.start_seconds, start_seconds)
        end = min(interval.end_seconds, end_seconds)
        if end > start:
            clipped.append((start, end))
    active = sum(end - start for start, end in clipped)
    candidates = tuple(
        PauseCandidate(left[1], right[0], (left[1] + right[0]) / 2)
        for left, right in zip(clipped, clipped[1:], strict=False)
        if right[0] - left[1] + 1e-9 >= min_pause_seconds
    )
    if coverage_start_seconds is None or coverage_end_seconds is None:
        return BreathGroupProposal(active, candidates, (), "coverage_unverified")
    if (
        not math.isfinite(coverage_start_seconds)
        or not math.isfinite(coverage_end_seconds)
        or coverage_start_seconds > start_seconds
        or coverage_end_seconds < end_seconds
    ):
        return BreathGroupProposal(active, candidates, (), "coverage_unverified")
    if not clipped:
        return BreathGroupProposal(active, candidates, (), "no_speech_observed")
    if end_seconds - start_seconds <= split_after_seconds:
        return BreathGroupProposal(active, candidates, (), "no_split_needed")

    # Search all valid partitions. Minimize number of cuts, then prefer greater
    # aggregate detected silence. Never infer exact word/phrase boundaries.
    nodes = [start_seconds, *(c.suggested_cut_seconds for c in candidates), end_seconds]
    best: dict[int, tuple[tuple[float, ...], float]] = {0: ((), 0.0)}
    for target in range(1, len(nodes)):
        choices = []
        for prior in range(target):
            if prior not in best:
                continue
            duration = nodes[target] - nodes[prior]
            if duration < min_group_seconds - 1e-9 or duration > max_group_seconds + 1e-9:
                continue
            cuts, score = best[prior]
            if target < len(nodes) - 1:
                pause = candidates[target - 1]
                cuts = (*cuts, nodes[target])
                score += pause.end_seconds - pause.start_seconds
            choices.append((cuts, score))
        if choices:
            best[target] = min(choices, key=lambda choice: (len(choice[0]), -choice[1]))
    if len(nodes) - 1 not in best:
        return BreathGroupProposal(active, candidates, (), "no_valid_partition")
    return BreathGroupProposal(active, candidates, best[len(nodes) - 1][0], "review_proposed_cuts")


def draft_review_inputs(
    job: Path,
    draft: ASRDraft,
    segmentation: DraftSegmentation,
    translation_draft,
    reference: ReferenceRecord,
) -> ReviewInputs:
    """Build and validate the review inputs without creating a revision."""
    translation_draft = TranslationDraft.model_validate_json(translation_draft.model_dump_json())
    source, ingest = _verified_ingest(job)
    if (
        draft.job_id != source.job_id
        or draft.source_sha256 != source.source_sha256
        or draft.source_interval != source.excerpt
        or draft.audio != ingest.excerpt_audio
        or draft.provenance.language != source.source_language
    ):
        raise ValueError("ASR draft does not belong to this verified source excerpt")
    expected = segment_asr_draft(draft, segmentation.group_sizes, segmentation.split_sentences)
    if segmentation != expected:
        raise ValueError("segmentation differs from the ASR draft")
    if (
        translation_draft.source_digest != digest(source)
        or translation_draft.source_texts != expected.source_texts
        or translation_draft.provenance.source_language != source.source_language
        or not supports_synthesis(translation_draft.provenance.target_language)
        or translation_draft.provenance.settings.get("device") != "cpu"
        or translation_draft.transcript_digest != digest(expected.transcript)
        or translation_draft.segments_digest != digest(expected.segments)
    ):
        raise ValueError("translation draft differs from transcript or segments")
    return ReviewInputs(
        schema_version="1.0",
        job_id=source.job_id,
        source=source,
        transcript=expected.transcript,
        segments=expected.segments,
        translation=translation_draft.translation,
        reference=reference,
    )


def prepare_draft_review(
    job: Path,
    draft: ASRDraft,
    segmentation: DraftSegmentation,
    translation_draft,
    reference: ReferenceRecord,
) -> Path:
    """Revalidate inputs and create an editable review; no draft is approved."""
    translation_draft = TranslationDraft.model_validate_json(translation_draft.model_dump_json())
    inputs = draft_review_inputs(job, draft, segmentation, translation_draft, reference)
    return prepare_review(
        job,
        inputs,
        issues=[
            "ASR and translation are unreviewed drafts; check all words, meaning and timing.",
            "ASR chunk boundaries are provisional; check each cut against the video.",
            *(
                [
                    "English was translated from audio, not the Hindi transcript; reconcile every "
                    "passage and recheck it after any transcript or boundary correction."
                ]
                if translation_draft.provenance.settings.get("input_modality") == "source_audio"
                else []
            ),
            *[
                f"ASR chunk {index + 1} word timing: {', '.join(chunk.word_timing_issues)}; "
                "inspect raw ASR observations and check the source audio."
                for index, chunk in enumerate(draft.chunks)
                if chunk.word_timing_issues
            ],
            "Confirm the reference audio and its exact transcript before approval.",
        ],
        notes=[
            f"ASR draft digest: {digest(draft)}",
            f"Translation draft digest: {digest(translation_draft)}",
        ],
    )


# Resume a prior CPU draft using its verified stage outputs.
class DraftResumeStage(Contract):
    """One draft stage created or reused during resume."""

    name: Literal["transcription", "segmentation", "translation", "review"]
    status: Literal["created", "reused"]
    detail: str
    path: str | None = None


class DraftResumeReport(Contract):
    """Resume evidence and the next action needed before human approval."""

    record_type: Literal["maya_draft_resume"] = "maya_draft_resume"
    schema_version: Literal["1.0"] = "1.0"
    job_id: Identifier
    source_sha256: Sha256
    stages: list[DraftResumeStage]
    review_revision: str | None
    next_action: str
    notes: list[str]


def _write_report(work: Path, report: DraftResumeReport) -> None:
    path = work / "resume-draft.json"
    temporary = work / ".resume-draft.tmp"
    temporary.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _select_reference(job: Path, source: SourceRecord, reference: Path | None) -> ReferenceRecord:
    if reference is None:
        candidates = [
            path
            for path in sorted((job / "reference").glob("ref-*.json"))
            if not path.name.endswith(".log.json")
        ]
        if len(candidates) != 1:
            raise ValueError("resume needs exactly one reference or an explicit --reference")
        reference = candidates[0]
    record = read_record(reference, ReferenceRecord)
    if record.job_id != source.job_id or record.source_sha256 != source.source_sha256:
        raise ValueError("reference belongs to another job or source")
    if describe_audio(job, record.audio.path) != record.audio:
        raise ValueError("reference audio differs from its record")
    return record


def resume_draft(
    job: Path,
    work: Path,
    *,
    recognizer_factory: Callable[[], CPURecognizer] | None = None,
    translator_factory: Callable[[], CPUTranslator] | None = None,
    reference_path: Path | None = None,
    split_sentences: bool = True,
) -> DraftResumeReport:
    """Reuse or create validated ASR, segmentation, translation and review inputs.

    Existing drafts are never overwritten. The function stops before approval and
    never starts GPU work.
    """
    source = read_record(job / "source.json", SourceRecord)
    ingest = read_record(job / "ingest.json", IngestRecord)
    if ingest.source != source:
        raise ValueError("ingest record belongs to another source")
    if work.resolve().is_relative_to(job.resolve()):
        raise ValueError("draft work directory must not be the job directory")
    work.mkdir(parents=True, exist_ok=True)
    stages: list[DraftResumeStage] = []

    asr_path = work / "asr.json"
    if asr_path.exists():
        draft = read_record(asr_path, ASRDraft)
        if (
            draft.job_id != source.job_id
            or draft.source_sha256 != source.source_sha256
            or draft.source_interval != source.excerpt
            or draft.audio != ingest.excerpt_audio
            or draft.provenance.language != source.source_language
        ):
            raise ValueError("existing ASR draft differs from this source")
        stages.append(
            DraftResumeStage(
                name="transcription",
                status="reused",
                detail="verified ASR draft",
                path=str(asr_path),
            )
        )
    else:
        if recognizer_factory is None:
            raise ValueError("ASR model arguments are required to create a transcript")
        draft = transcribe_ingested(job, recognizer_factory())
        write_record_new(asr_path, draft)
        stages.append(
            DraftResumeStage(
                name="transcription",
                status="created",
                detail=f"{len(draft.chunks)} chunks",
                path=str(asr_path),
            )
        )

    segmentation_path = work / "segmentation.json"
    if segmentation_path.exists():
        segmentation = read_record(segmentation_path, DraftSegmentation)
        if segmentation.asr_digest != digest(draft):
            raise ValueError("existing segmentation belongs to another ASR draft")
        expected = segment_asr_draft(draft, segmentation.group_sizes, segmentation.split_sentences)
        if segmentation != expected:
            raise ValueError("existing segmentation differs from its ASR draft")
        stages.append(
            DraftResumeStage(
                name="segmentation",
                status="reused",
                detail=f"{len(segmentation.segments.segments)} passages",
                path=str(segmentation_path),
            )
        )
    else:
        segmentation = segment_asr_draft(draft, split_sentences=split_sentences)
        write_record_new(segmentation_path, segmentation)
        stages.append(
            DraftResumeStage(
                name="segmentation",
                status="created",
                detail=f"{len(segmentation.segments.segments)} passages",
                path=str(segmentation_path),
            )
        )

    translation_path = work / "translation.json"
    if translation_path.exists():
        translation = read_record(translation_path, TranslationDraft)
        if (
            translation.source_digest != digest(source)
            or translation.source_texts != segmentation.source_texts
            or translation.transcript_digest != digest(segmentation.transcript)
            or translation.segments_digest != digest(segmentation.segments)
            or translation.provenance.source_language != source.source_language
            or not supports_synthesis(translation.provenance.target_language)
            or translation.provenance.settings.get("device") != "cpu"
        ):
            raise ValueError("existing translation differs from transcript or segments")
        stages.append(
            DraftResumeStage(
                name="translation",
                status="reused",
                detail="verified translation draft",
                path=str(translation_path),
            )
        )
    else:
        if translator_factory is None:
            raise ValueError("translation model arguments are required to create a draft")
        translation = translate_segments(
            source,
            segmentation.transcript,
            segmentation.segments,
            segmentation.source_texts,
            translator_factory(),
        )
        write_record_new(translation_path, translation)
        stages.append(
            DraftResumeStage(
                name="translation",
                status="created",
                detail="unreviewed translation draft",
                path=str(translation_path),
            )
        )

    reference = _select_reference(job, source, reference_path)
    inputs = draft_review_inputs(job, draft, segmentation, translation, reference)
    inputs_digest = digest(inputs)
    revision = None
    for snapshot_path in sorted((job / "reviews").glob("review-*/snapshot.json")):
        try:
            snapshot = load_snapshot(job, snapshot_path.parent)
        except (OSError, ValueError):
            continue
        if snapshot.inputs_digest == inputs_digest:
            revision = snapshot_path.parent
            break
    if revision is None:
        revision = prepare_draft_review(job, draft, segmentation, translation, reference)
        stages.append(
            DraftResumeStage(
                name="review",
                status="created",
                detail="unapproved input revision",
                path=str(revision),
            )
        )
    else:
        stages.append(
            DraftResumeStage(
                name="review",
                status="reused",
                detail="verified input revision for these drafts",
                path=str(revision),
            )
        )

    approval_path = revision / "review.json"
    next_action = "review_and_approve"
    if approval_path.exists():
        approval = read_record(approval_path, ReviewRecord)
        if (
            approval.status == "approved"
            and approval.transcript_digest == digest(inputs.transcript)
            and approval.segments_digest == digest(inputs.segments)
            and approval.translation_digest == digest(inputs.translation)
            and approval.reference_digest == digest(inputs.reference)
        ):
            next_action = "export_request"
    report = DraftResumeReport(
        job_id=source.job_id,
        source_sha256=source.source_sha256,
        stages=stages,
        review_revision=str(revision),
        next_action=next_action,
        notes=[
            "Existing drafts are verified from bytes and reused; mismatches stop resume.",
            "Review preparation never approves the text.",
            "No GPU or notebook work is started.",
        ],
    )
    _write_report(work, report)
    return report
