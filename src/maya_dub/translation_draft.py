"""Prepare provenance-bound translation drafts from text or source audio."""

from __future__ import annotations

import hashlib
import importlib.metadata
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol

from pydantic import JsonValue

from maya_dub.contracts import (
    Contract,
    Identifier,
    Language,
    Revision,
    SegmentsRecord,
    Sha256,
    SourceRecord,
    Text,
    TranscriptRecord,
    TranslationItem,
    TranslationRecord,
    Versioned,
    digest,
)
from maya_dub.languages import indic_code

if TYPE_CHECKING:
    from maya_dub.draft_workflow import DraftSegmentation
    from maya_dub.transcription import ASRDraft


class TranslationProvenance(Contract):
    engine: Text
    engine_version: Text
    model_id: Text
    model_revision: Revision
    model_files_sha256: Sha256
    source_language: Language
    target_language: Language
    settings: dict[str, JsonValue]


class TranslationDraft(Versioned):
    record_type: Literal["maya_translation_draft"] = "maya_translation_draft"
    status: Literal["unreviewed"] = "unreviewed"
    source_digest: Sha256
    transcript_digest: Sha256
    segments_digest: Sha256
    source_texts: dict[Identifier, Text]
    provenance: TranslationProvenance
    translation: TranslationRecord


class CPUTranslator(Protocol):
    def provenance(self) -> TranslationProvenance: ...

    def translate(self, text: str, source_language: str) -> str: ...


def translate_segments(
    source: SourceRecord,
    transcript: TranscriptRecord,
    segments: SegmentsRecord,
    source_texts: dict[str, str],
    translator: CPUTranslator,
) -> TranslationDraft:
    """Produce a review-required draft; segment boundaries and source text are immutable."""
    source = SourceRecord.model_validate_json(source.model_dump_json())
    transcript = TranscriptRecord.model_validate_json(transcript.model_dump_json())
    segments = SegmentsRecord.model_validate_json(segments.model_dump_json())
    if (
        any(
            r.job_id != source.job_id or r.source_sha256 != source.source_sha256
            for r in (transcript, segments)
        )
        or transcript.language != source.source_language
    ):
        raise ValueError("translation source, transcript and segment identities differ")
    if len(transcript.passages) != len(segments.segments):
        raise ValueError("each translation segment must match one transcript passage")
    if set(source_texts) != {s.segment_id for s in segments.segments}:
        raise ValueError("source text must cover every segment exactly")
    for passage, segment in zip(transcript.passages, segments.segments, strict=True):
        if (
            passage.start_seconds != segment.start_seconds
            or passage.end_seconds != segment.end_seconds
            or source_texts[segment.segment_id] != passage.text
            or segment.start_seconds < source.excerpt.start_seconds
            or segment.slot_end_seconds > source.excerpt.end_seconds
        ):
            raise ValueError("segment text or boundaries differ from transcript/source")
    provenance = translator.provenance()
    if not isinstance(provenance, TranslationProvenance):
        raise ValueError("translator must provide typed provenance")
    if (
        provenance.source_language != source.source_language
        or provenance.settings.get("device") != "cpu"
    ):
        raise ValueError("translator must explicitly use CPU and the source direction")
    target_language = provenance.target_language
    indic_code(target_language)
    translations = []
    for segment in segments.segments:
        value = translator.translate(source_texts[segment.segment_id], source.source_language)
        if not isinstance(value, str) or not value.strip():
            raise ValueError("translator returned empty or invalid target text")
        translations.append(TranslationItem(segment_id=segment.segment_id, text=value))
    if translator.provenance() != provenance:
        raise ValueError("translator provenance changed during translation")
    translation = TranslationRecord(
        schema_version="1.0",
        job_id=source.job_id,
        source_sha256=source.source_sha256,
        source_language=source.source_language,
        target_language=target_language,
        translations=translations,
        method=(
            f"Unreviewed {provenance.engine} {provenance.engine_version}; "
            f"{provenance.model_id}@{provenance.model_revision}"
        ),
    )
    return TranslationDraft(
        schema_version="1.0",
        source_digest=digest(source),
        transcript_digest=digest(transcript),
        segments_digest=digest(segments),
        source_texts=source_texts,
        provenance=provenance,
        translation=translation,
    )


def _model_digest(root: Path) -> str:
    """Hash names and bytes of all local model assets; reject links and special files."""
    if root.is_symlink() or not root.is_dir():
        raise ValueError("model path must be a local non-symlink directory")
    paths = sorted(root.rglob("*"))
    if not paths:
        raise ValueError("local translation model directory is empty")
    result = hashlib.sha256()
    for path in paths:
        if path.is_symlink():
            raise ValueError("translation model directory may not contain symlinks")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError("translation model contains a non-regular file")
        relative = path.relative_to(root).as_posix().encode("utf-8")
        result.update(len(relative).to_bytes(8, "big"))
        result.update(relative)
        result.update(path.stat().st_size.to_bytes(8, "big"))
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                result.update(chunk)
    return result.hexdigest()


class LocalIndicTransTranslator:
    """Optional CPU Hindi-to-English IndicTrans2 candidate from local files only.

    The gated checkpoint must be downloaded and its terms accepted separately. Model
    files, toolkit version and settings are recorded; the hash covers local bytes, not
    independent upstream provenance. This adapter disables generation cache because the
    pinned remote modeling code expects the legacy cache tuple.
    """

    def __init__(
        self,
        model_dir: Path,
        revision: str,
        model_id: str = "ai4bharat/indictrans2-indic-en-dist-200M",
        *,
        num_beams: int = 5,
        max_length: int = 256,
        source_language: str = "hi",
        target_language: str = "en",
    ):
        import json

        self.source_language = source_language
        self.target_language = target_language
        source_code = indic_code(source_language)
        target_code = indic_code(target_language)
        self.target_code = target_code

        if not 1 <= max_length <= 512:
            raise ValueError("max_length must be between 1 and 512")
        self.model_dir = Path(model_dir).expanduser().absolute()
        self.model_hash = _model_digest(self.model_dir)
        config = json.loads((self.model_dir / "config.json").read_text())
        if config.get("model_type") not in ("indictrans", "IndicTrans"):
            raise ValueError("local model is not an IndicTrans2-compatible checkpoint")
        try:
            import torch  # noqa: F401
            from IndicTransToolkit import IndicProcessor
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        except (ImportError, importlib.metadata.PackageNotFoundError) as exc:
            raise ValueError(
                "local IndicTrans2 requires a compatible transformers pin and "
                "indictranstoolkit; install them before using an existing local model"
            ) from exc
        self.info = TranslationProvenance(
            engine="indictrans2-local",
            engine_version=importlib.metadata.version("IndicTransToolkit"),
            model_id=model_id,
            model_revision=revision,
            model_files_sha256=self.model_hash,
            source_language=source_language,
            target_language=target_language,
            settings={
                "device": "cpu",
                "source_code": source_code,
                "target_code": target_code,
                "num_beams": num_beams,
                "max_length": max_length,
                "use_cache": False,
                "local_files_only": True,
                "model_id_and_revision_are_user_declared": True,
            },
        )
        try:
            self.processor = IndicProcessor(inference=True)
            self.tokenizer = AutoTokenizer.from_pretrained(
                str(self.model_dir), trust_remote_code=True, local_files_only=True
            )
            self.model = (
                AutoModelForSeq2SeqLM.from_pretrained(
                    str(self.model_dir), trust_remote_code=True, local_files_only=True
                )
                .to("cpu")
                .eval()
            )
        except (ImportError, OSError) as exc:
            raise ValueError(
                "local IndicTrans2 assets or toolkit are missing or incompatible; "
                "provide a complete local checkpoint and install its CPU dependencies"
            ) from exc
        self.num_beams = num_beams
        self.max_length = max_length

    def provenance(self) -> TranslationProvenance:
        if _model_digest(self.model_dir) != self.model_hash:
            raise ValueError("local translation model assets changed")
        return self.info

    def translate(self, text: str, source_language: str) -> str:
        if source_language != self.source_language:
            raise ValueError(
                f"this IndicTrans2 adapter is configured for "
                f"{self.source_language}->{self.target_language}, not "
                f"{source_language}->{self.target_language}"
            )
        source = self.processor.preprocess_batch(
            [text],
            src_lang=indic_code(source_language),
            tgt_lang=self.target_code,
            visualize=False,
        )
        encoded = self.tokenizer(source, padding="longest", truncation=False, return_tensors="pt")
        if encoded["input_ids"].shape[-1] > 512:
            raise ValueError("source passage exceeds 512 tokens; split and review boundaries")
        import torch

        with torch.inference_mode():
            generated = self.model.generate(
                **encoded,
                num_beams=self.num_beams,
                num_return_sequences=1,
                max_length=self.max_length,
                use_cache=False,
            )
        decoded = self.tokenizer.batch_decode(
            generated, skip_special_tokens=True, clean_up_tokenization_spaces=True
        )
        output = self.processor.postprocess_batch(decoded, lang=self.target_code)[0]
        if not output.strip():
            raise ValueError("translation produced empty output")
        return output.strip()


class LocalNLLBTranslator:
    """Optional CPU Hindi-to-English NLLB candidate, loaded from local files only.

    NLLB is a research candidate, not an evaluated default. Check model terms and
    quality before wider use. The supplied revision is a user-declared identifier;
    the hash records actual local bytes, not independent checkpoint provenance.
    """

    def __init__(
        self,
        model_dir: Path,
        revision: str,
        max_new_tokens: int = 256,
        model_id: str = "local-nllb-compatible",
        source_language: str = "hi",
    ):
        import json

        self.source_language = source_language
        target_language = self.target_language = "en"
        source_code = indic_code(source_language)
        target_code = "eng_Latn"

        if not 1 <= max_new_tokens <= 512:
            raise ValueError("max_new_tokens must be between 1 and 512")
        self.model_dir = model_dir.expanduser().absolute()
        self.model_hash = _model_digest(self.model_dir)
        config = json.loads((self.model_dir / "config.json").read_text())
        if config.get("model_type") != "m2m_100":
            raise ValueError("local model is not an NLLB-compatible m2m_100 checkpoint")
        try:
            engine_version = importlib.metadata.version("transformers")
            import torch  # noqa: F401
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        except (ImportError, importlib.metadata.PackageNotFoundError) as exc:
            raise ValueError(
                "local NLLB requires CPU torch, transformers and its tokenizer dependencies; "
                "install them separately before using an existing local model"
            ) from exc
        self.info = TranslationProvenance(
            engine="transformers-nllb",
            engine_version=engine_version,
            model_id=model_id,
            model_revision=revision,
            model_files_sha256=self.model_hash,
            source_language=source_language,
            target_language=target_language,
            settings={
                "device": "cpu",
                "source_code": source_code,
                "target_code": target_code,
                "max_source_tokens": 512,
                "max_new_tokens": max_new_tokens,
                "num_beams": 1,
                "local_files_only": True,
                "model_id_and_revision_are_user_declared": True,
            },
        )
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                str(self.model_dir),
                src_lang=source_code,
                local_files_only=True,
                trust_remote_code=False,
            )
            self.model = (
                AutoModelForSeq2SeqLM.from_pretrained(
                    str(self.model_dir), local_files_only=True, trust_remote_code=False
                )
                .to("cpu")
                .eval()
            )
        except (ImportError, OSError) as exc:
            raise ValueError(
                "local NLLB assets or tokenizer dependencies are missing or incompatible; "
                "provide a complete local checkpoint and install its CPU dependencies"
            ) from exc
        self.target_id = self.tokenizer.convert_tokens_to_ids("eng_Latn")
        if self.target_id is None or self.target_id == self.tokenizer.unk_token_id:
            raise ValueError("translation tokenizer does not support English target token")
        self.max_new_tokens = max_new_tokens

    def provenance(self) -> TranslationProvenance:
        if _model_digest(self.model_dir) != self.model_hash:
            raise ValueError("local translation model assets changed")
        return self.info

    def translate(self, text: str, source_language: str) -> str:
        if source_language != self.source_language:
            raise ValueError(
                f"this NLLB adapter is configured for "
                f"{self.source_language}->en, not {source_language}->en"
            )
        inputs = self.tokenizer(text, return_tensors="pt", truncation=False)
        if inputs["input_ids"].shape[-1] > 512:
            raise ValueError("source passage exceeds 512 tokens; split and review boundaries")
        import torch

        with torch.inference_mode():
            sequences = self.model.generate(
                **inputs,
                forced_bos_token_id=self.target_id,
                max_new_tokens=self.max_new_tokens,
                num_beams=1,
                do_sample=False,
            )
        tokens = sequences[0].tolist()
        if not tokens or tokens[-1] != self.tokenizer.eos_token_id:
            raise ValueError("translation stopped without EOS; increase the token limit or split")
        output = self.tokenizer.decode(tokens, skip_special_tokens=True)
        if not output.strip():
            raise ValueError("translation produced empty output")
        return output


class PivotTranslator:
    """Compose two IndicTrans2 direction adapters through English.

    The first adapter must end at English and the second must start at English. This
    is a review-only fallback when a direct Indic-to-Indic checkpoint is unavailable;
    the provenance records both models and the pivot language.
    """

    def __init__(self, first: LocalIndicTransTranslator, second: LocalIndicTransTranslator):
        if first.target_language != "en" or second.source_language != "en":
            raise ValueError("pivot requires source->en and en->target adapters")
        self.first = first
        self.second = second
        combined = hashlib.sha256(
            (first.info.model_files_sha256 + second.info.model_files_sha256).encode("ascii")
        ).hexdigest()
        self.info = TranslationProvenance(
            engine="indictrans2-pivot",
            engine_version=f"{first.info.engine_version}+{second.info.engine_version}",
            model_id=f"{first.info.model_id} -> {second.info.model_id}",
            model_revision=second.info.model_revision,
            model_files_sha256=combined,
            source_language=first.info.source_language,
            target_language=second.info.target_language,
            settings={
                "device": "cpu",
                "pivot_language": "en",
                "source_model_id": first.info.model_id,
                "source_model_revision": first.info.model_revision,
                "source_model_sha256": first.info.model_files_sha256,
                "target_model_id": second.info.model_id,
                "target_model_revision": second.info.model_revision,
                "target_model_sha256": second.info.model_files_sha256,
                "local_files_only": True,
                "model_id_and_revision_are_user_declared": True,
            },
        )

    def provenance(self) -> TranslationProvenance:
        self.first.provenance()
        self.second.provenance()
        return self.info

    def translate(self, text: str, source_language: str) -> str:
        english = self.first.translate(text, source_language)
        return self.second.translate(english, "en")


_TENS = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_UNITS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
}
_COMPOUND_NUMBER = re.compile(
    r"\b(" + "|".join(_TENS) + r")[ -](" + "|".join(_UNITS) + r")\b",
    re.IGNORECASE,
)


def _compound_number(match: re.Match[str]) -> str:
    return str(_TENS[match.group(1).lower()] + _UNITS[match.group(2).lower()])


def normalize_english_numbers(text: str) -> str:
    """Convert compound English number words to digits before en->indic translation.

    The local en->indic model maps "fifty-seven" or "fifty seven" to "seventy" in
    Gujarati in a full sentence, but keeps "57" correct. Converting only compound
    tens (21-99) avoids touching ordinary uses of "one" or "ten".
    """
    return _COMPOUND_NUMBER.sub(_compound_number, text)


class ApprovedEnglishPivotTranslator:
    """Translate an approved English dub into a new target language.

    The source text is the original transcript; the English lookup is the approved
    translation for the same passage. This avoids a second machine translation hop
    and records the pivot explicitly in provenance.
    """

    def __init__(
        self,
        english_by_source: dict[str, str],
        adapter: LocalIndicTransTranslator,
        source_language: str,
    ):
        if adapter.source_language != "en":
            raise ValueError("approved-English pivot needs an en->target adapter")
        self.english_by_source = dict(english_by_source)
        self.adapter = adapter
        self.info = TranslationProvenance(
            engine="approved-english-pivot",
            engine_version=adapter.info.engine_version,
            model_id=adapter.info.model_id,
            model_revision=adapter.info.model_revision,
            model_files_sha256=adapter.info.model_files_sha256,
            source_language=source_language,
            target_language=adapter.target_language,
            settings={
                "device": "cpu",
                "pivot_language": "en",
                "pivot_text": "approved English translation",
                "target_code": indic_code(adapter.target_language),
                "number_hyphen_normalized": True,
                "local_files_only": True,
            },
        )

    def provenance(self) -> TranslationProvenance:
        self.adapter.provenance()
        return self.info

    def translate(self, text: str, source_language: str) -> str:
        if source_language != self.info.source_language:
            raise ValueError("approved-English pivot source language differs")
        if text not in self.english_by_source:
            raise ValueError("no approved English text for this source passage")
        return self.adapter.translate(normalize_english_numbers(self.english_by_source[text]), "en")


# Speech-to-English drafts translate the verified audio rather than the transcript.
class CPUSpeechTranslator(Protocol):
    """Return English drafts for timed intervals of verified source audio."""

    def provenance(self) -> TranslationProvenance: ...

    def translate_intervals(
        self, audio_path: Path, language: str, intervals: list[tuple[float, float]]
    ) -> list[str]: ...


def translate_asr_speech(
    job: Path, draft: ASRDraft, segmentation: DraftSegmentation, translator: CPUSpeechTranslator
) -> TranslationDraft:
    """Translate audio slices, not transcript text; human fidelity review is required."""
    from maya_dub.bundles.io import contained_file
    from maya_dub.draft_workflow import DraftSegmentation, segment_asr_draft
    from maya_dub.transcription import ASRDraft, _verified_ingest

    source, ingest = _verified_ingest(job)
    draft = ASRDraft.model_validate_json(draft.model_dump_json())
    segmentation = DraftSegmentation.model_validate_json(segmentation.model_dump_json())
    if (
        draft.job_id != source.job_id
        or draft.source_sha256 != source.source_sha256
        or draft.audio != ingest.excerpt_audio
        or draft.source_interval != source.excerpt
        or draft.provenance.language != source.source_language
    ):
        raise ValueError("ASR draft differs from verified source excerpt")
    if segmentation != segment_asr_draft(
        draft, segmentation.group_sizes, segmentation.split_sentences
    ):
        raise ValueError("segmentation differs from the ASR draft")
    provenance = translator.provenance()
    if (
        not isinstance(provenance, TranslationProvenance)
        or provenance.settings.get("device") != "cpu"
        or provenance.settings.get("input_modality") != "source_audio"
        or provenance.source_language != source.source_language
        or provenance.target_language != "en"
    ):
        raise ValueError("speech translator must use source audio on CPU to English")
    origin = source.excerpt.start_seconds
    intervals = [
        (segment.start_seconds - origin, segment.end_seconds - origin)
        for segment in segmentation.segments.segments
    ]
    output = translator.translate_intervals(
        contained_file(job, ingest.excerpt_audio.path), source.source_language, intervals
    )
    if len(output) != len(intervals) or any(
        not isinstance(s, str) or not s.strip() for s in output
    ):
        raise ValueError("speech translation must return one nonempty English text per passage")
    source_after, ingest_after = _verified_ingest(job)
    if source_after != source or ingest_after != ingest or translator.provenance() != provenance:
        raise ValueError("source or translator changed during speech translation")
    translation = TranslationRecord(
        schema_version="1.0",
        job_id=source.job_id,
        source_sha256=source.source_sha256,
        source_language=source.source_language,
        target_language="en",
        translations=[
            TranslationItem(segment_id=segment.segment_id, text=text)
            for segment, text in zip(segmentation.segments.segments, output, strict=True)
        ],
        method=(
            f"Unreviewed speech-to-English from source audio, independent of transcript; "
            f"{provenance.engine} {provenance.engine_version}; "
            f"{provenance.model_id}@{provenance.model_revision}"
        ),
    )
    return TranslationDraft(
        schema_version="1.0",
        source_digest=digest(source),
        transcript_digest=digest(segmentation.transcript),
        segments_digest=digest(segmentation.segments),
        source_texts=segmentation.source_texts,
        provenance=provenance,
        translation=translation,
    )


class FasterWhisperSpeechTranslator:
    """Optional local-only Faster-Whisper speech translation, CPU model loaded once."""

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
        from maya_dub.transcription import FasterWhisperCPU

        self.recognizer = FasterWhisperCPU(
            model_dir,
            model_id,
            model_revision,
            language,
            compute_type=compute_type,
            beam_size=beam_size,
            cpu_threads=cpu_threads,
        )
        info = self.recognizer.provenance()
        self._provenance = TranslationProvenance(
            engine="faster-whisper-speech-translate",
            engine_version=info.engine_version,
            model_id=info.model_id,
            model_revision=info.model_revision,
            model_files_sha256=info.model_files_sha256,
            source_language=language,
            target_language="en",
            settings={
                **info.settings,
                "task": "translate",
                "input_modality": "source_audio",
                "word_timestamps": False,
                "condition_on_previous_text": False,
                "decode_sample_rate": 16000,
                "translation_uses_transcript_text": False,
            },
        )

    def provenance(self) -> TranslationProvenance:
        if self.recognizer.provenance().model_files_sha256 != self._provenance.model_files_sha256:
            raise ValueError("speech translation model changed")
        return self._provenance.model_copy(deep=True)

    def translate_intervals(
        self, audio_path: Path, language: str, intervals: list[tuple[float, float]]
    ) -> list[str]:
        if language != self._provenance.source_language:
            raise ValueError("speech translation language differs from source")
        self.provenance()
        try:
            from faster_whisper import WhisperModel, decode_audio
        except ImportError as exc:
            raise ValueError(
                "install the optional draft dependencies for CPU speech translation"
            ) from exc
        config = self._provenance.settings
        model = WhisperModel(
            str(self.recognizer.model_dir),
            device="cpu",
            compute_type=config["compute_type"],
            cpu_threads=config["cpu_threads"],
            num_workers=1,
            local_files_only=True,
        )
        if getattr(model.model, "is_multilingual", None) is not True:
            raise ValueError("speech translation requires a multilingual Whisper model")
        audio = decode_audio(str(audio_path), sampling_rate=16000)
        if getattr(audio, "ndim", 0) != 1 or len(audio) == 0:
            raise ValueError("speech translation requires nonempty decoded mono audio")
        texts = []
        previous_end = 0
        for start, end in intervals:
            start_sample = int(
                (Decimal(str(start)) * 16000).to_integral_value(rounding=ROUND_HALF_UP)
            )
            end_sample = int((Decimal(str(end)) * 16000).to_integral_value(rounding=ROUND_HALF_UP))
            if not 0 <= previous_end <= start_sample < end_sample <= len(audio):
                raise ValueError("speech translation interval overlaps or escapes decoded audio")

            def translate_span(left: int, right: int) -> str:
                parts, _ = model.transcribe(
                    audio[left:right],
                    language=language,
                    task="translate",
                    beam_size=config["beam_size"],
                    word_timestamps=False,
                    vad_filter=False,
                    condition_on_previous_text=False,
                )
                return " ".join(part.text.strip() for part in parts if part.text.strip())

            text = translate_span(start_sample, end_sample)
            if not text:
                # Very short or clipped intervals can decode to nothing. Retry once
                # with neighbouring audio so the reviewer has a draft to correct.
                padding = 8000
                text = translate_span(
                    max(0, start_sample - padding), min(len(audio), end_sample + padding)
                )
            if not text:
                raise ValueError("speech translator returned empty text for a passage")
            texts.append(text)
            previous_end = end_sample
        self.provenance()
        return texts
