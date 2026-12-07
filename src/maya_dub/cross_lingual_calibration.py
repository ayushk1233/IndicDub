"""Build direction-scoped ECAPA similarity rows for cross-lingual dubbing.

These rows are labelling infrastructure for human review: one same-speaker row
per planned dub window plus impostor rows from other speakers. They are not a
calibrated threshold, not proof of speaker identity, and they change no runtime
policy. The emitted payload is consumed by :mod:`maya_dub.ecapa_calibration`.

Audio decoding uses only the standard-library ``wave`` module. No model is
loaded, downloaded or defaulted here; callers inject an embedder and verifier.
"""

import argparse
import array
import json
import math
import wave
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal, Protocol

from maya_dub.ecapa_calibration import SpeakerScore
from maya_dub.languages import LANG_REGISTRY

SUPPORTED_SAMPLE_WIDTHS = (2, 3, 4)
_SPLITS = ("train", "heldout")
_PLAN_KEYS = {
    "source_language",
    "target_language",
    "model_revision",
    "preprocessing_id",
    "speakers",
    "impostor_pairs",
}
_SPEAKER_KEYS = {"speaker_id", "reference_wav", "dub_wav", "split", "windows"}
_WINDOW_KEYS = {
    "start_seconds",
    "end_seconds",
    "leading_trim_seconds",
    "trailing_trim_seconds",
}


class Embedder(Protocol):
    """Duck-typed speaker embedder; tests inject a deterministic fake."""

    def embedding(self, samples: Sequence[float], sample_rate: int) -> object:
        """Return one embedding for mono samples at ``sample_rate``."""
        ...


class Verifier(Protocol):
    """Duck-typed similarity scorer; tests inject a deterministic fake."""

    def similarity(
        self, samples: Sequence[float], sample_rate: int, reference_embedding: object
    ) -> float:
        """Return a cosine-like similarity in [-1, 1] to a reference embedding."""
        ...


VerifierLoader = Callable[[], object]


@dataclass(frozen=True)
class MonoAudio:
    """Normalized mono samples plus the WAV's original sample rate."""

    samples: array.array
    sample_rate: int

    @property
    def duration_seconds(self) -> float:
        return len(self.samples) / self.sample_rate


@dataclass(frozen=True)
class WindowPlan:
    """Half-open dub window plus the silence to trim from each edge."""

    start_seconds: float
    end_seconds: float
    leading_trim_seconds: float
    trailing_trim_seconds: float


@dataclass(frozen=True)
class SpeakerPlan:
    """One speaker's source reference, target dub, split and windows."""

    speaker_id: str
    reference_wav: Path
    dub_wav: Path
    split: Literal["train", "heldout"]
    windows: tuple[WindowPlan, ...]


@dataclass(frozen=True)
class CalibrationPlan:
    """A single direction and the speakers contributing rows to it."""

    source_language: str
    target_language: str
    model_revision: str
    preprocessing_id: str
    speakers: tuple[SpeakerPlan, ...]
    impostor_pairs: tuple[tuple[str, str], ...] | None = None


@dataclass(frozen=True)
class PlanSummary:
    """Counts produced by validating a plan without loading a model."""

    source_language: str
    target_language: str
    model_revision: str
    preprocessing_id: str
    speakers: int
    train_speakers: int
    heldout_speakers: int
    windows: int
    same_speaker_rows: int
    impostor_rows: int


@dataclass(frozen=True)
class CalibrationRows:
    """Rows plus the exact ``{"scores": [...]}`` payload the ECAPA CLI reads."""

    rows: tuple[SpeakerScore, ...]
    payload: dict[str, object]

    def to_json(self) -> str:
        return json.dumps(self.payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


@dataclass(frozen=True)
class _WindowSpan:
    index: int
    start_sample: int
    end_sample: int


@dataclass(frozen=True)
class _PreparedSpeaker:
    plan: SpeakerPlan
    reference: MonoAudio
    dub: MonoAudio
    windows: tuple[_WindowSpan, ...]


@dataclass(frozen=True)
class _PreparedPlan:
    plan: CalibrationPlan
    speakers: tuple[_PreparedSpeaker, ...]
    pairs: tuple[tuple[str, str], ...]
    window_count: int


def read_mono_wav(path: Path) -> MonoAudio:
    """Read 16/24/32-bit integer PCM WAV as normalized mono floats.

    Multi-channel audio is averaged down to mono. The original sample rate is
    preserved; no resampling happens here. Unsupported or empty audio raises
    ``ValueError`` rather than producing unscoreable rows.
    """
    source_path = Path(path)
    try:
        with wave.open(str(source_path), "rb") as source:
            if source.getcomptype() != "NONE":
                raise ValueError(
                    f"{source_path}: unsupported WAV compression {source.getcomptype()!r}; "
                    "integer PCM is required"
                )
            width = source.getsampwidth()
            channels = source.getnchannels()
            rate = source.getframerate()
            frames = source.getnframes()
            if width not in SUPPORTED_SAMPLE_WIDTHS:
                raise ValueError(
                    f"{source_path}: unsupported WAV sample width {width * 8} bits; "
                    "expected 16, 24 or 32-bit integer PCM"
                )
            if channels < 1:
                raise ValueError(f"{source_path}: WAV has no channels")
            if rate <= 0:
                raise ValueError(f"{source_path}: WAV has an invalid sample rate")
            if frames <= 0:
                raise ValueError(f"{source_path}: audio is empty")
            content = source.readframes(frames)
    except FileNotFoundError as exc:
        raise ValueError(f"audio file not found: {source_path}") from exc
    except (wave.Error, EOFError) as exc:
        raise ValueError(f"{source_path}: unsupported or corrupt WAV file: {exc}") from exc
    except OSError as exc:
        raise ValueError(f"cannot read audio {source_path}: {exc}") from exc

    expected = frames * channels * width
    if len(content) != expected:
        raise ValueError(
            f"{source_path}: WAV payload is truncated ({len(content)} of {expected} bytes)"
        )

    scale = float(1 << (width * 8 - 1))
    samples = array.array("d")
    if channels == 1:
        for offset in range(0, expected, width):
            decoded = int.from_bytes(content[offset : offset + width], "little", signed=True)
            samples.append(decoded / scale)
    else:
        frame_width = width * channels
        for offset in range(0, expected, frame_width):
            total = 0
            for channel in range(channels):
                start = offset + channel * width
                total += int.from_bytes(content[start : start + width], "little", signed=True)
            samples.append(total / (channels * scale))
    return MonoAudio(samples=samples, sample_rate=rate)


def _mapping(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number")
    return number


def _reject_unknown(data: dict[str, object], allowed: set[str], label: str) -> None:
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"{label} has unknown keys: {', '.join(unknown)}")


def _parse_window(value: object, speaker_id: str, position: int) -> WindowPlan:
    label = f"speaker {speaker_id!r} window {position}"
    data = _mapping(value, label)
    _reject_unknown(data, _WINDOW_KEYS, label)
    missing = sorted(_WINDOW_KEYS - set(data))
    if missing:
        raise ValueError(f"{label} is missing: {', '.join(missing)}")
    return WindowPlan(
        start_seconds=_number(data["start_seconds"], f"{label} start_seconds"),
        end_seconds=_number(data["end_seconds"], f"{label} end_seconds"),
        leading_trim_seconds=_number(data["leading_trim_seconds"], f"{label} leading_trim_seconds"),
        trailing_trim_seconds=_number(
            data["trailing_trim_seconds"], f"{label} trailing_trim_seconds"
        ),
    )


def _parse_speaker(value: object, position: int) -> SpeakerPlan:
    label = f"speakers[{position}]"
    data = _mapping(value, label)
    _reject_unknown(data, _SPEAKER_KEYS, label)
    speaker_id = _string(data.get("speaker_id"), f"{label}.speaker_id")
    split = _string(data.get("split"), f"{label}.split")
    if split not in _SPLITS:
        raise ValueError(f"{label}.split must be 'train' or 'heldout'")
    raw_windows = data.get("windows")
    if not isinstance(raw_windows, list) or not raw_windows:
        raise ValueError(f"speaker {speaker_id!r} must declare at least one dub window")
    windows = tuple(
        _parse_window(item, speaker_id, index) for index, item in enumerate(raw_windows)
    )
    return SpeakerPlan(
        speaker_id=speaker_id,
        reference_wav=Path(_string(data.get("reference_wav"), f"{label}.reference_wav")),
        dub_wav=Path(_string(data.get("dub_wav"), f"{label}.dub_wav")),
        split=split,
        windows=windows,
    )


def _parse_pair(value: object, position: int) -> tuple[str, str]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(
            f"impostor_pairs[{position}] must be a two-item [reference, candidate] list"
        )
    reference = _string(value[0], f"impostor_pairs[{position}][0]")
    candidate = _string(value[1], f"impostor_pairs[{position}][1]")
    return reference, candidate


def parse_plan(payload: object) -> CalibrationPlan:
    """Validate a decoded JSON plan without reading any audio."""
    data = _mapping(payload, "calibration plan")
    _reject_unknown(data, _PLAN_KEYS, "calibration plan")
    raw_speakers = data.get("speakers")
    if not isinstance(raw_speakers, list) or not raw_speakers:
        raise ValueError("speakers must be a non-empty list")
    raw_pairs = data.get("impostor_pairs")
    if raw_pairs is None:
        pairs = None
    else:
        if not isinstance(raw_pairs, list):
            raise ValueError("impostor_pairs must be a list of [reference, candidate] pairs")
        pairs = tuple(_parse_pair(item, index) for index, item in enumerate(raw_pairs))
    return CalibrationPlan(
        source_language=_string(data.get("source_language"), "source_language"),
        target_language=_string(data.get("target_language"), "target_language"),
        model_revision=_string(data.get("model_revision"), "model_revision"),
        preprocessing_id=_string(data.get("preprocessing_id"), "preprocessing_id"),
        speakers=tuple(_parse_speaker(item, index) for index, item in enumerate(raw_speakers)),
        impostor_pairs=pairs,
    )


def load_plan(path: Path) -> CalibrationPlan:
    """Read a JSON plan and resolve relative audio paths beside the plan file."""
    source = Path(path)
    try:
        text = source.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"cannot read calibration plan {source}: {exc}") from exc
    try:
        payload = json.loads(text)
    except ValueError as exc:
        raise ValueError(f"calibration plan {source} is not valid JSON: {exc}") from exc
    plan = parse_plan(payload)
    base = source.resolve().parent

    def resolved(value: Path) -> Path:
        value = Path(value).expanduser()
        return value if value.is_absolute() else base / value

    return replace(
        plan,
        speakers=tuple(
            replace(
                speaker,
                reference_wav=resolved(speaker.reference_wav),
                dub_wav=resolved(speaker.dub_wav),
            )
            for speaker in plan.speakers
        ),
    )


def _validate_header(plan: CalibrationPlan) -> None:
    if plan.source_language not in LANG_REGISTRY or plan.target_language not in LANG_REGISTRY:
        raise ValueError(
            f"unsupported calibration direction {plan.source_language!r}->{plan.target_language!r}"
        )
    if plan.source_language == plan.target_language:
        raise ValueError("cross-lingual calibration requires different source and target languages")
    if not isinstance(plan.model_revision, str) or not plan.model_revision.strip():
        raise ValueError("model_revision must be a non-empty string")
    if not isinstance(plan.preprocessing_id, str) or not plan.preprocessing_id.strip():
        raise ValueError("preprocessing_id must be a non-empty string")


def _validated_speakers(speakers: Sequence[SpeakerPlan]) -> tuple[SpeakerPlan, ...]:
    if len(speakers) < 2:
        raise ValueError("at least two speakers are required to build same/impostor rows")
    seen: dict[str, str] = {}
    for speaker in speakers:
        speaker_id = speaker.speaker_id
        if not isinstance(speaker_id, str) or not speaker_id:
            raise ValueError("speaker_id must be a non-empty string")
        if speaker_id != speaker_id.strip():
            raise ValueError(
                f"speaker_id {speaker_id!r} must not have leading or trailing whitespace"
            )
        if ":" in speaker_id or "->" in speaker_id:
            raise ValueError(
                f"speaker_id {speaker_id!r} must not contain ':' or '->'; "
                "those delimit stable sample IDs"
            )
        if speaker.split not in _SPLITS:
            raise ValueError(f"speaker {speaker_id!r} split must be 'train' or 'heldout'")
        if speaker_id in seen:
            if seen[speaker_id] != speaker.split:
                raise ValueError(
                    f"speaker {speaker_id!r} appears in both train and heldout splits; "
                    "one speaker must stay in one split"
                )
            raise ValueError(f"duplicate speaker_id {speaker_id!r}; speaker IDs must be unique")
        seen[speaker_id] = speaker.split
    return tuple(sorted(speakers, key=lambda item: item.speaker_id))


def _window_spans(speaker: SpeakerPlan, dub: MonoAudio) -> tuple[_WindowSpan, ...]:
    if not speaker.windows:
        raise ValueError(f"speaker {speaker.speaker_id!r} must declare at least one dub window")
    duration = dub.duration_seconds
    checked = [
        (
            _number(
                window.start_seconds,
                f"speaker {speaker.speaker_id!r} window {position} start_seconds",
            ),
            _number(
                window.end_seconds,
                f"speaker {speaker.speaker_id!r} window {position} end_seconds",
            ),
            _number(
                window.leading_trim_seconds,
                f"speaker {speaker.speaker_id!r} window {position} leading_trim_seconds",
            ),
            _number(
                window.trailing_trim_seconds,
                f"speaker {speaker.speaker_id!r} window {position} trailing_trim_seconds",
            ),
        )
        for position, window in enumerate(speaker.windows)
    ]
    ordered = sorted(checked, key=lambda item: (item[0], item[1]))
    spans: list[_WindowSpan] = []
    previous_end: float | None = None
    for index, (start, end, leading, trailing) in enumerate(ordered):
        label = f"speaker {speaker.speaker_id!r} window {index}"
        if start < 0:
            raise ValueError(f"{label} start must be non-negative")
        if end <= start:
            raise ValueError(f"{label} end must be greater than its start")
        if end > duration + 1e-9:
            raise ValueError(
                f"{label} ends at {end:.3f}s, outside the dub duration {duration:.3f}s"
            )
        if previous_end is not None and start < previous_end - 1e-9:
            raise ValueError(f"{label} overlaps the previous dub window; windows must not overlap")
        if leading < 0 or trailing < 0:
            raise ValueError(f"{label} trims must be non-negative")
        trimmed_start = start + leading
        trimmed_end = end - trailing
        if trimmed_end <= trimmed_start:
            raise ValueError(f"{label} trim leaves no audio")
        start_sample = round(trimmed_start * dub.sample_rate)
        end_sample = round(trimmed_end * dub.sample_rate)
        if start_sample < 0 or end_sample > len(dub.samples) or end_sample <= start_sample:
            raise ValueError(f"{label} maps outside the decoded dub audio")
        spans.append(_WindowSpan(index=index, start_sample=start_sample, end_sample=end_sample))
        previous_end = end
    return tuple(spans)


def _require_signal(audio: MonoAudio, label: str) -> None:
    if not any(sample != 0.0 for sample in audio.samples):
        raise ValueError(f"{label} is silent; a non-empty speech signal is required")


def _resolve_pairs(
    plan: CalibrationPlan, speakers: Sequence[SpeakerPlan]
) -> tuple[tuple[str, str], ...]:
    by_id = {speaker.speaker_id: speaker for speaker in speakers}
    if plan.impostor_pairs is None:
        candidates = [
            (reference, candidate)
            for reference in sorted(by_id)
            for candidate in sorted(by_id)
            if reference != candidate and by_id[reference].split == by_id[candidate].split
        ]
    else:
        if not plan.impostor_pairs:
            raise ValueError("impostor_pairs must contain at least one cross-speaker pair")
        candidates = []
        for item in plan.impostor_pairs:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError("impostor_pairs must be [reference, candidate] pairs")
            reference, candidate = item
            if not isinstance(reference, str) or not isinstance(candidate, str):
                raise ValueError("impostor_pairs must name speaker IDs as strings")
            if reference == candidate:
                raise ValueError("impostor pairs must name two different speakers")
            if reference not in by_id or candidate not in by_id:
                raise ValueError(
                    f"impostor pair {reference!r}->{candidate!r} names an unknown speaker"
                )
            if by_id[reference].split != by_id[candidate].split:
                raise ValueError(
                    f"impostor pair {reference!r}->{candidate!r} crosses train and heldout "
                    "splits; pair speakers within one split"
                )
            candidates.append((reference, candidate))
    pairs = tuple(sorted(set(candidates)))
    if not pairs:
        raise ValueError(
            "at least one cross-speaker impostor pair is required; "
            "add at least two speakers in the same split"
        )
    return pairs


def _prepare_plan(plan: CalibrationPlan) -> _PreparedPlan:
    if not isinstance(plan, CalibrationPlan):
        raise ValueError("plan must be a CalibrationPlan")
    _validate_header(plan)
    speakers = _validated_speakers(plan.speakers)
    pairs = _resolve_pairs(plan, speakers)
    prepared: list[_PreparedSpeaker] = []
    for speaker in speakers:
        reference = read_mono_wav(speaker.reference_wav)
        dub = read_mono_wav(speaker.dub_wav)
        _require_signal(reference, f"reference audio for speaker {speaker.speaker_id!r}")
        _require_signal(dub, f"dub audio for speaker {speaker.speaker_id!r}")
        prepared.append(
            _PreparedSpeaker(
                plan=speaker,
                reference=reference,
                dub=dub,
                windows=_window_spans(speaker, dub),
            )
        )
    return _PreparedPlan(
        plan=plan,
        speakers=tuple(prepared),
        pairs=pairs,
        window_count=sum(len(item.windows) for item in prepared),
    )


def _summary(prepared: _PreparedPlan) -> PlanSummary:
    by_id = {speaker.plan.speaker_id: speaker for speaker in prepared.speakers}
    return PlanSummary(
        source_language=prepared.plan.source_language,
        target_language=prepared.plan.target_language,
        model_revision=prepared.plan.model_revision,
        preprocessing_id=prepared.plan.preprocessing_id,
        speakers=len(prepared.speakers),
        train_speakers=sum(item.plan.split == "train" for item in prepared.speakers),
        heldout_speakers=sum(item.plan.split == "heldout" for item in prepared.speakers),
        windows=prepared.window_count,
        same_speaker_rows=prepared.window_count,
        impostor_rows=sum(len(by_id[candidate].windows) for _, candidate in prepared.pairs),
    )


def validate_plan(plan: CalibrationPlan) -> PlanSummary:
    """Validate speakers, WAV audio and windows without loading a model."""
    return _summary(_prepare_plan(plan))


def _checked_embedding(embedding: object, speaker_id: str) -> object:
    if embedding is None or isinstance(embedding, (str, bytes)):
        raise ValueError(f"embedder returned no usable embedding for speaker {speaker_id!r}")
    try:
        values = [float(value) for value in embedding]
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"embedder returned a non-numeric embedding for speaker {speaker_id!r}"
        ) from exc
    if not values or not all(math.isfinite(value) for value in values):
        raise ValueError(f"embedder returned an invalid embedding for speaker {speaker_id!r}")
    if not any(value != 0.0 for value in values):
        raise ValueError(f"embedder returned a zero embedding for speaker {speaker_id!r}")
    return embedding


def _checked_similarity(
    verifier: Verifier,
    samples: Sequence[float],
    sample_rate: int,
    reference_embedding: object,
    label: str,
) -> float:
    try:
        raw = verifier.similarity(samples, sample_rate, reference_embedding)
    except (AttributeError, TypeError) as exc:
        raise ValueError(f"verifier cannot score {label}: {exc}") from exc
    if isinstance(raw, bool):
        raise ValueError(f"verifier returned a boolean similarity for {label}")
    try:
        score = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"verifier returned a non-numeric similarity for {label}") from exc
    if not math.isfinite(score) or not -1.0 <= score <= 1.0:
        raise ValueError(f"verifier returned similarity {score!r} outside [-1, 1] for {label}")
    return score


def _row(
    plan: CalibrationPlan,
    *,
    reference: _PreparedSpeaker,
    candidate_speaker: str,
    span: _WindowSpan,
    similarity: float,
) -> SpeakerScore:
    reference_speaker = reference.plan.speaker_id
    sample_id = (
        f"{plan.source_language}->{plan.target_language}:{reference.plan.split}:"
        f"{reference_speaker}->{candidate_speaker}:w{span.index:03d}"
    )
    return SpeakerScore(
        sample_id=sample_id,
        source_language=plan.source_language,
        target_language=plan.target_language,
        model_revision=plan.model_revision,
        preprocessing_id=plan.preprocessing_id,
        split=reference.plan.split,
        reference_speaker=reference_speaker,
        candidate_speaker=candidate_speaker,
        similarity=similarity,
    )


def _build_prepared(
    prepared: _PreparedPlan, *, embedder: Embedder, verifier: Verifier
) -> CalibrationRows:
    if not callable(getattr(embedder, "embedding", None)):
        raise ValueError("embedder must provide embedding(samples, sample_rate)")
    if not callable(getattr(verifier, "similarity", None)):
        raise ValueError(
            "verifier must provide similarity(samples, sample_rate, reference_embedding)"
        )

    references: dict[str, object] = {}
    for speaker in prepared.speakers:
        reference_embedding = embedder.embedding(
            speaker.reference.samples, speaker.reference.sample_rate
        )
        references[speaker.plan.speaker_id] = _checked_embedding(
            reference_embedding, speaker.plan.speaker_id
        )

    rows: list[SpeakerScore] = []
    for speaker in prepared.speakers:
        reference_embedding = references[speaker.plan.speaker_id]
        for span in speaker.windows:
            samples = speaker.dub.samples[span.start_sample : span.end_sample]
            score = _checked_similarity(
                verifier,
                samples,
                speaker.dub.sample_rate,
                reference_embedding,
                f"speaker {speaker.plan.speaker_id!r} window {span.index}",
            )
            rows.append(
                _row(
                    prepared.plan,
                    reference=speaker,
                    candidate_speaker=speaker.plan.speaker_id,
                    span=span,
                    similarity=score,
                )
            )

    by_id = {speaker.plan.speaker_id: speaker for speaker in prepared.speakers}
    for reference_id, candidate_id in prepared.pairs:
        reference_embedding = references[reference_id]
        candidate = by_id[candidate_id]
        for span in candidate.windows:
            samples = candidate.dub.samples[span.start_sample : span.end_sample]
            score = _checked_similarity(
                verifier,
                samples,
                candidate.dub.sample_rate,
                reference_embedding,
                f"impostor {reference_id!r}->{candidate_id!r} window {span.index}",
            )
            rows.append(
                _row(
                    prepared.plan,
                    reference=by_id[reference_id],
                    candidate_speaker=candidate_id,
                    span=span,
                    similarity=score,
                )
            )

    return CalibrationRows(
        rows=tuple(rows),
        payload={"scores": [asdict(row) for row in rows]},
    )


def build_cross_lingual_rows(
    plan: CalibrationPlan, *, embedder: Embedder, verifier: Verifier
) -> CalibrationRows:
    """Build same-speaker rows per dub window plus cross-speaker impostor rows.

    Same-speaker rows come first, ordered by speaker ID and window start.
    Impostor rows follow, ordered by the sorted ``(reference, candidate)`` pair
    and window start. Sample IDs encode the direction, split, both speakers and
    window so reruns produce identical rows.
    """
    return _build_prepared(_prepare_plan(plan), embedder=embedder, verifier=verifier)


def write_rows(rows: CalibrationRows, destination: Path) -> None:
    """Create a new rows file; never overwrite an existing path."""
    with Path(destination).open("x", encoding="utf-8") as handle:
        handle.write(rows.to_json())


def _default_loader() -> object:
    raise RuntimeError(
        "cross-lingual calibration requires an injected local verifier loader; "
        "this CLI has no default model path and never downloads a model. "
        "Call main(loader=...) with a loader that returns an embedder and verifier."
    )


def _components(loaded: object) -> tuple[Embedder, Verifier]:
    if isinstance(loaded, tuple) and len(loaded) == 2:
        embedder, verifier = loaded
    else:
        embedder = verifier = loaded
    if not callable(getattr(embedder, "embedding", None)):
        raise ValueError("injected loader must return an embedder with embedding(...)")
    if not callable(getattr(verifier, "similarity", None)):
        raise ValueError("injected loader must return a verifier with similarity(...)")
    return embedder, verifier


def main(argv: list[str] | None = None, *, loader: VerifierLoader | None = None) -> int:
    """Validate a plan and, with an injected verifier, write new similarity rows."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path, help="JSON calibration plan")
    parser.add_argument("--output", type=Path, help="new JSON rows file; never overwritten")
    parser.add_argument(
        "--check-plan",
        action="store_true",
        help="validate the plan and its WAV files without loading a model",
    )
    args = parser.parse_args(argv)
    try:
        plan = load_plan(args.plan)
        if args.check_plan:
            summary = _summary(_prepare_plan(plan))
            print(
                f"Plan OK for {summary.source_language}->{summary.target_language}: "
                f"{summary.speakers} speakers, {summary.windows} windows, "
                f"{summary.same_speaker_rows} same-speaker rows, "
                f"{summary.impostor_rows} impostor rows."
            )
            return 0
        if args.output is None:
            parser.error("--output is required unless --check-plan is used")
        if args.output.resolve() == args.plan.resolve():
            parser.error("output must differ from the plan")
        if args.output.exists():
            parser.error(f"refusing to overwrite existing output: {args.output}")
        prepared = _prepare_plan(plan)
        selected = loader if loader is not None else _default_loader
        try:
            embedder, verifier = _components(selected())
        except RuntimeError as exc:
            parser.error(str(exc))
        result = _build_prepared(prepared, embedder=embedder, verifier=verifier)
        write_rows(result, args.output)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        parser.error(str(exc))
    print(f"Wrote {args.output}; no threshold was calibrated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
