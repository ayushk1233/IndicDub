"""Supported and candidate dubbing language pairs, with explicit evaluation status.

A pair is marked ``evaluated`` only after a reviewed short clip has been listened to
and judged. Other Indic source languages are *wired* (translation and synthesis take
their language codes) but stay ``candidate``: they may be ingested and drafted for an
evaluation, and exporting them for GPU synthesis requires an explicit opt-in.

The table is direction-agnostic: rows are ``(source, target)``, so Indic→Indic and
English→Indic directions can be added as they are evaluated. Five pairs are
evaluated: Hindi, Bengali and Tamil to English, plus Bengali and Tamil to Hindi.
However, a pair must also be a supported Maya synthesis target.
"""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

LANGUAGE_NAMES = {
    "as": "Assamese",
    "bn": "Bengali",
    "gu": "Gujarati",
    "hi": "Hindi",
    "kn": "Kannada",
    "ml": "Malayalam",
    "mr": "Marathi",
    "ne": "Nepali",
    "or": "Odia",
    "pa": "Punjabi",
    "sa": "Sanskrit",
    "si": "Sinhala",
    "ta": "Tamil",
    "te": "Telugu",
    "ur": "Urdu",
    "en": "English",
}

# IndicTrans2 and NLLB share these FLORES-style source codes for Indic languages.
INDIC_CODES = {
    "as": "asm_Beng",
    "bn": "ben_Beng",
    "gu": "guj_Gujr",
    "hi": "hin_Deva",
    "kn": "kan_Knda",
    "ml": "mal_Mlym",
    "mr": "mar_Deva",
    "ne": "npi_Deva",
    "or": "ory_Orya",
    "pa": "pan_Guru",
    "sa": "san_Deva",
    "si": "sin_Sinh",
    "ta": "tam_Taml",
    "te": "tel_Telu",
    "ur": "urd_Arab",
    "en": "eng_Latn",
}


# Maya2 Native synthesizes these targets: the 11 Indic languages it was trained on
# plus English. Urdu, Nepali, Sanskrit and Sinhala can be sources (translated to a
# supported target) but cannot be synthesis targets with this runtime.
SYNTHESIS_LANGUAGES = frozenset(
    {"as", "bn", "en", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te"}
)


def supports_synthesis(language: str) -> bool:
    return language in SYNTHESIS_LANGUAGES


@dataclass(frozen=True)
class LanguagePair:
    source: str
    target: str
    status: Literal["evaluated", "candidate"]
    translators: tuple[str, ...]
    synthesis: tuple[str, ...]
    notes: tuple[str, ...] = ()

    @property
    def label(self) -> str:
        return f"{self.source}->{self.target}"

    @property
    def source_code(self) -> str:
        return indic_code(self.source)

    @property
    def target_code(self) -> str:
        return indic_code(self.target)


def language_name(code: str) -> str:
    return LANGUAGE_NAMES.get(code, code)


def indic_code(code: str) -> str:
    try:
        return INDIC_CODES[code]
    except KeyError as error:
        raise ValueError(f"no IndicTrans2/NLLB language code for {code!r}") from error


def _candidate(source: str) -> LanguagePair:
    return LanguagePair(
        source=source,
        target="en",
        status="candidate",
        translators=("indic-trans2-200m", "nllb-200-distilled-600m"),
        synthesis=("maya2-native",),
        notes=(
            "Wired for evaluation but not judged on a reviewed clip.",
            "A local evaluation needs a clean single-speaker excerpt and fluent text review.",
            "Do not claim production quality or add the pair to public coverage before review.",
        ),
    )


PAIRS: dict[tuple[str, str], LanguagePair] = {
    ("hi", "en"): LanguagePair(
        source="hi",
        target="en",
        status="evaluated",
        translators=("indic-trans2-200m", "nllb-200-distilled-600m"),
        synthesis=("maya2-native",),
        notes=(
            "Three reviewed single-speaker samples: 40 s clip, Kavyanjali, Krishna.",
            "IndicTrans2-200M is the local default; Bodhan remains an optional GPU backend.",
        ),
    ),
    ("bn", "en"): LanguagePair(
        source="bn",
        target="en",
        status="evaluated",
        translators=("indic-trans2-200m", "nllb-200-distilled-600m"),
        synthesis=("maya2-native",),
        notes=(
            "One reviewed single-speaker clip (Sanjoy, 53 s); delivery 44325d05.",
            "Second speaker and longer material remain open.",
        ),
    ),
    ("bn", "hi"): LanguagePair(
        source="bn",
        target="hi",
        status="evaluated",
        translators=("human-supplied",),
        synthesis=("maya2-native",),
        notes=(
            "One reviewed Bengali-to-Hindi clip (Pradeep, 51 s); delivery 59a751f2.",
            "Second speaker and longer material remain open.",
        ),
    ),
    ("ta", "hi"): LanguagePair(
        source="ta",
        target="hi",
        status="evaluated",
        translators=("human-supplied",),
        synthesis=("maya2-native",),
        notes=(
            "One reviewed Tamil-to-Hindi clip (Marapun, 52 s); delivery 89c42d40.",
            "Second speaker and longer material remain open.",
        ),
    ),
    ("ta", "gu"): LanguagePair(
        source="ta",
        target="gu",
        status="evaluated",
        translators=("human-supplied",),
        synthesis=("maya2-native",),
        notes=(
            "One reviewed 52 s clip (Marapun); delivery 5a2b9329.",
            "Full 146 s video also approved; delivery 78a0608b.",
            "Speech-only and with-background; underfill closed by internal pause padding.",
            "Second speaker remains open.",
        ),
    ),
    ("ta", "te"): LanguagePair(
        source="ta",
        target="te",
        status="evaluated",
        translators=("human-supplied",),
        synthesis=("maya2-native",),
        notes=(
            "One reviewed full 146 s Tamil-to-Telugu video; delivery d4c742cd.",
            "Speech-only and with-background; underfill closed by internal pause padding.",
            "Second speaker remains open.",
        ),
    ),
    ("ta", "en"): LanguagePair(
        source="ta",
        target="en",
        status="evaluated",
        translators=("indic-trans2-200m", "nllb-200-distilled-600m"),
        synthesis=("maya2-native",),
        notes=(
            "One reviewed single-speaker clip (Sai, 43 s); delivery ba6e944e.",
            "Second speaker and longer material remain open.",
        ),
    ),
}
for _source in ("as", "gu", "kn", "ml", "mr", "ne", "or", "pa", "sa", "si", "te", "ur"):
    PAIRS[(_source, "en")] = _candidate(_source)


def evaluated_pairs() -> list[LanguagePair]:
    return [PAIRS[key] for key in sorted(PAIRS) if PAIRS[key].status == "evaluated"]


def candidate_pairs() -> list[LanguagePair]:
    return [PAIRS[key] for key in sorted(PAIRS) if PAIRS[key].status == "candidate"]


def all_pairs() -> list[LanguagePair]:
    return [PAIRS[key] for key in sorted(PAIRS)]


def supported_pairs() -> list[LanguagePair]:
    """Production-supported pairs; candidate languages are excluded."""
    return evaluated_pairs()


def require_pair(
    source: str, target: str = "en", *, allow_unevaluated: bool = False
) -> LanguagePair:
    """Return the pair, or reject it with what is evaluated and what is wired."""
    if not supports_synthesis(target):
        raise ValueError(
            f"Maya cannot synthesize target {target!r}; supported synthesis targets: "
            + ", ".join(sorted(SYNTHESIS_LANGUAGES))
        )
    pair = PAIRS.get((source, target))
    if pair is None:
        evaluated = ", ".join(item.label for item in evaluated_pairs()) or "none"
        candidates = ", ".join(item.label for item in candidate_pairs()) or "none"
        raise ValueError(
            f"unsupported language pair {source}->{target}; evaluated: {evaluated}; "
            f"wired candidates: {candidates}"
        )
    if pair.status == "candidate" and not allow_unevaluated:
        raise ValueError(
            f"language pair {pair.label} is wired for evaluation but has no reviewed "
            "sample; pass the unevaluated-language opt-in to run an evaluation"
        )
    return pair


@dataclass(frozen=True)
class Language:
    code: str
    name: str
    flores_code: str
    script: str
    unicode_block: tuple[int, int]
    baseline_units_per_sec: float
    ecapa_floor: float
    asr_fallback: str


LANG_REGISTRY = MappingProxyType(
    {
        lang.code: lang
        for lang in (
            Language(
                "as",
                "Assamese",
                "asm_Beng",
                "Bengali-Assamese",
                (0x0980, 0x09FF),
                5.2,
                0.60,
                "IndicConformer",
            ),
            Language(
                "bn",
                "Bengali",
                "ben_Beng",
                "Bengali",
                (0x0980, 0x09FF),
                5.5,
                0.65,
                "IndicConformer",
            ),
            Language(
                "en", "English", "eng_Latn", "Latin", (0x0041, 0x007A), 4.2, 0.65, "Faster-Whisper"
            ),
            Language(
                "gu",
                "Gujarati",
                "guj_Gujr",
                "Gujarati",
                (0x0A80, 0x0AFF),
                5.5,
                0.65,
                "IndicConformer",
            ),
            Language(
                "hi",
                "Hindi",
                "hin_Deva",
                "Devanagari",
                (0x0900, 0x097F),
                5.8,
                0.65,
                "IndicConformer",
            ),
            Language(
                "kn",
                "Kannada",
                "kan_Knda",
                "Kannada",
                (0x0C80, 0x0CFF),
                5.6,
                0.65,
                "IndicConformer",
            ),
            Language(
                "ml",
                "Malayalam",
                "mal_Mlym",
                "Malayalam",
                (0x0D00, 0x0D7F),
                6.0,
                0.65,
                "IndicConformer",
            ),
            Language(
                "mr",
                "Marathi",
                "mar_Deva",
                "Devanagari",
                (0x0900, 0x097F),
                5.6,
                0.65,
                "IndicConformer",
            ),
            Language(
                "or", "Odia", "ory_Orya", "Odia", (0x0B00, 0x0B7F), 5.4, 0.65, "IndicConformer"
            ),
            Language(
                "pa",
                "Punjabi",
                "pan_Guru",
                "Gurmukhi",
                (0x0A00, 0x0A7F),
                5.6,
                0.65,
                "IndicConformer",
            ),
            Language(
                "ta", "Tamil", "tam_Taml", "Tamil", (0x0B80, 0x0BFF), 6.2, 0.65, "IndicConformer"
            ),
            Language(
                "te", "Telugu", "tel_Telu", "Telugu", (0x0C00, 0x0C7F), 6.0, 0.65, "IndicConformer"
            ),
        )
    }
)


def require_local_asr_source(language: str, *, detected: bool = False) -> None:
    """Validate a source language against the automated transcription routes."""
    if language in LANG_REGISTRY:
        return
    name = LANGUAGE_NAMES.get(language, language)
    prefix = f"Auto-detection selected {name}. " if detected else ""
    guidance = (
        "If the video is spoken in Hindi, select Hindi as the source language and try again."
        if language == "ur"
        else "If detection picked the wrong language, select the spoken language manually."
    )
    raise ValueError(f"{prefix}Speech transcription for {name} is unavailable. {guidance}")
