"""Check script, estimate spoken units, and prepare text for reviewed speech synthesis.

Unrecognized annotations remain in the input and block unattended use; removing
an explanation such as ``(sixty)`` can erase meaning. No inline synthesis tags
are accepted without verification against the selected runtime.
"""

import re
import unicodedata
from dataclasses import dataclass

from maya_dub.languages import LANG_REGISTRY

_ANNOTATION = re.compile(r"\([^()\[\]]*\)|\[[^()\[\]]*\]")
_STAGE_DIRECTIONS = frozenset(
    {"laugh", "laughs", "laughing", "laughter", "sigh", "sighs", "sighing"}
)
_VALID_INLINE_TAG = re.compile(r"^\[pause\s+\d+(?:\.\d+)?(?:s|ms)\]$", re.IGNORECASE)
_TRAILING_TAGS = re.compile(r"(?:\s*\[[^\[\]]*\])+\s*$")
_CONTINUATION_TERMINAL = re.compile(r"(?<!\.)(?:\.\.|\.|।)$")
_SIMPLE_EXPLANATION_WORD = re.compile(r"^[A-Za-z][A-Za-z'-]*$")
_AMBIGUOUS_EXPLANATION_PREFIXES = frozenset(
    {"approx", "aka", "e.g.", "etc", "i.e.", "note", "or", "see", "sic"}
)
_AGE_AFTER_NUMBER = re.compile(
    r"(?<![\w.,-])(?P<number>\d{1,3})(?=\s+years?\s+old\b|[- ]year[- ]old\b)",
    re.IGNORECASE,
)
_AGE_BEFORE_NUMBER = re.compile(
    r"\b(?:aged|age)\s+(?P<number>\d{1,3})(?!\w|[-]|[.,]\d)", re.IGNORECASE
)
_ONES = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


def normalize_english_ages(text: str) -> str:
    """Spell unambiguous English age expressions while preserving other numbers."""

    def words(match: re.Match[str]) -> str:
        number = match.group("number")
        if len(number) > 1 and number.startswith("0"):
            return match.group()
        age = int(number)
        if age > 120:
            return match.group()
        if age < 20:
            spoken = _ONES[age]
        elif age < 100:
            spoken = _TENS[age // 10] + ("-" + _ONES[age % 10] if age % 10 else "")
        else:
            remainder = age - 100
            suffix = "twenty" if remainder == 20 else _ONES[remainder]
            spoken = "one hundred" + (" " + suffix if remainder else "")
        start, end = match.span("number")
        return (
            match.group()[: start - match.start()] + spoken + match.group()[end - match.start() :]
        )

    return _AGE_BEFORE_NUMBER.sub(words, _AGE_AFTER_NUMBER.sub(words, text))


@dataclass(frozen=True)
class TextHygieneResult:
    text: str
    removed_directions: tuple[str, ...]
    review_annotations: tuple[str, ...]
    expanded_parentheticals: tuple[str, ...] = ()

    @property
    def requires_review(self) -> bool:
        return bool(self.review_annotations)


def is_valid_inline_tag(annotation: str) -> bool:
    """Return whether ``annotation`` is a supported Maya 2 Native inline tag."""
    return bool(_VALID_INLINE_TAG.match(annotation.strip()))


def strip_inline_tags(text: str) -> str:
    """Remove valid Maya 2 Native inline tags (e.g. ``[pause 0.4s]``) for purity checks."""

    def _replace(match: re.Match[str]) -> str:
        return "" if is_valid_inline_tag(match.group()) else match.group()

    return " ".join(_ANNOTATION.sub(_replace, text).split())


def _has_ambiguous_brackets(text: str) -> bool:
    depth = 0
    pairs = {")": "(", "]": "["}
    stack: list[str] = []
    malformed = False
    nested = False
    for char in text:
        if char in "([":
            nested |= bool(stack)
            stack.append(char)
            depth += 1
        elif char in ")]":
            if not stack or stack[-1] != pairs[char]:
                malformed = True
            else:
                stack.pop()
                depth -= 1
    return malformed or bool(stack) or bool(depth) or nested


def prepare_tts_text(text: str) -> TextHygieneResult:
    """Remove only explicit known stage directions and flag all other brackets.

    Ambiguous, nested, malformed and possible inline-tag content stays intact
    for review. This helper never rewrites or translates semantic content.
    """
    removed: list[str] = []
    review: list[str] = []

    # Nested or unbalanced brackets make the whole structure ambiguous. Do not
    # partially remove an inner annotation from a larger semantic expression.
    if _has_ambiguous_brackets(text):
        return TextHygieneResult(text, (), ("ambiguous or malformed brackets",))

    def replace(match: re.Match[str]) -> str:
        annotation = match.group()
        content = annotation[1:-1].strip().casefold()
        if content in _STAGE_DIRECTIONS:
            removed.append(annotation)
            return ""
        review.append(annotation)
        return annotation

    cleaned = _ANNOTATION.sub(replace, text)
    # Limit whitespace cleanup to the case where a removal produced a gap.
    if removed:
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
        cleaned = re.sub(r"[ \t]+([.,!?;:])", r"\1", cleaned)
    return TextHygieneResult(cleaned, tuple(removed), tuple(review))


def _split_trailing_tags(text: str) -> tuple[str, str]:
    """Split a suffix of valid inline tags from the spoken text, or change nothing."""
    match = _TRAILING_TAGS.search(text)
    if match is None:
        return text, ""
    tags = re.findall(r"\[[^\[\]]*\]", match.group())
    if not all(is_valid_inline_tag(tag) for tag in tags):
        return text, ""
    return text[: match.start()], match.group()


def strip_continuation_terminal(text: str, *, continuation: bool = True) -> str:
    """Soften a passage-final full stop when the passage continues into the next one.

    ``.``, ``..`` and ``।`` are replaced with a comma; ``?``, ``!`` and ``…`` are
    left alone because they carry their own prosody. The words are unchanged, valid
    inline tags (such as ``[pause 0.4s]``) are preserved, and ambiguous brackets or
    non-continuation text are returned exactly as received.
    """
    if not continuation or not text:
        return text
    if _has_ambiguous_brackets(text):
        return text
    stripped = text.rstrip()
    trailing = text[len(stripped) :]
    base, tags = _split_trailing_tags(stripped)
    match = _CONTINUATION_TERMINAL.search(base)
    if match is None or match.start() == 0:
        return text
    return base[: match.start()] + "," + base[match.end() :] + tags + trailing


def _lowercase_leading(phrase: str) -> str:
    if not phrase:
        return phrase
    if len(phrase) == 1:
        return phrase.lower()
    if phrase[0].isupper() and phrase[1].islower():
        return phrase[0].lower() + phrase[1:]
    return phrase


def _expand_simple_parenthetical(before: str, inner: str, after: str) -> str | None:
    preceding = before.rstrip(" \t")
    if not preceding or not (preceding[-1].isalnum() or preceding[-1] in "'’"):
        return None
    normalized = " ".join(inner.split())
    if not normalized:
        return None
    words = normalized.split(" ")
    if not 1 <= len(words) <= 3:
        return None
    if len(normalized) >= 2 and normalized.isupper():
        return None
    if words[0].casefold() in _AMBIGUOUS_EXPLANATION_PREFIXES:
        return None
    if not all(_SIMPLE_EXPLANATION_WORD.match(word) for word in words):
        return None

    if len(words) >= 2 and words[0].casefold() == "meaning":
        clause = f", meaning {_lowercase_leading(' '.join(words[1:]))}"
    else:
        clause = f", which means {_lowercase_leading(normalized)}"

    after_nonspace = after.lstrip(" \t")
    if after_nonspace and after_nonspace[0] not in ".,;:!?—-)":
        clause += ","
    return clause


def sanitize_for_tts(text: str, *, expand_parentheticals: bool = False) -> TextHygieneResult:
    """Sanitize text for Maya 2 Native TTS synthesis.

    Preserves valid inline tags (such as ``[pause 0.4s]``), strips explicit
    stage directions (such as ``(laughs)`` and ``[sigh]``), and optionally
    expands simple explanatory parentheticals like ``"Sathia (Sixty)"`` into
    ``"Sathia, which means sixty"``. Complex or ambiguous brackets remain
    intact and are flagged in ``review_annotations``.
    """
    if _has_ambiguous_brackets(text):
        return TextHygieneResult(text, (), ("ambiguous or malformed brackets",))

    removed: list[str] = []

    def strip_directions(match: re.Match[str]) -> str:
        annotation = match.group()
        if is_valid_inline_tag(annotation):
            return annotation
        content = annotation[1:-1].strip().casefold()
        if content in _STAGE_DIRECTIONS:
            removed.append(annotation)
            return ""
        return annotation

    stage_cleaned = _ANNOTATION.sub(strip_directions, text)
    if removed:
        stage_cleaned = re.sub(r"[ \t]{2,}", " ", stage_cleaned).strip()
        stage_cleaned = re.sub(r"[ \t]+([.,!?;:])", r"\1", stage_cleaned)

    review: list[str] = []
    expanded: list[str] = []
    parts: list[str] = []
    cursor = 0
    for match in _ANNOTATION.finditer(stage_cleaned):
        parts.append(stage_cleaned[cursor : match.start()])
        annotation = match.group()
        if is_valid_inline_tag(annotation):
            parts.append(annotation)
        elif expand_parentheticals and annotation.startswith("("):
            before = "".join(parts)
            after = stage_cleaned[match.end() :]
            replacement = _expand_simple_parenthetical(before, annotation[1:-1], after)
            if replacement is not None:
                if parts:
                    parts[-1] = parts[-1].rstrip(" \t")
                parts.append(replacement)
                expanded.append(annotation)
            else:
                parts.append(annotation)
                review.append(annotation)
        else:
            parts.append(annotation)
            review.append(annotation)
        cursor = match.end()
    parts.append(stage_cleaned[cursor:])
    cleaned = "".join(parts)
    return TextHygieneResult(cleaned, tuple(removed), tuple(review), tuple(expanded))


# Script and spoken-unit checks used to budget and screen rewrite candidates.
_ENGLISH_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?", re.IGNORECASE)
_VOWEL_GROUP = re.compile(r"[aeiouy]+", re.IGNORECASE)


def _language(lang: str):
    try:
        return LANG_REGISTRY[lang]
    except KeyError as exc:
        raise ValueError(f"unsupported language: {lang!r}") from exc


def _english_syllables(word: str) -> int:
    word = word.lower().replace("'", "")
    count = len(_VOWEL_GROUP.findall(word))
    # This is deliberately conservative: silent final e is common, but the
    # consonant+le ending normally contributes a syllable ("table").
    if word.endswith("e") and count > 1 and not re.search(r"[^aeiou]le$", word):
        count -= 1
    return max(1, count)


def count_spoken_units(text: str, lang: str) -> int:
    """Estimate English syllables or Indic aksharas in ``text``.

    Foreign-script words and digits are not counted; callers should normalize
    numbers and check purity before using the estimate as a synthesis budget.
    """
    language = _language(lang)
    if lang == "en":
        return sum(_english_syllables(word.group()) for word in _ENGLISH_WORD.finditer(text))

    start, end = language.unicode_block
    count = 0
    joined = False
    has_base = False
    for char in unicodedata.normalize("NFC", text):
        category = unicodedata.category(char)
        if start <= ord(char) <= end and category.startswith("L"):
            if not joined or not has_base:
                count += 1
            has_base = True
            joined = False
        elif start <= ord(char) <= end and category.startswith("M"):
            if "VIRAMA" in unicodedata.name(char, "") or "HALANT" in unicodedata.name(char, ""):
                joined = has_base
            # Other vowel marks and accents stay on the current akshara.
        elif char in "\u200c\u200d" and joined:
            continue
        else:
            has_base = False
            joined = False
    return count


def check_script_purity(text: str, tgt_lang: str) -> tuple[bool, float]:
    """Return whether all alphabetic characters use the target block and foreign ratio.

    Shared scripts cannot distinguish languages (for example Hindi/Marathi).
    Text without alphabetic characters has no foreign characters.
    """
    start, end = _language(tgt_lang).unicode_block
    letters = [char for char in unicodedata.normalize("NFC", text) if char.isalpha()]
    if not letters:
        return True, 0.0
    foreign = sum(not start <= ord(char) <= end for char in letters)
    return foreign == 0, foreign / len(letters)
