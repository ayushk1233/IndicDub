"""Continuity mastering and visible, explicitly unreviewed local-preview captions."""

from __future__ import annotations

import array
import math
import re
import subprocess
import textwrap
import wave
from pathlib import Path
from typing import Any

from maya_dub.bundles.io import describe_audio
from maya_dub.contracts import AudioAsset
from maya_dub.mixer import loudnorm_two_pass
from maya_dub.tts_text_hygiene import strip_inline_tags


def continuity_master(
    *,
    voice_root: Path,
    voice: AudioAsset,
    placements: list[dict[str, Any]],
    destination: Path,
    ffmpeg: str,
    timeout: float,
    ambient_root: Path | None = None,
    ambient: AudioAsset | None = None,
    original_root: Path | None = None,
    original: AudioAsset | None = None,
    source_matched: bool = False,
    loudness_reference: Path | None = None,
    flat_background_root: Path | None = None,
    flat_background: AudioAsset | None = None,
    flat_background_gain_db: float = 0.0,
    flat_target_i: float = -16.0,
    flat_target_tp: float = -1.0,
    flat_target_lra: float = 11.0,
    flat_voice_ratio: float = 3.0,
) -> AudioAsset:
    """Fade and compress vocals; mix an ambient bed at fixed gains and master loudness.

    ``flat_background`` is a third, explicit path for an already reconstructed
    untouched bed.  It is summed at ``flat_background_gain_db`` (0 dB by
    default) with no ducking and no original-source bed.  Existing callers that
    omit it keep the current ``continuity`` and ``source_matched`` behaviour.
    """
    if describe_audio(voice_root, voice.path) != voice:
        raise ValueError("continuity voice asset changed")
    if voice.channels != 1 or voice.sample_width_bytes != 2 or voice.sample_rate != 24000:
        raise ValueError("continuity requires 24 kHz mono PCM16")
    if (ambient is None) != (ambient_root is None) or (original is None) != (original_root is None):
        raise ValueError("background asset and root must be provided together")
    if (flat_background is None) != (flat_background_root is None):
        raise ValueError("flat background asset and root must be provided together")
    if flat_background is not None:
        if source_matched or ambient is not None or original is not None:
            raise ValueError(
                "flat background cannot be combined with source-matched, ambient or original audio"
            )
        if (
            not math.isfinite(flat_background_gain_db)
            or not -60.0 <= flat_background_gain_db <= 12.0
        ):
            raise ValueError("flat_background_gain_db must be finite and between -60 and 12 dB")
    assets = (
        (ambient_root, ambient),
        (original_root, original),
        (flat_background_root, flat_background),
    )
    for root, asset in assets:
        if asset is not None and root is not None:
            if describe_audio(root, asset.path) != asset:
                raise ValueError("continuity background asset changed")
            if (
                asset.channels,
                asset.sample_width_bytes,
                asset.sample_rate,
                asset.sample_count,
            ) != (1, 2, voice.sample_rate, voice.sample_count):
                raise ValueError("continuity background must match voice timeline")
    destination.mkdir(parents=False, exist_ok=False)
    with wave.open(str(voice_root / voice.path), "rb") as stream:
        pcm = array.array("h")
        pcm.frombytes(stream.readframes(stream.getnframes()))
    cursor = 0
    for item in placements:
        start, end = item["start_sample"], item["end_sample"]
        if (
            not isinstance(start, int)
            or not isinstance(end, int)
            or not cursor <= start < end <= len(pcm)
        ):
            raise ValueError("continuity placements must be ordered and in bounds")
        n = min(round(0.035 * voice.sample_rate), (end - start) // 2)
        for i in range(n):
            factor = i / (n - 1) if n > 1 else 0.0
            pcm[start + i] = round(pcm[start + i] * factor)
            pcm[end - 1 - i] = round(pcm[end - 1 - i] * factor)
        cursor = end
    faded = destination / "voice-faded.wav"
    with wave.open(str(faded), "wb") as stream:
        stream.setparams((1, 2, voice.sample_rate, 0, "NONE", "not compressed"))
        stream.writeframes(pcm.tobytes())
    if flat_background is not None:
        if flat_background_root is None:
            raise ValueError("flat background root is required")
        if not math.isfinite(flat_voice_ratio) or not 1.0 <= flat_voice_ratio <= 6.0:
            raise ValueError("flat_voice_ratio must be finite and between 1 and 6")
        mixdir = destination / "mix"
        mixdir.mkdir()
        filters = (
            "[0:a]acompressor=threshold=0.06:"
            f"ratio={flat_voice_ratio:.2f}:attack=15:release=180:makeup=1.8[voice];"
            f"[1:a]volume={flat_background_gain_db:.3f}dB[background];"
            "[voice][background]amix=inputs=2:duration=first:normalize=0,"
            "alimiter=limit=0.88:level=0:latency=1[mix]"
        )
        subprocess.run(
            [
                ffmpeg,
                "-v",
                "error",
                "-nostdin",
                "-n",
                "-i",
                str(faded),
                "-i",
                str(flat_background_root / flat_background.path),
                "-filter_complex",
                filters,
                "-map",
                "[mix]",
                "-ar",
                "24000",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(mixdir / "mix.wav"),
            ],
            check=True,
            timeout=timeout,
        )
        mix = describe_audio(mixdir, "mix.wav")
        if mix.sample_count != voice.sample_count:
            raise ValueError("flat background processing changed timeline sample count")
        result = loudnorm_two_pass(
            audio_root=mixdir,
            audio=mix,
            destination=destination / "normalized",
            target_i=flat_target_i,
            target_tp=flat_target_tp,
            target_lra=flat_target_lra,
            ffmpeg=ffmpeg,
            timeout_seconds=timeout,
        )
        return result.output.model_copy(update={"path": f"normalized/{result.output.path}"})

    if source_matched:
        if ambient is None or ambient_root is None or original is None or original_root is None:
            raise ValueError("source-matched mix requires ambient and original audio")

        def loudness(path: Path) -> float:
            result = subprocess.run(
                [
                    ffmpeg,
                    "-hide_banner",
                    "-nostats",
                    "-i",
                    str(path),
                    "-af",
                    "ebur128=peak=true",
                    "-f",
                    "null",
                    "-",
                ],
                capture_output=True,
                text=True,
                check=True,
                timeout=timeout,
            )
            values = re.findall(r"I:\s*(-?\d+(?:\.\d+)?)\s+LUFS", result.stderr)
            if not values:
                raise ValueError("source-matched loudness measurement unavailable")
            return float(values[-1])

        target = loudness(loudness_reference or original_root / original.path)
        if not -45 < target < -8:
            raise ValueError("source loudness outside source-matched calibration range")
        gain = -8.0
        for trial in range(1, 6):
            mixdir = destination / f"trial-{trial}"
            mixdir.mkdir()
            filters = (
                f"[0:a]afftdn=nr=5:nf=-55:tn=0,equalizer=f=4000:t=q:w=1:g=-2.5,"
                f"acompressor=threshold=0.1:ratio=1.4:attack=25:release=200:makeup=1,volume={gain:.3f}dB[voice];"
                "[1:a]afftdn=nr=8:nf=-45:tn=0,volume=0dB[ambient];"
                "[2:a]volume=-34dB[orig];[voice][ambient][orig]"
                "amix=inputs=3:duration=first:normalize=0,alimiter=limit=0.88:level=0:latency=1[mix]"
            )
            subprocess.run(
                [
                    ffmpeg,
                    "-v",
                    "error",
                    "-nostdin",
                    "-n",
                    "-i",
                    str(faded),
                    "-i",
                    str(ambient_root / ambient.path),
                    "-i",
                    str(original_root / original.path),
                    "-filter_complex",
                    filters,
                    "-map",
                    "[mix]",
                    "-ar",
                    "24000",
                    "-ac",
                    "1",
                    "-c:a",
                    "pcm_s16le",
                    str(mixdir / "mix.wav"),
                ],
                check=True,
                timeout=timeout,
            )
            mix = describe_audio(mixdir, "mix.wav")
            if mix.sample_count != voice.sample_count:
                raise ValueError("continuity processing changed timeline sample count")
            level = loudness(mixdir / "mix.wav")
            if abs(level - target) <= 0.2:
                break
            gain = max(-25.0, min(0.0, gain + target - level))
        if abs(level - target) > 0.5:
            raise ValueError("source-matched loudness target was not reached")
        return mix.model_copy(update={"path": f"trial-{trial}/mix.wav"})

    command = [ffmpeg, "-v", "error", "-nostdin", "-n", "-i", str(faded)]
    filters = ["[0:a]acompressor=threshold=0.06:ratio=3:attack=15:release=180:makeup=1.8[voice]"]
    inputs = "[voice]"
    if ambient is not None and ambient_root is not None:
        command += ["-i", str(ambient_root / ambient.path)]
        filters.append("[1:a]volume=6dB[ambient]")
        inputs += "[ambient]"
    if original is not None and original_root is not None:
        index = 2 if ambient is not None else 1
        command += ["-i", str(original_root / original.path)]
        filters.append(f"[{index}:a]volume=-28dB[original]")
        inputs += "[original]"
    count = 1 + int(ambient is not None) + int(original is not None)
    filters.append(
        f"{inputs}amix=inputs={count}:duration=first:normalize=0,"
        "alimiter=limit=0.88:level=0:latency=1[mix]"
    )
    mixdir = destination / "mix"
    mixdir.mkdir()
    command += [
        "-filter_complex",
        ";".join(filters),
        "-map",
        "[mix]",
        "-ar",
        "24000",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        str(mixdir / "mix.wav"),
    ]
    subprocess.run(command, check=True, timeout=timeout)
    mix = describe_audio(mixdir, "mix.wav")
    if mix.sample_count != voice.sample_count:
        raise ValueError("continuity processing changed timeline sample count")
    result = loudnorm_two_pass(
        audio_root=mixdir,
        audio=mix,
        destination=destination / "normalized",
        ffmpeg=ffmpeg,
        timeout_seconds=timeout,
    )
    return result.output.model_copy(update={"path": f"normalized/{result.output.path}"})


def _stamp(milliseconds: int) -> str:
    hours, rem = divmod(milliseconds, 3600000)
    minutes, rem = divmod(rem, 60000)
    seconds, millis = divmod(rem, 1000)
    return f"{hours:02}:{minutes:02}:{seconds:02},{millis:03}"


def _srt(path: Path, cues: list[tuple[int, int, str]]) -> None:
    with path.open("x", encoding="utf-8") as output:
        for index, (start, end, text) in enumerate(cues, 1):
            output.write(f"{index}\n{_stamp(start)} --> {_stamp(end)}\n{text}\n\n")


def _font(language: str, size: int):
    from PIL import ImageFont

    scripts = {
        "ta": "Tamil",
        "hi": "Devanagari",
        "mr": "Devanagari",
        "bn": "Bengali",
        "as": "Bengali",
        "te": "Telugu",
        "kn": "Kannada",
        "ml": "Malayalam",
        "gu": "Gujarati",
        "pa": "Gurmukhi",
        "or": "Oriya",
    }
    script = scripts.get(language)
    mac_names = {
        "Tamil": "Tamil Sangam MN.ttc",
        "Devanagari": "Devanagari Sangam MN.ttc",
        "Bengali": "Bangla Sangam MN.ttc",
        "Telugu": "Telugu Sangam MN.ttc",
        "Kannada": "Kannada Sangam MN.ttc",
        "Malayalam": "Malayalam Sangam MN.ttc",
        "Gujarati": "Gujarati Sangam MN.ttc",
        "Gurmukhi": "Gurmukhi Sangam MN.ttc",
        "Oriya": "Oriya Sangam MN.ttc",
    }
    if script:
        paths = [
            f"/System/Library/Fonts/Supplemental/{mac_names[script]}",
            f"/usr/share/fonts/truetype/noto/NotoSans{script}-Regular.ttf",
        ]
    else:
        paths = [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "DejaVuSans.ttf",
        ]
    for path in paths:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    raise ValueError(f"no suitable subtitle font installed for {language}")


def _wrap_pixels(draw, text: str, font, max_width: float) -> list[str]:
    """Wrap text to a pixel width, hard-splitting tokens that cannot fit."""
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if not current or draw.textlength(candidate, font=font) <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    wrapped: list[str] = []
    for line in lines or [text]:
        while len(line) > 1 and draw.textlength(line, font=font) > max_width:
            cut = len(line) - 1
            while cut > 1 and draw.textlength(line[:cut], font=font) > max_width:
                cut -= 1
            wrapped.append(line[:cut])
            line = line[cut:]
        wrapped.append(line)
    return wrapped


def create_local_captions(
    *,
    destination: Path,
    placements: list[dict[str, Any]],
    segments: list[Any],
    source_texts: dict[str, str],
    target_language: str,
    width: int,
    height: int,
    duration_seconds: float,
    sample_rate: int = 24000,
) -> tuple[Path, Path, Path]:
    """Write unreviewed target/source SRTs and transparent timed caption images."""
    from PIL import Image, ImageDraw

    if width <= 0 or height <= 0 or not math.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError("invalid video dimensions or duration")
    destination.mkdir(parents=False, exist_ok=False)
    frames = destination / "frames"
    frames.mkdir()
    english: list[tuple[int, int, str]] = []
    source: list[tuple[int, int, str]] = []
    prior_end = 0
    for item, segment in zip(placements, segments, strict=True):
        if item["segment_id"] != segment.segment_id:
            raise ValueError("caption placement identity mismatch")
        start = round(item["start_sample"] * 1000 / sample_rate)
        end = round(item["end_sample"] * 1000 / sample_rate)
        if not prior_end <= start < end <= round(duration_seconds * 1000) + 1:
            raise ValueError("caption placement is invalid or overlapping")
        prior_end = end
        text = strip_inline_tags(item["text"])
        lines = textwrap.wrap(
            " ".join(text.split()), width=45, break_long_words=True, break_on_hyphens=False
        )
        groups = ["\n".join(lines[i : i + 2]) for i in range(0, len(lines), 2)]
        if not groups or end - start < len(groups):
            raise ValueError("passage cannot be split into nonempty subtitle cues")
        weights = [len(group.replace("\n", " ")) for group in groups]
        total = sum(weights)
        elapsed = 0
        cursor = start
        for index, (group, weight) in enumerate(zip(groups, weights, strict=True)):
            elapsed += weight
            stop = (
                end if index == len(groups) - 1 else start + round((end - start) * elapsed / total)
            )
            if stop <= cursor:
                raise ValueError("subtitle cue has zero duration")
            english.append((cursor, stop, group))
            cursor = stop
        transcript = " ".join(source_texts[segment.segment_id].split())
        source.append(
            (round(segment.start_seconds * 1000), round(segment.end_seconds * 1000), transcript)
        )
    target_srt, source_srt = (
        destination / "target-unreviewed.srt",
        destination / "source-unreviewed.srt",
    )
    _srt(target_srt, english)
    _srt(source_srt, source)
    base_font_size = max(12, round(height * 37 / 606))
    blank = frames / "blank.png"
    Image.new("RGBA", (width, height), (0, 0, 0, 0)).save(blank)
    sequence: list[tuple[str, int]] = []
    cursor = 0
    for index, (start, end, text) in enumerate(english):
        if start > cursor:
            sequence.append(("blank.png", start - cursor))
        image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        max_text_width = width * 0.9
        font_size = base_font_size
        font = _font(target_language, font_size)
        lines = _wrap_pixels(draw, " ".join(text.split()), font, max_text_width)
        while font_size > 5 and not all(
            draw.textlength(line, font=font) <= max_text_width for line in lines
        ):
            font_size -= 1
            font = _font(target_language, font_size)
            lines = _wrap_pixels(draw, " ".join(text.split()), font, max_text_width)
        max_width = max(draw.textlength(line, font=font) for line in lines)
        spacing = max(12, round(font_size * 1.3))
        top = max(0, height - round(height * 40 / 606) - (spacing * len(lines) + 24))
        draw.rounded_rectangle(
            (
                max(0, (width - max_width) / 2 - 22),
                top,
                min(width, (width + max_width) / 2 + 22),
                height - round(height * 40 / 606),
            ),
            radius=9,
            fill=(0, 0, 0, 190),
        )
        for line_index, line in enumerate(lines):
            draw.text(
                (width / 2, top + 10 + line_index * spacing),
                line,
                font=font,
                fill="white",
                stroke_width=1,
                stroke_fill="black",
                anchor="mt",
            )
        name = f"{index:05d}.png"
        image.save(frames / name)
        sequence.append((name, end - start))
        cursor = end
    last = round(duration_seconds * 1000)
    if last > cursor:
        sequence.append(("blank.png", last - cursor))
    concat = frames / "captions.ffconcat"
    with concat.open("x", encoding="utf-8") as output:
        output.write("ffconcat version 1.0\n")
        for name, duration in sequence:
            output.write(f"file '{name}'\nduration {duration / 1000:.3f}\n")
        output.write("file 'blank.png'\n")
    return target_srt, source_srt, concat
