"""Compare verified synthesized translations without choosing or altering speech."""

import argparse
import html
import os
import shutil
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import Field

from maya_dub.bundles.io import (
    contained_file,
    describe_audio,
    validate_request_bundle,
    validate_result_bundle,
    write_record_new,
)
from maya_dub.contracts import Contract, Identifier, Sha256, Text, Versioned, digest


class CandidateMeasurement(Contract):
    """Measured timing and provenance for one synthesized candidate."""

    request_digest: Sha256
    result_digest: Sha256
    attempt_id: Identifier
    text: Text
    audio_sha256: Sha256
    sample_count: int = Field(gt=0)
    sample_rate: int = Field(gt=0)
    available_seconds: float = Field(gt=0)
    duration_seconds: float = Field(gt=0)
    difference_seconds: float
    fits: bool


class CandidateReport(Versioned):
    """Comparison of candidates that still require human review."""

    record_type: Literal["maya_candidate_report"] = "maya_candidate_report"
    segment_id: Identifier
    candidates: list[CandidateMeasurement] = Field(min_length=1)
    chosen_candidate: None = None
    fidelity_verified: Literal[False] = False
    listening_verified: Literal[False] = False
    notes: list[str]


def compare_candidates(segment_id: str, bundles: list[tuple[Path, Path]]) -> CandidateReport:
    """Measure each request-bound candidate; compare only matching source and runtime.

    Reports preserve the caller's order. A fit does not establish meaning or audio quality.
    Individual candidate requests must already have approved translations and complete results.
    """
    if not bundles:
        raise ValueError("at least one candidate is required")
    baseline = None
    rows = []
    seen = set()
    for request_root, result_root in bundles:
        request = validate_request_bundle(request_root)
        result = validate_result_bundle(request, result_root, require_complete=True)
        request_id = digest(request)
        if request_id in seen:
            raise ValueError("duplicate candidate request")
        seen.add(request_id)
        segments = {item.segment_id: item for item in request.segments.segments}
        texts = {item.segment_id: item.text for item in request.translation.translations}
        results = {item.segment_id: item for item in result.segments}
        if segment_id not in segments:
            raise ValueError("candidate segment not present in request")
        segment = segments[segment_id]
        identity = (
            digest(request.source),
            digest(request.transcript),
            digest(request.segments),
            digest(request.reference),
            digest(request.runtime),
            tuple(
                sorted(
                    (item.path, item.sha256)
                    for item in request.inventory
                    if item.path != request.reference.audio.path
                )
            ),
            request.translation.source_language,
            request.translation.target_language,
        )
        if baseline is None:
            baseline = identity
        elif identity != baseline:
            raise ValueError("candidates differ in source, timing, reference, language, or runtime")
        audio = results[segment_id].audio
        if audio is None:
            raise ValueError("candidate audio missing")
        duration = audio.sample_count / audio.sample_rate
        available = segment.available_seconds
        # Compare in decimal time instead of rounding samples to the nearest slot boundary.
        from decimal import Decimal

        fits = (
            Decimal(audio.sample_count)
            <= (Decimal(str(segment.slot_end_seconds)) - Decimal(str(segment.start_seconds)))
            * audio.sample_rate
        )
        rows.append(
            CandidateMeasurement(
                request_digest=request_id,
                result_digest=digest(result),
                attempt_id=request.attempt_id,
                text=texts[segment_id],
                audio_sha256=audio.sha256,
                sample_count=audio.sample_count,
                sample_rate=audio.sample_rate,
                available_seconds=available,
                duration_seconds=duration,
                difference_seconds=duration - available,
                fits=fits,
            )
        )
    return CandidateReport(
        schema_version="1.0",
        segment_id=segment_id,
        candidates=rows,
        notes=[
            "Positive difference means overrun; negative difference means unused slot.",
            "No candidate was selected and no fidelity, content, or listening verdict was made.",
            "Each candidate came from its own approved request and verified result.",
        ],
    )


# Package candidates for a local listening review.
def prepare_candidate_review(
    segment_id: str, bundles: list[tuple[Path, Path]], destination: Path
) -> CandidateReport:
    """Copy verified audio into a new page; the page records no approval."""
    for request_root, result_root in bundles:
        for root in (request_root, result_root):
            if destination.resolve().is_relative_to(root.resolve()):
                raise ValueError("review destination must not be inside a sealed bundle")
    if destination.exists() or destination.is_symlink():
        raise ValueError("review destination already exists")
    report = compare_candidates(segment_id, bundles)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".candidate-review-", dir=destination.parent) as temp:
        root = Path(temp) / "package"
        root.mkdir()
        cards = []
        for index, ((request_root, result_root), candidate) in enumerate(
            zip(bundles, report.candidates, strict=True), 1
        ):
            request = validate_request_bundle(request_root)
            result = validate_result_bundle(request, result_root, require_complete=True)
            entry = next(item for item in result.segments if item.segment_id == segment_id)
            if entry.audio is None or entry.audio.sha256 != candidate.audio_sha256:
                raise ValueError("candidate changed while preparing review")
            name = f"candidate-{index}.wav"
            with (
                contained_file(result_root, entry.audio.path).open("rb") as source,
                (root / name).open("xb") as target,
            ):
                shutil.copyfileobj(source, target)
            copied = describe_audio(root, name)
            if copied.sha256 != candidate.audio_sha256:
                raise ValueError("candidate changed while copying")
            status = "Fits" if candidate.fits else "Overruns"
            cards.append(
                f"<section><h2>Candidate {index}</h2><p>{html.escape(candidate.text)}</p>"
                f"<p>{candidate.duration_seconds:.2f} seconds; "
                f"slot {candidate.available_seconds:.2f} seconds. {status}.</p>"
                f'<audio controls preload="none" src="{name}"></audio></section>'
            )
        write_record_new(root / "report.json", report)
        page = (
            '<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width">'
            """<meta http-equiv="Content-Security-Policy" content="default-src 'none'; """
            """media-src 'self' file:; style-src 'unsafe-inline'">"""
            "<title>Candidate listening review</title><style>"
            "body{font:17px system-ui;max-width:760px;margin:2em auto;"
            "padding:0 1em;line-height:1.5}"
            "section{border-top:1px solid #ccc;padding:1em 0}audio{width:100%}"
            "</style></head><body><h1>Compare dubbing candidates</h1>"
            "<p>Listen for meaning, completeness, voice and delivery. Fit is measured "
            "against the approved slot. No candidate has been selected.</p>"
            + "".join(cards)
            + "</body></html>"
        )
        (root / "review.html").write_text(page, encoding="utf-8")
        # Rename only after all copies and reports are complete.
        if destination.exists() or destination.is_symlink():
            raise ValueError("review destination already exists")
        os.rename(root, destination)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("segment_id")
    parser.add_argument(
        "--bundle",
        nargs=2,
        type=Path,
        action="append",
        required=True,
        metavar=("REQUEST", "RESULT"),
    )
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    for request_root, result_root in args.bundle:
        for root in (request_root, result_root):
            if args.report.resolve().is_relative_to(root.resolve()):
                parser.error("candidate report must not modify a sealed bundle")
    report = compare_candidates(args.segment_id, args.bundle)
    write_record_new(args.report, report)
    print(report.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
