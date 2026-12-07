"""Run the selected ASR adapters on a prepared worker job and retain evidence.

Use only on an explicitly authorized worker. Window boundaries are supplied in
excerpt-relative seconds and are not model-generated word alignment.
"""

import argparse
from pathlib import Path

from maya_dub.asr_worker import model_tree_digest as model_tree_digest
from maya_dub.asr_worker import run_worker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--primary-model", type=Path, required=True)
    parser.add_argument("--primary-revision", required=True)
    parser.add_argument(
        "--primary-engine",
        choices=("bodhan", "sravaani", "indicconformer"),
        default=None,
        help="default: bodhan for Indic sources, sravaani for English",
    )
    parser.add_argument("--fallback-model", type=Path, required=True)
    parser.add_argument("--fallback-revision", required=True)
    parser.add_argument("--primary-device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--asr-audio",
        type=Path,
        help="optional verified 16 kHz mono PCM16 derivative to transcribe",
    )
    args = parser.parse_args()
    receipt = run_worker(
        job=args.job,
        windows_file=args.windows,
        output=args.output,
        primary_dir=args.primary_model,
        primary_revision=args.primary_revision,
        primary_engine=args.primary_engine,
        fallback_dir=args.fallback_model,
        fallback_revision=args.fallback_revision,
        asr_audio=args.asr_audio,
        primary_device=args.primary_device,
    )
    print(f"ASR worker status: {receipt['status']}; receipt: {args.output / 'receipt.json'}")
    if receipt["status"] != "unreviewed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
