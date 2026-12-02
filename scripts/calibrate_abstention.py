"""Fit and validate one mode-specific abstention artifact from reviewed diagnostics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag_assistant.abstention import (  # noqa: E402
    AbstentionError,
    calibrate_dataset,
    calibration_artifact_digest,
)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("bm25", "dense", "hybrid"), required=True)
    parser.add_argument("--embedding-model")
    parser.add_argument("--max-false-acceptance", type=float, required=True)
    parser.add_argument("--max-false-abstention", type=float, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    try:
        dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
        signature = dataset["retrieval_configuration"]
        if signature["mode"] != args.mode:
            raise AbstentionError("dataset retrieval mode does not match --mode")
        expected_model = signature.get("embedding_model")
        if expected_model != args.embedding_model:
            raise AbstentionError(
                "dataset embedding model does not match --embedding-model"
            )
        artifact = calibrate_dataset(
            args.dataset,
            expected_signature=signature,
            max_false_acceptance=args.max_false_acceptance,
            max_false_abstention=args.max_false_abstention,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError) as exc:
        parser.error(f"invalid calibration dataset: {exc}")
    except AbstentionError as exc:
        parser.error(str(exc))

    if args.output.exists() and not args.overwrite:
        parser.error("output already exists; pass --overwrite to replace it")
    serialized_artifact = (
        json.dumps(artifact, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    try:
        args.output.write_bytes(serialized_artifact)
    except OSError as exc:
        parser.error(f"cannot write calibration artifact: {exc}")
    print(
        json.dumps(
            {
                "status": artifact["status"],
                "mode": signature["mode"],
                "retrieval_signature": artifact["retrieval_signature"],
                "artifact_sha256": calibration_artifact_digest(serialized_artifact),
                "validation": artifact["validation"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
