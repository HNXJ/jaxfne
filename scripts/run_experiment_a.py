#!/usr/bin/env python3
"""Experiment A (0.4.17-B) — canonical multiscale observation runner.

See docs/etudes/experiment_a.md. Freezes B1 canonical arrays then B2/B3
observation receipts without manuscript figures.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

from jaxfne.experiment_a.receipt import write_b3_bundle

if "site-packages" in (getattr(sys.modules["jaxfne"], "__file__", None) or ""):
    raise RuntimeError(
        "P-025: expected the repo jaxfne on sys.path, not site-packages"
    )

ROOT = Path(__file__).resolve().parents[1]


def _reject_non_finite_constant(token: str) -> None:
    raise ValueError(f"non-finite JSON constant: {token!r}")


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"duplicate JSON key: {k!r}")
        obj[k] = v
    return obj


def _load_json_strict(path: Path) -> object:
    return json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=_reject_non_finite_constant,
        object_pairs_hook=_reject_duplicate_keys,
    )


def main() -> int:
    bundle = write_b3_bundle()
    receipt = bundle["receipt"]
    verification = bundle["verification"]
    metrics = _load_json_strict(ROOT / receipt["metrics"])
    hashes_ok = all(verification["canonical_hashes"].values())
    print(
        json.dumps(
            {
                "levels": metrics["levels"],
                "protocol": metrics["protocol"],
                "package_head": metrics["package_head"],
                "canonical_hashes": verification["canonical_hashes"],
                "receipt_status": verification["tracked_receipts"]["b3_experiment_a_receipt.json"]["status"],
                "receipt": str(ROOT / "artifacts/etudes/experiment_a/b3_experiment_a_receipt.json"),
            },
            indent=2,
        )
    )
    return 0 if (metrics["levels"]["A"] and metrics["levels"]["B"] and hashes_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
