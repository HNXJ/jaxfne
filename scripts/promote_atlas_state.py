#!/usr/bin/env python3
"""Promote an atlas figure state: GENERATED -> VALIDATED -> CANONICAL (Batch B4).

Promotion is a gated batch operation, never a hand-edit. Requirements:
every panel AVAILABLE, manifest sha matches recomputed panels hash, and an
explicit reason. The promoter, git HEAD, and UTC time are recorded.

Usage:
    python scripts/promote_atlas_state.py --dir docs/_static/atlas/foo \
        --to validated --reason "Batch C6: gates green on <sha>"
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts._eol import write_text_keep_eol  # noqa: E402

VALID = ("validated", "canonical")


def _reject_non_finite_constant(val: str) -> None:
    raise ValueError(f"non-finite JSON constant rejected: {val}")


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, val in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key rejected: {key!r}")
        out[key] = val
    return out


def _load_json_strict(path: Path) -> dict:
    data = json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=_reject_non_finite_constant,
        object_pairs_hook=_reject_duplicate_keys,
    )
    if not isinstance(data, dict):
        raise ValueError(f"manifest JSON must be an object: {path}")
    return data


def _panels_sha256(panels: list) -> str:
    return hashlib.sha256(
        json.dumps(panels, sort_keys=True, allow_nan=False).encode("utf-8")
    ).hexdigest()[:16]


def _resolve_manifest_path(d: Path) -> Path:
    if "\x00" in str(d):
        raise ValueError(f"atlas directory contains NUL byte: {str(d)!r}")
    base = d.resolve()
    manifest_path = base / "manifest.json"
    resolved = manifest_path.resolve()
    if manifest_path.is_symlink() or not resolved.is_relative_to(base):
        raise ValueError(f"manifest path escapes atlas directory: {manifest_path}")
    return resolved


def _git_head(root: Path) -> str:
    try:
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            text=True,
            timeout=60,
        ).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"failed to resolve git HEAD in {root}: {exc}") from exc
    if not head:
        raise RuntimeError(f"git rev-parse HEAD returned empty output in {root}")
    return head


def promote(d: Path, to: str, reason: str) -> dict:
    manifest_path = _resolve_manifest_path(d)
    manifest = _load_json_strict(manifest_path)
    order = {"generated": 0, "validated": 1, "canonical": 2}
    cur_raw = manifest.get("figure_state", "generated")
    if not isinstance(cur_raw, str) or cur_raw not in order:
        raise SystemExit(f"unknown figure_state: {cur_raw!r}")
    cur = cur_raw
    if to not in VALID:
        raise SystemExit(f"target must be one of {VALID}")
    if order[cur] >= order[to]:
        raise SystemExit(f"cannot promote {cur} -> {to} (no downgrades, no repeats)")
    if to == "canonical" and cur != "validated":
        raise SystemExit("canonical requires validated first")
    panels = manifest.get("panels", [])
    if not isinstance(panels, list):
        raise SystemExit("manifest panels must be a list")
    bad = [p.get("file") for p in panels
           if not isinstance(p, dict) or p.get("status") not in ("AVAILABLE", "OMITTED")]
    if not panels or bad:
        raise SystemExit(
            "all panels must be AVAILABLE or OMITTED "
            f"(blocking: {bad})")
    recomputed = _panels_sha256(panels)
    if recomputed != manifest.get("sha256"):
        raise SystemExit("manifest sha256 does not match panels (hand-edit suspected)")
    if not reason.strip():
        raise SystemExit("a reason is required")
    manifest["figure_state"] = to
    manifest.setdefault("promotion", []).append({
        "to": to,
        "reason": reason.strip(),
        "promoter": "promote_atlas_state.py",
        "git_head": _git_head(ROOT),
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    })
    write_text_keep_eol(manifest_path, json.dumps(manifest, indent=2))
    return {"dir": str(d), "state": to, "panels": len(panels)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", required=True)
    parser.add_argument("--to", required=True, choices=list(VALID))
    parser.add_argument("--reason", required=True)
    args = parser.parse_args(argv)
    result = promote(Path(args.dir), args.to, args.reason)
    print(f"promoted {result['dir']} -> {result['state']} "
          f"({result['panels']} panels)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
