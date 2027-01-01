"""Runner for the 13-paper foundational source-to-field replication suite."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.replications.papers_cellular import (  # noqa: E402
    run_r01_hodgkin_huxley_1952,
    run_r02_rall_1959,
    run_r03_brette_gerstner_2005,
    run_r04_izhikevich_2003,
)
from scripts.replications.papers_circuits import (  # noqa: E402
    run_r05_vogels_2011,
    run_r06_brunel_2000,
    run_r07_wilson_cowan_1972,
    run_r08_jansen_rit_1995,
    run_r09_mejias_2016,
)
from scripts.replications.papers_fields import (  # noqa: E402
    run_r10_holt_koch_1999,
    run_r11_pettersen_2006,
    run_r12_linden_2011,
    run_r13_anastassiou_2011,
)
from scripts.replications.rubric import ReplicationResult  # noqa: E402

REGISTRY: dict[str, Callable[[str, Path | None], ReplicationResult]] = {
    "R01": run_r01_hodgkin_huxley_1952,
    "R02": run_r02_rall_1959,
    "R03": run_r03_brette_gerstner_2005,
    "R04": run_r04_izhikevich_2003,
    "R05": run_r05_vogels_2011,
    "R06": run_r06_brunel_2000,
    "R07": run_r07_wilson_cowan_1972,
    "R08": run_r08_jansen_rit_1995,
    "R09": run_r09_mejias_2016,
    "R10": run_r10_holt_koch_1999,
    "R11": run_r11_pettersen_2006,
    "R12": run_r12_linden_2011,
    "R13": run_r13_anastassiou_2011,
}

DEFAULT_TRACE_DIR = Path(
    os.environ.get(
        "JAXFNE_PREPRINT_DATA",
        str(REPO_ROOT / "paper" / "source_to_field" / "data"),
    )
) / "foundational_traces"
SCORECARD_DIR = REPO_ROOT / "artifacts" / "runs" / "benchmark" / "foundational_replications"


def _git_sha() -> str:
    return subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
        capture_output=True, text=True, check=True, timeout=60,
    ).stdout.strip()


def _atomic_write_text(path: Path, text: str) -> None:
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(text)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def run_papers(paper_ids: list[str], trace_dir: Path | None = DEFAULT_TRACE_DIR) -> list[dict]:
    """Execute requested papers and return serialized scorecard dictionaries."""
    sha = _git_sha()
    rows = []
    for pid in paper_ids:
        res = REGISTRY[pid](sha, trace_dir)
        rows.append(res.to_dict())
    return rows


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if hasattr(obj, "ndim") and hasattr(obj, "tolist"):
        if obj.ndim == 0:
            return _json_safe(obj.item())
        return _json_safe(obj.tolist())
    if hasattr(obj, "item"):
        return obj.item()
    return obj


def write_scorecard(rows: list[dict], out_dir: Path = SCORECARD_DIR) -> None:
    """Write scorecard.json and SUMMARY.md into artifacts/."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n_pass = sum(1 for r in rows if r["score"] == 100 and r["status"] == "CONFIRMED_STABLE")
    payload = _json_safe({
        "schema": "jaxfne-foundational-replications/1",
        "git_sha": rows[0]["git_sha"] if rows else _git_sha(),
        "total_papers": len(rows),
        "confirmed_stable_count": n_pass,
        "papers": rows,
    })
    _atomic_write_text(
        out_dir / "scorecard.json",
        json.dumps(payload, indent=2) + "\n",
    )
    lines = [
        "# Foundational Source-to-Field Replications (100/100 Noncompensatory Scorecard)",
        "",
        f"Git SHA: `{payload['git_sha']}` · Confirmed Stable: **{n_pass}/{len(rows)}**",
        "",
        "| ID | Paper | Score | Status | Backend | Wall (s) |",
        "|---|---|---:|---|---|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['paper_id']} | {r['title']} | {r['score']}/100 | {r['status']} | {r['backend']} | {r['wall_s']:.2f} |"
        )
    lines.append("")
    _atomic_write_text(out_dir / "SUMMARY.md", "\n".join(lines))


def main() -> int:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--all", action="store_true")
    group.add_argument("--paper", choices=sorted(REGISTRY))
    parser.add_argument("--no-traces", action="store_true")
    parser.add_argument("--trace-dir", type=Path, default=DEFAULT_TRACE_DIR)
    args = parser.parse_args()

    ids = sorted(REGISTRY) if args.all else [args.paper]
    tdir = None if args.no_traces else args.trace_dir
    rows = run_papers(ids, trace_dir=tdir)
    if args.all:
        write_scorecard(rows)
    for r in rows:
        print(f"{r['paper_id']}: {r['score']}/100 {r['status']} ({r['wall_s']:.2f}s)")
        if r["score"] != 100:
            for cat, info in r["categories"].items():
                if not info["passed"]:
                    print(f"  FAIL {cat}: {info['checks']}")
    return 0 if all(r["score"] == 100 and r["status"] == "CONFIRMED_STABLE" for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
