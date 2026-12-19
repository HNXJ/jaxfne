"""CLI entrypoint to build and verify all 32 publication figures."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from paper.source_to_field.fig_style import apply_rc  # noqa: E402

FIG_DIR = Path(__file__).resolve().parent / "figures"
DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"


def main() -> int:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--main", action="store_true")
    group.add_argument("--supp", action="store_true")
    group.add_argument("--all", action="store_true")
    group.add_argument("--workflows-only", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=FIG_DIR)
    parser.add_argument("--manifest", type=Path, default=None)
    args = parser.parse_args()

    os.environ["JAXFNE_PREPRINT_DATA"] = str(args.data_dir)
    from paper.source_to_field.build_main_figures import build_all_main, build_fig_workflows
    from paper.source_to_field.build_supp_figures import build_all_supp

    apply_rc()
    records = []
    if args.workflows_only:
        sz, findings = build_fig_workflows(args.out_dir)
        records.append({"file": "fig_standard_workflows.pdf", "bytes": sz, "findings": findings})
    if args.main or args.all:
        records.extend(build_all_main(args.out_dir))
    if args.supp or args.all:
        records.extend(build_all_supp(args.out_dir))

    if args.manifest is not None:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")

    total_findings = 0
    for rec in records:
        kb = rec["bytes"] / 1024.0
        nf = len(rec["findings"])
        total_findings += nf
        flag = f" [WARN: {rec['findings']}]" if nf else ""
        print(f"{rec['file']}: {kb:.1f} KB{flag}")
    print(f"Total figures: {len(records)}, max KB: {max(r['bytes'] for r in records) / 1024.0:.1f}, overlap/clip findings: {total_findings}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
