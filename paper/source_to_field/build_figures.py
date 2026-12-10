"""CLI entrypoint to build and verify all 32 publication figures."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from paper.source_to_field.build_main_figures import build_all_main  # noqa: E402
from paper.source_to_field.build_supp_figures import build_all_supp  # noqa: E402
from paper.source_to_field.fig_style import apply_rc  # noqa: E402

FIG_DIR = Path(__file__).resolve().parent / "figures"
MANIFEST_PATH = Path("/home/hamm/.cache/claude-tmp/source_to_field_fig_manifest.json")


def main() -> int:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--main", action="store_true")
    group.add_argument("--supp", action="store_true")
    group.add_argument("--all", action="store_true")
    args = parser.parse_args()

    apply_rc()
    records = []
    if args.main or args.all:
        records.extend(build_all_main(FIG_DIR))
    if args.supp or args.all:
        records.extend(build_all_supp(FIG_DIR))

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")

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
