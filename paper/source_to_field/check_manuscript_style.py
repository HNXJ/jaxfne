"""Verify that main.tex and supplement.tex are free of internal repository/governance jargon."""

from __future__ import annotations

import re
import sys
from pathlib import Path

FORBIDDEN_PATTERNS = [
    r"CONFIRMED_STABLE",
    r"100/100",
    r"Computational Intelligence",
    r"Zero-registry",
    r"Repository thinning",
    r"Fail-closed",
    r"fail-closed",
    r"noncompensatory",
    r"Noncompensatory",
    r"scorecard",
    r"receipt",
    r"allowlisted",
    r"agent skills",
    r"\bPhase 2\b",
    r"\bPhase B\b",
    r"\bOCMA\b",
]


def main() -> int:
    base = Path(__file__).resolve().parent
    violations: list[str] = []
    for fname in ("main.tex", "supplement.tex"):
        text = (base / fname).read_text(encoding="utf-8")
        for idx, line in enumerate(text.splitlines(), start=1):
            for pat in FORBIDDEN_PATTERNS:
                if re.search(pat, line):
                    violations.append(f"{fname}:{idx}: matched {pat!r} -> {line.strip()}")
    if violations:
        print("\n".join(violations), file=sys.stderr)
        return 1
    print("OK: main.tex and supplement.tex are free of forbidden governance/repo terminology.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
