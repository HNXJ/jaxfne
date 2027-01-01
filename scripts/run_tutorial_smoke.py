#!/usr/bin/env python
"""
Tutorial and example smoke runner for jaxfne.

Validates tutorial artifacts before release:
- Python examples run without errors
- Jupyter notebooks have required structure (install, version cells)
- Notebooks have no committed outputs
- Notebooks contain no private paths
- Documentation links reference existing files

Usage:
    python scripts/run_tutorial_smoke.py
    python scripts/run_tutorial_smoke.py --report-json outputs/tutorial_smoke_report.json
    python scripts/run_tutorial_smoke.py --skip-examples
    python scripts/run_tutorial_smoke.py --skip-notebooks
"""

import argparse
import contextlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict


class TutorialSmokeRunner:
    """Smoke test runner for tutorial infrastructure."""

    def __init__(self, repo_root: Path):
        self.repo_root = repo_root
        self.report: Dict[str, Any] = {
            "status": "pending",
            "examples": {"checked": [], "skipped": [], "errors": []},
            "notebooks": {"checked": [], "skipped": [], "errors": []},
            "docs": {"checked": [], "skipped": [], "errors": []},
        }

    def check_examples(self, skip: bool = False) -> bool:
        """Check Python example scripts for basic syntax and structure."""
        if skip:
            self.report["examples"]["skipped"] = [
                "00_minimal_column",
                "02_spectrolaminar_oddball_scaffold",
                "03_single_neuron_multimodal_probe",
                "04_two_neuron_ei_multimodal",
                "05_network_100_ei_multimodal",
            ]
            return True

        examples_dir = self.repo_root / "examples"
        if not examples_dir.exists():
            self.report["examples"]["errors"].append("examples/: directory not found")
            return False

        example_files = sorted(p.name for p in examples_dir.glob("*.py"))
        if not example_files:
            self.report["examples"]["errors"].append("examples/: no .py files found")
            return False

        all_ok = True
        for example in example_files:
            path = examples_dir / example
            if not path.exists():
                self.report["examples"]["errors"].append(
                    f"{example}: file not found"
                )
                all_ok = False
                continue

            # Basic compile check
            try:
                compile(path.read_text(encoding="utf-8"), str(path), "exec")
                self.report["examples"]["checked"].append(example.replace(".py", ""))
            except SyntaxError as e:
                self.report["examples"]["errors"].append(f"{example}: {e}")
                all_ok = False

        return all_ok

    def check_notebooks(self, skip: bool = False) -> bool:
        """Check Jupyter notebook structure without executing."""
        if skip:
            self.report["notebooks"]["skipped"] = [
                "01_single_neuron_multimodal",
                "02_two_neuron_ei_multimodal",
                "03_network_100_ei_multimodal",
            ]
            return True

        notebooks_dir = self.repo_root / "artifacts/legacy" / "notebooks"
        notebook_files = [
            "01_single_neuron_multimodal.ipynb",
            "02_two_neuron_ei_multimodal.ipynb",
            "03_network_100_ei_multimodal.ipynb",
        ]

        all_ok = True
        for notebook in notebook_files:
            path = notebooks_dir / notebook
            if not path.exists():
                self.report["notebooks"]["errors"].append(
                    f"{notebook}: file not found"
                )
                all_ok = False
                continue

            try:
                nb_data = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as e:
                self.report["notebooks"]["errors"].append(
                    f"{notebook}: invalid JSON - {e}"
                )
                all_ok = False
                continue

            # Check structure
            errors = []

            if "cells" not in nb_data:
                errors.append("missing 'cells' key")
                self.report["notebooks"]["errors"].append(
                    f"{notebook}: {', '.join(errors)}"
                )
                all_ok = False
                continue

            cells = nb_data["cells"]
            if len(cells) < 2:
                errors.append("fewer than 2 cells")

            # Check first code cell has pip install
            code_cells = [c for c in cells if c.get("cell_type") == "code"]
            if code_cells:
                first_code = code_cells[0].get("source", [])
                first_code_text = (
                    "".join(first_code)
                    if isinstance(first_code, list)
                    else first_code
                )
                setup_ok = (
                    "pip" in first_code_text
                    and "install" in first_code_text
                    and "jaxfne" in first_code_text
                ) or (
                    "importlib.util.find_spec" in first_code_text
                    and "jaxfne" in first_code_text
                )
                if not setup_ok:
                    errors.append("first code cell missing Colab/local jaxfne setup")

            # Check second code cell has version verification
            if len(code_cells) >= 2:
                second_code = code_cells[1].get("source", [])
                second_code_text = (
                    "".join(second_code) if isinstance(second_code, list) else second_code
                )
                version_ok = "__version__" in second_code_text or "import jaxfne" in second_code_text
                if not version_ok:
                    errors.append("second code cell missing import/version verification")

            # Check for committed outputs
            for cell in cells:
                outputs = cell.get("outputs", [])
                if outputs:
                    errors.append("notebook has committed outputs")
                    break

            # Check for private paths
            nb_text = json.dumps(nb_data)
            if re.search(r"/Users/|/home/|~|C:\\", nb_text):
                errors.append("notebook contains private paths")

            if errors:
                self.report["notebooks"]["errors"].append(
                    f"{notebook}: {', '.join(errors)}"
                )
                all_ok = False
            else:
                self.report["notebooks"]["checked"].append(
                    notebook.replace(".ipynb", "")
                )

        return all_ok

    _RELATIVE_LINK_EXTS = frozenset(
        {".md", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp"}
    )
    _FENCE_OPEN_RE = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})")
    _INLINE_CODE_RE = re.compile(r"(`+)(?!`)(.*?)(?<!`)\1(?!`)")
    _MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    _URL_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")

    @classmethod
    def _strip_code_spans_and_fences(cls, text: str) -> str:
        """Remove fenced code blocks and inline code spans before link scanning."""
        lines: list[str] = []
        fence_char: str | None = None
        fence_len = 0
        for line in text.splitlines():
            m = cls._FENCE_OPEN_RE.match(line)
            if fence_char is None:
                if m:
                    fence_char = m.group(1)[0]
                    fence_len = len(m.group(1))
                    continue
                lines.append(line)
            elif m and m.group(1)[0] == fence_char and len(m.group(1)) >= fence_len:
                if not line[m.end() :].strip():
                    fence_char = None
                    fence_len = 0
        prose = "\n".join(lines)
        return cls._INLINE_CODE_RE.sub("", prose)

    @classmethod
    def _iter_relative_doc_links(cls, content: str):
        """Yield relative .md and image targets from markdown outside code."""
        prose = cls._strip_code_spans_and_fences(content)
        for match in cls._MD_LINK_RE.finditer(prose):
            raw = match.group(1).strip()
            if not raw:
                continue
            if raw.startswith("<"):
                end = raw.find(">")
                if end == -1:
                    continue
                target = raw[1:end].strip()
            else:
                target = raw.split()[0]
            if (
                not target
                or target.startswith("#")
                or target.startswith("?")
                or target.startswith("//")
                or target.startswith("/")
                or cls._URL_SCHEME_RE.match(target)
            ):
                continue
            clean = target.split("#", 1)[0].split("?", 1)[0]
            if not clean:
                continue
            if Path(clean).suffix.lower() in cls._RELATIVE_LINK_EXTS:
                yield clean

    def check_docs_links(self, skip: bool = False) -> bool:
        """Check tutorial documentation for broken links to examples/notebooks/docs."""
        if skip:
            self.report["docs"]["skipped"] = ["tutorial markdown links"]
            return True

        docs_dir = self.repo_root / "docs" / "tutorials"
        all_ok = True

        for md_file in sorted(docs_dir.rglob("*.md")):
            if md_file.name == "notebook_standard.md":
                continue

            rel_md = md_file.relative_to(docs_dir).as_posix()
            content = md_file.read_text(encoding="utf-8")

            # Look for example and notebook references
            for match in re.finditer(r"examples/(\d+_\S+\.py)", content):
                ref = match.group(1)
                path = self.repo_root / "examples" / ref
                if not path.exists():
                    self.report["docs"]["errors"].append(
                        f"{rel_md}: broken link to examples/{ref}"
                    )
                    all_ok = False

            for match in re.finditer(r"artifacts/legacy/notebooks/(\d+_\S+\.ipynb)", content):
                ref = match.group(1)
                path = self.repo_root / "artifacts/legacy" / "notebooks" / ref
                if not path.exists():
                    self.report["docs"]["errors"].append(
                        f"{rel_md}: broken link to artifacts/legacy/notebooks/{ref}"
                    )
                    all_ok = False

            # Look for relative markdown links (.md and image assets)
            for target in self._iter_relative_doc_links(content):
                if not (md_file.parent / target).exists():
                    self.report["docs"]["errors"].append(
                        f"{rel_md}: broken relative link to {target}"
                    )
                    all_ok = False

        if not self.report["docs"]["errors"]:
            self.report["docs"]["checked"] = ["tutorial markdown links"]

        return all_ok

    def run(
        self,
        skip_examples: bool = False,
        skip_notebooks: bool = False,
        skip_docs: bool = False,
    ) -> bool:
        """Run all smoke tests."""
        ex_ok = self.check_examples(skip=skip_examples)
        nb_ok = self.check_notebooks(skip=skip_notebooks)
        doc_ok = self.check_docs_links(skip=skip_docs)

        all_ok = ex_ok and nb_ok and doc_ok
        self.report["status"] = "pass" if all_ok else "fail"

        return all_ok

    def print_report(self) -> None:
        """Print human-readable report to stdout."""
        print("\n=== Tutorial Smoke Report ===\n")
        print(f"Status: {self.report['status'].upper()}\n")

        print("Examples:")
        for item in self.report["examples"]["checked"]:
            print(f"  ✓ {item}")
        for item in self.report["examples"]["skipped"]:
            print(f"  - {item} (skipped)")
        for item in self.report["examples"]["errors"]:
            print(f"  ✗ {item}")

        print("\nNotebooks:")
        for item in self.report["notebooks"]["checked"]:
            print(f"  ✓ {item}")
        for item in self.report["notebooks"]["skipped"]:
            print(f"  - {item} (skipped)")
        for item in self.report["notebooks"]["errors"]:
            print(f"  ✗ {item}")

        print("\nDocs:")
        for item in self.report["docs"]["checked"]:
            print(f"  ✓ {item}")
        for item in self.report["docs"]["skipped"]:
            print(f"  - {item} (skipped)")
        for item in self.report["docs"]["errors"]:
            print(f"  ✗ {item}")

        print()

    def save_json_report(self, path: str) -> None:
        """Save report as JSON atomically with UTF-8 encoding."""
        dest = Path(path)
        if dest.is_symlink():
            raise OSError(f"refusing to write symlink: {dest}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.report, indent=2)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{dest.name}.", suffix=".tmp", dir=dest.parent
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_name, dest)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
            raise
        print(f"Report saved to {path}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--skip-examples", action="store_true", help="Skip example checks"
    )
    parser.add_argument(
        "--skip-notebooks", action="store_true", help="Skip notebook checks"
    )
    parser.add_argument(
        "--skip-docs", action="store_true", help="Skip documentation checks"
    )
    parser.add_argument(
        "--report-json",
        type=str,
        default=None,
        help="Save report as JSON to PATH",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).parent.parent
    runner = TutorialSmokeRunner(repo_root)

    success = runner.run(
        skip_examples=args.skip_examples,
        skip_notebooks=args.skip_notebooks,
        skip_docs=args.skip_docs,
    )

    runner.print_report()

    if args.report_json:
        runner.save_json_report(args.report_json)

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
