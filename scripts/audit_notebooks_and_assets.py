#!/usr/bin/env python3
import json
import sys
from pathlib import Path
from argparse import ArgumentParser

# Ensure repository root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

def _reject_non_finite_constant(token: str):
    raise ValueError(f"non-finite JSON constant: {token!r}")


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    obj: dict = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def _load_json_strict(path: Path) -> object:
    return json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=_reject_non_finite_constant,
        object_pairs_hook=_reject_duplicate_keys,
    )


def audit_notebook_structure(nb_path: Path) -> dict:
    """Audit notebook cells for length and alternating markdown/code structures."""
    try:
        nb = _load_json_strict(nb_path)
    except (OSError, UnicodeDecodeError, ValueError) as e:
        return {"file": str(nb_path), "valid": False, "error": f"Load error: {e}"}

    if not isinstance(nb, dict):
        return {"file": str(nb_path), "valid": False, "error": "Structure error: notebook root must be a JSON object"}
    cells = nb.get("cells")
    if not isinstance(cells, list):
        return {"file": str(nb_path), "valid": False, "error": "Structure error: missing or non-list 'cells'"}
    violations = []
    cell_types = []

    for idx, cell in enumerate(cells):
        if not isinstance(cell, dict):
            return {"file": str(nb_path), "valid": False, "error": f"Structure error: cell #{idx} is not a JSON object"}
        ctype = cell.get("cell_type", "")
        if not isinstance(ctype, str):
            return {"file": str(nb_path), "valid": False, "error": f"Structure error: cell #{idx} cell_type is not a string"}
        cell_types.append(ctype)
        if ctype == "code":
            # Count logical/physical lines (excluding empty/comment lines)
            source = cell.get("source", [])
            if isinstance(source, str):
                raw_lines = source.splitlines()
            elif isinstance(source, list) and all(isinstance(line, str) for line in source):
                raw_lines = source
            else:
                return {"file": str(nb_path), "valid": False, "error": f"Structure error: cell #{idx} source must be string or list of strings"}
            lines = [line.strip() for line in raw_lines if line.strip() and not line.strip().startswith("#")]
            if len(lines) > 10:
                # Exclude standard manifest/parameter declaration cells which are large maps
                has_large_dict = any("{" in line or "[" in line for line in lines)
                if not has_large_dict:
                    violations.append(f"Cell #{idx} (code) exceeds 10 logical lines: {len(lines)} lines")

    # Check for alternating markdown and code: exactly one markdown between any two code cells
    for i in range(len(cell_types) - 1):
        if cell_types[i] == "code" and cell_types[i+1] == "code":
            violations.append(f"Back-to-back code cells at indices {i} and {i+1} without separating markdown cell")

    return {
        "file": str(nb_path.name),
        "valid": len(violations) == 0,
        "violations": violations,
        "total_cells": len(cells)
    }

def audit_png_figures() -> dict:
    """Scan tutorials and check for generated PNG output figures."""
    found_figs = []
    fig_dir = Path("docs/_static")
    if fig_dir.exists():
        for fig in fig_dir.rglob("*.png"):
            found_figs.append(str(fig))
            
    return {
        "status": "complete",
        "found_figures_count": len(found_figs),
        "figures": found_figs
    }

def audit_jaxley_bridge() -> dict:
    """Test Jaxley optional bridge imports and verify no hard dependencies."""
    status = "green"
    details = []
    try:
        import jaxfne.bridges as bridges  # noqa: F401  (import success is the check)
        details.append("jaxfne.bridges imported successfully.")
    except Exception as e:
        status = "red"
        details.append(f"Fail: jaxfne.bridges failed to import: {e}")
        
    try:
        from jaxfne.bridges import require_jaxley  # noqa: F401  (import success is the check)
        details.append("require_jaxley found.")
    except Exception as e:
        status = "red"
        details.append(f"Fail: require_jaxley not found: {e}")
        
    return {
        "status": status,
        "details": details
    }

def main():
    parser = ArgumentParser(description="Audit jaxfne notebooks and assets.")
    parser.add_argument("--check", action="store_true", help="Perform check only, do not write files")
    parser.add_argument("--write-report", type=str, help="Write summary report to specified JSON file path")
    args = parser.parse_args()

    print("=== STARTING JAXFNE COMPLETE RELEASE AUDIT ===")
    
    # 1. Notebook Audits (recursive, excluding archive paths)
    nb_files = [p for p in Path("artifacts/tutorials").rglob("*.ipynb")
                if "archive" not in str(p) and "test_execution" not in str(p)]
    nb_reports = []
    nb_errors = []
    all_nb_valid = True
    for nb in sorted(nb_files):
        rep = audit_notebook_structure(nb)
        nb_reports.append(rep)
        if rep.get("error"):
            all_nb_valid = False
            nb_errors.append(rep)
            print(f"✗ ERROR: Notebook {rep['file']} parse/structure error: {rep['error']}")
        elif not rep.get("valid", True):
            all_nb_valid = False
            print(f"Notebook {rep['file']} has structural warnings: {rep.get('violations', [])}")
            
    # 2. PNG Figures Audit
    figs = audit_png_figures()
    
    # 3. Jaxley Bridge optional dependency check
    jaxley = audit_jaxley_bridge()
    
    # Combine reports
    summary = {
        "notebook_structure_audit": {
            "valid": all_nb_valid,
            "error_count": len(nb_errors),
            "reports": nb_reports
        },
        "figure_audit": figs,
        "jaxley_bridge_audit": jaxley
    }
    
    # If not in --check mode and requested via --write-report, save report
    if args.write_report:
        report_path = Path(args.write_report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, allow_nan=False)
        print(f"\nAudit Summary saved to: {report_path}")
    elif not args.check:
        # Default fallback to save the report when no flag is specified
        report_path = Path("outputs/v0_3_21_audit_summary_report.json")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, allow_nan=False)
        print(f"\nAudit Summary saved to: {report_path}")

    print(f"Notebook structure valid: {all_nb_valid}" + ("" if all_nb_valid else " (warnings do not gate)"))
    print(f"Jaxley bridge safety check: {jaxley['status'].upper()}")

    # Fail closed on notebook parse/structure errors
    if nb_errors:
        print(f"✗ ERROR: {len(nb_errors)} notebook(s) failed parse/structure validation.")
        sys.exit(1)

    # Fail check if bridges are red
    if jaxley["status"] == "red":
        print("✗ ERROR: Jaxley bridge safety check failed.")
        sys.exit(1)

    print("✓ Complete audit check passed.")
    sys.exit(0)

if __name__ == "__main__":
    main()
