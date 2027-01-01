#!/usr/bin/env python3
"""
v0.2.20: Automated tutorial figure regeneration runner.

Executes all 4 core example scripts, validates outputs against contract,
and reports status. Supports explicit output root, smoke mode, and figure
generation control.

Usage:
    python scripts/run_all_tutorials.py --smoke --write-figures --out-root outputs/tutorials_v020
    python scripts/run_all_tutorials.py --out-root /tmp/test_tutorials

Exit codes:
    0: All tutorials completed successfully, all contracts validated
    1: Any tutorial failed, or contract validation failed
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse  # noqa: E402
import contextlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import pathlib  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402

import jaxfne as _J  # noqa: E402

_jaxfne_file = getattr(_J, "__file__", None)
if _jaxfne_file is None or "site-packages" in _jaxfne_file or "dist-packages" in _jaxfne_file:
    raise RuntimeError(
        f"P-025: jaxfne resolved outside repo / site-packages ({_jaxfne_file!r})"
    )

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "examples"))
from _tutorial_runtime import SMOKE_DIVISOR, SMOKE_MIN_MS  # noqa: E402


# Tutorial execution order and configurations
TUTORIALS = [
    {
        "name": "03_single_neuron_multimodal_probe",
        "script": "examples/03_single_neuron_multimodal_probe.py",
        "expected_output": "outputs/v023_single_neuron_multimodal",
        "expected_figures": ["figures/raster.png"],
    },
    {
        "name": "04_two_neuron_ei_multimodal",
        "script": "examples/04_two_neuron_ei_multimodal.py",
        "expected_output": "outputs/v029_two_neuron_ei_multimodal",
        "expected_figures": ["figures/raster.png"],
    },
    {
        "name": "05_network_100_ei_multimodal",
        "script": "examples/05_network_100_ei_multimodal.py",
        "expected_output": "outputs/v0210_network_100_ei_multimodal",
        "expected_figures": ["figures/raster.png"],
    },
    {
        "name": "02_spectrolaminar_oddball_scaffold",
        "script": "examples/02_spectrolaminar_oddball_scaffold.py",
        "expected_output": "outputs/v020_spectrolaminar_public_path",
        "expected_figures": ["figures/spectrolaminar_profile.png"],
    },
]

# Contract files required in each tutorial output
CONTRACT_FILES = [
    "manifest.json",
    "probe_report.json",
    "metrics.json",
    "validation_report.json",
    "asset_hashes.json",
]


def _reject_non_finite_constant(token: str):
    raise ValueError(f"non-finite JSON constant: {token!r}")


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    obj: dict = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def _load_json_strict(path: pathlib.Path) -> object:
    return json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=_reject_non_finite_constant,
        object_pairs_hook=_reject_duplicate_keys,
    )


def _atomic_write_text(path: pathlib.Path, payload: str) -> None:
    if path.is_symlink():
        raise OSError(f"refusing to write symlink: {path}")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


def validate_tutorial_output(tutorial_dir: pathlib.Path, tutorial_name: str,
                             expect_figures: bool = True) -> dict:
    """
    Validate tutorial output directory against contract.

    Returns dict with validation results.
    Raises ValueError if contract is violated.
    """
    results = {
        "name": tutorial_name,
        "path": str(tutorial_dir),
        "status": "valid",
        "files_found": [],
        "files_missing": [],
        "figures_found": [],
        "figures_missing": [],
        "status_checks": {},
        "errors": [],
    }

    if not tutorial_dir.exists():
        raise ValueError(f"Tutorial output directory does not exist: {tutorial_dir}")

    # Check contract files
    for contract_file in CONTRACT_FILES:
        file_path = tutorial_dir / contract_file
        if file_path.exists():
            results["files_found"].append(contract_file)
        else:
            results["files_missing"].append(contract_file)
            results["errors"].append(f"Missing contract file: {contract_file}")

    if results["files_missing"]:
        raise ValueError(f"Contract violation in {tutorial_name}: missing files {results['files_missing']}")

    # Check figures directory and figures
    figures_dir = tutorial_dir / "figures"
    if not figures_dir.exists():
        raise ValueError(f"Tutorial output missing figures/ directory: {tutorial_dir}")

    # With --no-write-figures the absent PNG is the requested outcome, not a
    # contract violation. Everything else is still checked.
    expected_figures = next(
        t["expected_figures"] for t in TUTORIALS if t["name"] == tutorial_name
    ) if expect_figures else []
    results["figures_expected"] = bool(expect_figures)

    for figure in expected_figures:
        fig_path = figures_dir / pathlib.Path(figure).name
        if fig_path.exists():
            size = fig_path.stat().st_size
            if size == 0:
                raise ValueError(f"Figure exists but is zero-size: {fig_path}")
            results["figures_found"].append(figure)
        else:
            results["figures_missing"].append(figure)
            results["errors"].append(f"Missing figure: {figure}")

    if results["figures_missing"]:
        raise ValueError(f"Contract violation in {tutorial_name}: missing figures {results['figures_missing']}")

    # Parse and validate JSON contract files
    for contract_file in ["manifest.json", "validation_report.json"]:
        try:
            json_path = tutorial_dir / contract_file
            data = _load_json_strict(json_path)
            if not isinstance(data, dict):
                raise ValueError(f"JSON root must be an object: {contract_file}")

            # Validate status checks; the legacy name is read only from receipts that predate claim_level
            claim_key = "claim_level" if "claim_level" in data else "model_status"
            if claim_key in data:
                results["status_checks"][claim_key] = data[claim_key]
                if data[claim_key] != "computational_scaffold":
                    raise ValueError(
                        f"Invalid {claim_key}: {data[claim_key]} "
                        f"(expected: computational_scaffold)"
                    )

            if "amplitude_status" in data:
                results["status_checks"]["amplitude_status"] = data[
                    "amplitude_status"
                ]
                if data["amplitude_status"] is not False:
                    raise ValueError(
                        f"amplitude_status must be False, got {data['amplitude_status']}"
                    )

            field_key = "field_claim_level" if "field_claim_level" in data else "field_model_status"
            if field_key in data:
                results["status_checks"][field_key] = data[field_key]
                if data[field_key] != "proxy_readout":
                    raise ValueError(
                        f"Invalid {field_key}: {data[field_key]} "
                        f"(expected: proxy_readout)"
                    )

        except (OSError, UnicodeDecodeError, ValueError) as e:
            raise ValueError(f"Invalid JSON in {contract_file}: {e}") from e

    # Validate asset hashes structure
    try:
        asset_hashes_path = tutorial_dir / "asset_hashes.json"
        asset_hashes = _load_json_strict(asset_hashes_path)
        if not isinstance(asset_hashes, dict):
            raise ValueError("asset_hashes.json root must be an object")

        # Verify figure hashes are present
        for figure in expected_figures:
            fig_name = pathlib.Path(figure).name
            # Handle both string hash and dict {sha256, bytes} formats
            if fig_name not in asset_hashes and f"figures/{fig_name}" not in asset_hashes:
                raise ValueError(f"Figure hash missing from asset_hashes.json: {figure}")

    except (OSError, UnicodeDecodeError, ValueError) as e:
        raise ValueError(f"Invalid JSON in asset_hashes.json: {e}") from e

    return results


def _generate_plotly_html(
    tutorial_dir: pathlib.Path,
    tutorial_name: str,
) -> dict:
    """
    Generate interactive Plotly HTML from source_data.json in tutorial output directory.

    Returns dict with HTML artifact info (path, size, hash).
    Returns empty dict if Plotly unavailable or source_data missing.
    """
    result = {
        "html_path": None,
        "html_size": 0,
        "html_sha256": None,
        "status": "skipped",
        "reason": None,
    }

    # Check if source_data.json exists
    source_data_path = tutorial_dir / "figures" / "source_data.json"
    if not source_data_path.exists():
        result["reason"] = "source_data.json not found"
        return result

    try:
        import hashlib

        # Load source data
        source_data = _load_json_strict(source_data_path)
        if not isinstance(source_data, dict):
            result["reason"] = "source_data.json root must be an object"
            result["status"] = "error"
            return result

        # Try to import Plotly (jaxfne.vis script_reports helpers require it)
        try:
            import plotly.io as pio
        except ImportError:
            result["reason"] = "Plotly not installed (optional dependency)"
            return result

        import jaxfne as jtfne

        # Generate HTML based on source data kind
        html_figure = None
        figures_dir = tutorial_dir / "figures"

        if source_data.get("source_data_kind") == "spike_events":
            # Spike raster: scatter plot of time vs unit_id
            time_ms = source_data.get("time_ms", [])
            unit_id = source_data.get("unit_id", [])

            html_figure = jtfne.vis.spike_raster_plotly(
                time_ms, unit_id,
                title=f"Spike Raster: {source_data.get('tutorial_id', 'unknown')}",
            )
            html_filename = "raster.html"

        elif source_data.get("source_data_kind") == "spectrolaminar_profile":
            # Spectrolaminar profile: grouped bars for alpha/beta and gamma
            layers = source_data.get("layers_or_depths", [])
            alpha_profile = source_data.get("alpha_beta_profile", [])
            gamma_profile = source_data.get("gamma_profile", [])

            html_figure = jtfne.vis.spectrolaminar_profile_bars_plotly(
                layers, alpha_profile, gamma_profile,
                title=f"Spectrolaminar Profile: {source_data.get('tutorial_id', 'unknown')}",
            )
            html_filename = "spectrolaminar_profile.html"

        else:
            result["reason"] = f"Unknown source_data_kind: {source_data.get('source_data_kind')}"
            return result

        if html_figure is None:
            result["reason"] = "Failed to generate Plotly figure"
            return result

        # Write HTML file
        html_path = figures_dir / html_filename
        html_str = pio.to_html(html_figure, include_plotlyjs='cdn')
        html_path.write_text(html_str)

        # Compute hash
        html_sha256 = hashlib.sha256(html_path.read_bytes()).hexdigest()

        result["html_path"] = str(html_path)
        result["html_size"] = html_path.stat().st_size
        result["html_sha256"] = html_sha256
        result["status"] = "success"
        return result

    except Exception as e:
        result["reason"] = f"Exception: {str(e)}"
        result["status"] = "error"
        return result


def run_tutorial(
    tutorial: dict,
    out_root: pathlib.Path,
    write_figures: bool,
    write_interactive: bool = False,
    smoke: bool = False,
) -> dict:
    """
    Execute a single tutorial script and validate output.

    Returns dict with execution and validation results.
    Raises ValueError if execution or validation fails.
    """
    import os

    result = {
        "name": tutorial["name"],
        "script": tutorial["script"],
        "exit_code": None,
        "validation": {},
        "interactive": {},
        "error": None,
    }

    # Execute the tutorial script
    cmd = [sys.executable, tutorial["script"]]

    # Set up environment with PYTHONPATH for jaxfne import. The root is derived
    # from this file, not hardcoded: it was previously a literal path under one
    # developer's home directory, so the runner could not execute anywhere else.
    env = os.environ.copy()
    jaxfne_root = str(REPO_ROOT)
    env["PYTHONPATH"] = os.pathsep.join(
        [jaxfne_root] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    # The three knobs the examples read. Without these the flags were parsed and
    # discarded -- accepted configuration that nothing consumed.
    env["JAXFNE_TUTORIAL_OUT_ROOT"] = str(out_root)
    env["JAXFNE_TUTORIAL_SMOKE"] = "1" if smoke else "0"
    env["JAXFNE_TUTORIAL_WRITE_FIGURES"] = "1" if write_figures else "0"
    # The examples print check marks. On a cp1252 console that raises
    # UnicodeEncodeError *after* all the work is done, so the tutorial fails on
    # its last line and the run reports 0/4.
    env.setdefault("PYTHONIOENCODING", "utf-8")

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=jaxfne_root,
            timeout=120,  # 2 minute timeout per tutorial
            env=env,
        )
        result["exit_code"] = proc.returncode

        if proc.returncode != 0:
            raise ValueError(
                f"Tutorial script exited with code {proc.returncode}: {tutorial['script']}\n"
                f"stdout: {proc.stdout[-500:]}\nstderr: {proc.stderr[-500:]}"
            )

    except subprocess.TimeoutExpired:
        raise ValueError(f"Tutorial script timed out: {tutorial['script']}")
    except Exception as e:
        raise ValueError(f"Failed to run tutorial script {tutorial['script']}: {e}")

    # Validate output
    tutorial_output_dir = (REPO_ROOT / out_root / pathlib.Path(tutorial["expected_output"]).name)

    try:
        validation = validate_tutorial_output(
            tutorial_output_dir, tutorial["name"], expect_figures=write_figures)
        result["validation"] = validation
    except ValueError as e:
        raise ValueError(f"Tutorial validation failed: {e}")

    # Generate interactive HTML if requested
    if write_interactive:
        interactive_result = _generate_plotly_html(tutorial_output_dir, tutorial["name"])
        result["interactive"] = interactive_result

        # If HTML was generated successfully, update asset_hashes.json
        if interactive_result["status"] == "success" and interactive_result["html_sha256"]:
            asset_hashes_path = tutorial_output_dir / "asset_hashes.json"
            if asset_hashes_path.exists():
                try:
                    asset_hashes = _load_json_strict(asset_hashes_path)
                    if not isinstance(asset_hashes, dict):
                        raise ValueError("asset_hashes.json root must be an object")

                    # Add HTML hash
                    html_filename = pathlib.Path(interactive_result["html_path"]).name
                    asset_hashes[f"figures/{html_filename}"] = interactive_result["html_sha256"]

                    # Write back atomically
                    payload = json.dumps(asset_hashes, indent=2, allow_nan=False) + "\n"
                    _atomic_write_text(asset_hashes_path, payload)

                except (OSError, UnicodeDecodeError, ValueError, TypeError) as e:
                    raise ValueError(f"Failed to update asset_hashes.json: {e}") from e

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Run all core tutorial examples and validate outputs."
    )
    parser.add_argument(
        "--out-root",
        type=str,
        default="artifacts/_temp/outputs/",
        help="Output root directory; each tutorial writes to <out-root>/<name>",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=(f"Smoke mode: divide each tutorial's simulated duration by "
              f"{SMOKE_DIVISOR} (floor {SMOKE_MIN_MS:g} ms)"),
    )
    parser.add_argument(
        # BooleanOptionalAction, not store_true: with `default=True` a store_true
        # flag can never be false, so `--write-figures` could not change anything
        # and there was no way to turn figures off at all.
        "--write-figures",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Generate figures (use --no-write-figures to skip; default: True)",
    )
    parser.add_argument(
        "--write-interactive",
        action="store_true",
        default=False,
        help="Generate interactive Plotly HTML from source data (default: False, requires matplotlib optional deps)",
    )

    args = parser.parse_args()

    out_root = pathlib.Path(args.out_root)

    # Run all tutorials and collect results
    all_results = {
        "status": "ok",
        "tutorials": [],
        "errors": [],
    }

    for tutorial in TUTORIALS:
        try:
            result = run_tutorial(
                tutorial,
                out_root,
                args.write_figures,
                args.write_interactive,
                smoke=args.smoke,
            )
            all_results["tutorials"].append(result)
        except ValueError as e:
            all_results["errors"].append(str(e))
            all_results["status"] = "failed"
            print(f"[FAIL] {tutorial['name']}: {e}", file=sys.stderr)

    # Print summary
    print("\n=== Tutorial Run Summary ===")
    print(f"Status: {all_results['status']}")
    print(f"Tutorials completed: {len([t for t in all_results['tutorials'] if t['exit_code'] == 0])}/{len(TUTORIALS)}")

    for result in all_results["tutorials"]:
        status_str = "PASS" if result["exit_code"] == 0 else "FAIL"
        print(f"{status_str} {result['name']}: exit_code={result['exit_code']}")

    if all_results["errors"]:
        print("\nErrors:")
        for error in all_results["errors"]:
            print(f"  - {error}")

    # Print JSON report
    print("\n=== JSON Report ===")
    print(json.dumps(all_results, indent=2, allow_nan=False))

    # Return appropriate exit code
    if all_results["status"] == "failed":
        sys.exit(1)
    else:
        print("\n[OK] All tutorials completed and validated successfully.")
        sys.exit(0)


if __name__ == "__main__":
    main()
