#!/usr/bin/env python3
"""
v0.2.20: Independent tutorial output validator.

Validates an existing tutorial output tree against v0.2.19 contract.
Can be run independently of tutorial execution (no re-running required).

Usage:
    python scripts/validate_tutorial_outputs.py outputs/tutorials_v020

Exit codes:
    0: All tutorials validated successfully
    1: Any contract violation detected
"""

import argparse
import hashlib
import json
import math
import pathlib
import sys


# Tutorial output directories and expected figures
TUTORIAL_OUTPUTS = {
    "v023_single_neuron_multimodal": {
        "name": "03_single_neuron_multimodal_probe",
        "expected_figures": ["raster.png"],
    },
    "v029_two_neuron_ei_multimodal": {
        "name": "04_two_neuron_ei_multimodal",
        "expected_figures": ["raster.png"],
    },
    "v0210_network_100_ei_multimodal": {
        "name": "05_network_100_ei_multimodal",
        "expected_figures": ["raster.png"],
    },
    "v020_spectrolaminar_public_path": {
        "name": "02_spectrolaminar_oddball_scaffold",
        "expected_figures": ["spectrolaminar_profile.png"],
    },
}

# Contract files required in each output
CONTRACT_FILES = [
    "manifest.json",
    "probe_report.json",
    "metrics.json",
    "validation_report.json",
    "asset_hashes.json",
]


def compute_sha256(file_path: pathlib.Path) -> str:
    """Compute SHA256 hash of a file."""
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    obj: dict = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"Non-standard JSON constant not allowed: {token}")


def _load_json_dict(path: pathlib.Path, label: str) -> dict:
    json_str = path.read_text(encoding="utf-8")
    try:
        data = json.loads(
            json_str,
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_reject_json_constant,
        )
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in {label}: {e}") from e
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {label}, got {type(data).__name__}")
    return data


def _require_contained_dir(path: pathlib.Path, root: pathlib.Path, label: str) -> pathlib.Path:
    resolved_root = root.resolve()
    resolved = path.resolve()
    if not resolved.is_relative_to(resolved_root):
        raise ValueError(f"{label} escapes root {resolved_root}: {path}")
    if not resolved.is_dir():
        raise ValueError(f"{label} does not exist or is not a directory: {path}")
    return resolved


def _require_contained_file(path: pathlib.Path, root: pathlib.Path, label: str) -> pathlib.Path:
    resolved_root = root.resolve()
    resolved = path.resolve()
    if not resolved.is_relative_to(resolved_root):
        raise ValueError(f"{label} escapes output directory {resolved_root}: {path}")
    if not resolved.is_file():
        raise ValueError(f"Missing or non-file {label}: {path}")
    return resolved


def _is_finite_real(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError):
        return False


def _check_amplitude_flags(data: dict, label: str, *, require_present: bool, status_checks: dict | None = None) -> None:
    has_cal = "physical_amplitude_calibrated" in data
    has_legacy = "amplitude_status" in data
    if require_present and not has_cal and not has_legacy:
        raise ValueError(
            f"{label} must declare physical_amplitude_calibrated=False or legacy amplitude_status=False"
        )
    if has_cal:
        if status_checks is not None:
            status_checks["physical_amplitude_calibrated"] = data["physical_amplitude_calibrated"]
        if data["physical_amplitude_calibrated"] is not False:
            raise ValueError(
                f"physical_amplitude_calibrated in {label} must be False, got {data['physical_amplitude_calibrated']!r}"
            )
    if has_legacy:
        if status_checks is not None:
            status_checks["amplitude_status"] = data["amplitude_status"]
        if data["amplitude_status"] is not False:
            raise ValueError(
                f"amplitude_status in {label} must be False, got {data['amplitude_status']!r}"
            )


def validate_tutorial_output(
    output_dir: pathlib.Path,
    tutorial_key: str,
    tutorial_info: dict,
    require_interactive: bool = False,
    output_root: pathlib.Path | None = None,
) -> dict:
    """
    Validate a single tutorial output directory.

    Returns validation result dict.
    Raises ValueError on contract violation.
    """
    result = {
        "tutorial_key": tutorial_key,
        "tutorial_name": tutorial_info["name"],
        "path": str(output_dir),
        "contract_files": {},
        "source_data": {},
        "figures": {},
        "interactive": {},
        "status_checks": {},
        "metrics": {},
        "probe_report": {},
        "status": "valid",
        "errors": [],
    }

    containment_root = output_root if output_root is not None else output_dir
    _require_contained_dir(output_dir, containment_root, "Output directory")

    # === Contract file validation ===
    for contract_file in CONTRACT_FILES:
        file_path = output_dir / contract_file
        result["contract_files"][contract_file] = {"exists": False, "valid": False}

        try:
            _require_contained_file(file_path, output_dir, contract_file)
        except ValueError as e:
            result["errors"].append(str(e))
            raise

        result["contract_files"][contract_file]["exists"] = True

        # Validate JSON structure
        data = _load_json_dict(file_path, contract_file)
        result["contract_files"][contract_file]["valid"] = True

        # Extract status checks from manifest and validation_report
        if contract_file == "manifest.json":
            # the legacy name is read only from receipts that predate claim_level
            claim_key = "claim_level" if "claim_level" in data else "model_status"
            if claim_key in data:
                result["status_checks"][claim_key] = data[claim_key]
                if data[claim_key] != "computational_scaffold":
                    raise ValueError(
                        f"Invalid {claim_key} in manifest.json: {data[claim_key]} "
                        f"(expected: computational_scaffold)"
                    )

            _check_amplitude_flags(
                data, "manifest.json", require_present=False, status_checks=result["status_checks"]
            )

            field_key = "field_claim_level" if "field_claim_level" in data else "field_model_status"
            if field_key in data:
                result["status_checks"][field_key] = data[field_key]
                if data[field_key] != "proxy_readout":
                    raise ValueError(
                        f"Invalid {field_key} in manifest: {data[field_key]} "
                        f"(expected: proxy_readout)"
                    )

        if contract_file == "validation_report.json":
            claim_key = "claim_level" if "claim_level" in data else "model_status"
            if claim_key in data:
                if data[claim_key] != "computational_scaffold":
                    raise ValueError(
                        f"Invalid {claim_key} in validation_report.json: {data[claim_key]}"
                    )
            _check_amplitude_flags(data, "validation_report.json", require_present=False)

        # Extract metrics
        if contract_file == "metrics.json":
            for key, value in data.items():
                if isinstance(value, bool):
                    continue
                if isinstance(value, (int, float)):
                    if not _is_finite_real(value):
                        raise ValueError(f"Metric value is not finite: {key}={value}")
                    result["metrics"][key] = value

        # Extract probe report operators
        if contract_file == "probe_report.json":
            expected_operators = ["spk", "vm", "source", "lfp_proxy", "csd_proxy", "eeg_proxy", "meg_proxy", "emm_proxy"]
            for op_name in expected_operators:
                if op_name in data:
                    result["probe_report"][op_name] = {
                        "present": True,
                        "has_operator_status": isinstance(data[op_name], dict) and "operator_status" in data[op_name],
                    }

    # === Source data validation ===
    figures_dir = _require_contained_dir(output_dir / "figures", output_dir, "figures/ directory")
    source_data_path = _require_contained_file(
        figures_dir / "source_data.json", output_dir, "figures/source_data.json"
    )
    source_data = _load_json_dict(source_data_path, "source_data.json")

    # Validate status checks in source data
    source_claim = source_data.get("claim_level", source_data.get("model_status"))
    if source_claim != "computational_scaffold":
        raise ValueError(f"source_data.json claim_level must be computational_scaffold, got {source_claim}")
    _check_amplitude_flags(source_data, "source_data.json", require_present=True)

    # Validate source data kind and arrays
    source_data_kind = source_data.get("source_data_kind")
    if source_data_kind == "spike_events":
        time_ms = source_data.get("time_ms", [])
        unit_id = source_data.get("unit_id", [])
        if not isinstance(time_ms, list) or not isinstance(unit_id, list):
            raise ValueError("source_data.json spike_events: time_ms and unit_id must be lists")
        if len(time_ms) == 0 or len(unit_id) == 0:
            raise ValueError("source_data.json spike_events: arrays must be non-empty")
        if len(time_ms) != len(unit_id):
            raise ValueError(f"source_data.json spike_events: time_ms and unit_id length mismatch ({len(time_ms)} vs {len(unit_id)})")
        # Verify finite non-bool numeric values
        if not all(_is_finite_real(t) for t in time_ms):
            raise ValueError("source_data.json spike_events: time_ms contains non-finite values")
        if not all(_is_finite_real(u) for u in unit_id):
            raise ValueError("source_data.json spike_events: unit_id contains non-numeric or non-finite values")
        result["source_data"] = {
            "kind": "spike_events",
            "event_count": len(time_ms),
            "unique_units": len(set(int(u) for u in unit_id)),
        }
    elif source_data_kind == "spectrolaminar_profile":
        alpha_beta = source_data.get("alpha_beta_profile", [])
        gamma = source_data.get("gamma_profile", [])
        layers = source_data.get("layers_or_depths", [])
        if not all(isinstance(p, list) for p in [alpha_beta, gamma, layers]):
            raise ValueError("source_data.json spectrolaminar_profile: profiles must be lists")
        if len(alpha_beta) == 0 or len(gamma) == 0 or len(layers) == 0:
            raise ValueError("source_data.json spectrolaminar_profile: arrays must be non-empty")
        if not (len(alpha_beta) == len(gamma) == len(layers)):
            raise ValueError("source_data.json spectrolaminar_profile: profile length mismatch")
        # Verify finite non-bool numeric values
        if not all(_is_finite_real(v) for v in alpha_beta + gamma):
            raise ValueError("source_data.json spectrolaminar_profile: non-finite values")
        result["source_data"] = {
            "kind": "spectrolaminar_profile",
            "profile_length": len(alpha_beta),
            "alpha_dynamic_range": float(max(alpha_beta)) - float(min(alpha_beta)) if alpha_beta else 0,
            "gamma_dynamic_range": float(max(gamma)) - float(min(gamma)) if gamma else 0,
        }

    # === Figure validation ===
    asset_hashes_path = _require_contained_file(
        output_dir / "asset_hashes.json", output_dir, "asset_hashes.json"
    )
    asset_hashes = _load_json_dict(asset_hashes_path, "asset_hashes.json")

    # Validate each expected figure
    for figure_name in tutorial_info["expected_figures"]:
        figure_path = figures_dir / figure_name
        result["figures"][figure_name] = {
            "exists": False,
            "size": 0,
            "hash_recorded": None,
            "hash_computed": None,
            "hash_match": False,
        }

        _require_contained_file(figure_path, output_dir, f"figure {figure_name}")

        result["figures"][figure_name]["exists"] = True

        # Check file size
        file_size = figure_path.stat().st_size
        result["figures"][figure_name]["size"] = file_size

        if file_size == 0:
            raise ValueError(f"Figure is zero-size: {figure_path}")

        # Compute and compare hash
        computed_hash = compute_sha256(figure_path)
        result["figures"][figure_name]["hash_computed"] = computed_hash

        # Find recorded hash in asset_hashes.json
        # Handle both string hash and dict {sha256, bytes} formats
        recorded_hash = None
        for hash_key in [figure_name, f"figures/{figure_name}"]:
            if hash_key in asset_hashes:
                hash_entry = asset_hashes[hash_key]
                if isinstance(hash_entry, str):
                    recorded_hash = hash_entry
                elif isinstance(hash_entry, dict) and "sha256" in hash_entry:
                    recorded_hash = hash_entry["sha256"]
                break

        if recorded_hash is None:
            raise ValueError(f"Figure hash missing from asset_hashes.json: {figure_name}")

        result["figures"][figure_name]["hash_recorded"] = recorded_hash

        # Compare hashes
        if computed_hash != recorded_hash:
            raise ValueError(
                f"Figure hash mismatch for {figure_name}: "
                f"computed={computed_hash} vs recorded={recorded_hash}"
            )

        result["figures"][figure_name]["hash_match"] = True

    # === Interactive artifact validation (if required) ===
    if require_interactive:
        # Determine expected HTML filename based on tutorial
        html_filename = None
        if "spike_events" in str(result):  # Spike raster tutorials
            html_filename = "raster.html"
        else:
            # Could be spectrolaminar profile or other
            potential_html_files = list(figures_dir.glob("*.html")) if figures_dir.exists() else []
            if potential_html_files:
                html_filename = potential_html_files[0].name
            else:
                # Try to infer from tutorial name
                if "spectrolaminar" in tutorial_info.get("name", "").lower():
                    html_filename = "spectrolaminar_profile.html"
                else:
                    html_filename = "raster.html"

        if html_filename:
            html_path = figures_dir / html_filename
            result["interactive"]["expected_html"] = html_filename

            _require_contained_file(html_path, output_dir, f"Interactive HTML {html_filename}")

            result["interactive"]["exists"] = True

            # Check file size
            html_size = html_path.stat().st_size
            result["interactive"]["size"] = html_size

            if html_size == 0:
                raise ValueError(f"Interactive HTML is zero-size: {html_filename}")

            # Compute and compare hash
            computed_hash = compute_sha256(html_path)
            result["interactive"]["hash_computed"] = computed_hash

            # Find recorded hash in asset_hashes.json
            recorded_hash = None
            for hash_key in [html_filename, f"figures/{html_filename}"]:
                if hash_key in asset_hashes:
                    hash_entry = asset_hashes[hash_key]
                    if isinstance(hash_entry, str):
                        recorded_hash = hash_entry
                    elif isinstance(hash_entry, dict) and "sha256" in hash_entry:
                        recorded_hash = hash_entry["sha256"]
                    break

            if recorded_hash is None:
                raise ValueError(f"Interactive HTML hash missing from asset_hashes.json: {html_filename}")

            result["interactive"]["hash_recorded"] = recorded_hash

            # Compare hashes
            if computed_hash != recorded_hash:
                raise ValueError(
                    f"Interactive HTML hash mismatch for {html_filename}: "
                    f"computed={computed_hash} vs recorded={recorded_hash}"
                )

            result["interactive"]["hash_match"] = True

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Validate an existing tutorial output tree against v0.2.19 contract."
    )
    parser.add_argument(
        "output_root",
        type=str,
        help="Root directory containing tutorial outputs (e.g., outputs/tutorials_v020)",
    )
    parser.add_argument(
        "--require-interactive",
        action="store_true",
        default=False,
        help="Require and validate interactive HTML artifacts (default: False)",
    )

    args = parser.parse_args()
    output_root = pathlib.Path(args.output_root)

    # Validate all tutorial outputs
    all_results = {
        "status": "valid",
        "output_root": str(output_root),
        "tutorials": [],
        "errors": [],
    }

    for tutorial_key, tutorial_info in TUTORIAL_OUTPUTS.items():
        tutorial_output_dir = output_root / tutorial_key
        try:
            result = validate_tutorial_output(
                tutorial_output_dir,
                tutorial_key,
                tutorial_info,
                require_interactive=args.require_interactive,
                output_root=output_root,
            )
            all_results["tutorials"].append(result)
        except ValueError as e:
            all_results["errors"].append(str(e))
            all_results["status"] = "invalid"
            print(f"❌ {tutorial_info['name']}: {e}", file=sys.stderr)

    # Print summary
    print("\n=== Tutorial Output Validation Summary ===")
    print(f"Output root: {output_root}")
    print(f"Status: {all_results['status']}")
    print(f"Tutorials validated: {len([t for t in all_results['tutorials']])}/{len(TUTORIAL_OUTPUTS)}")

    for result in all_results["tutorials"]:
        status_str = "✓" if result["status"] == "valid" else "✗"
        print(
            f"{status_str} {result['tutorial_name']}: "
            f"files={len(result['contract_files'])}, "
            f"figures={len(result['figures'])}"
        )

    if all_results["errors"]:
        print("\nValidation Errors:")
        for error in all_results["errors"]:
            print(f"  - {error}")

    # Print JSON report
    print("\n=== JSON Report ===")
    print(json.dumps(all_results, indent=2, allow_nan=False))

    # Return appropriate exit code
    if all_results["status"] == "invalid":
        sys.exit(1)
    else:
        print("\n✓ All tutorial outputs validated successfully.")
        sys.exit(0)


if __name__ == "__main__":
    main()
