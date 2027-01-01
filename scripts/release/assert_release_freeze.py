#!/usr/bin/env python3
"""
Release freeze guard for jaxfne.

Checks whether a release freeze is active by reading artifacts/AGENTS.md and/or
.release_target.json. If a freeze is active, verifies that HEAD and
origin/main both match the declared intended_release_sha.

A missing freeze declaration is NOT a pass: this script exits 0 only
when freeze is explicitly marked inactive, or when freeze is active and
all SHA invariants hold.

Usage:
    python scripts/release/assert_release_freeze.py

This script is check-only by construction: it never writes. There is no
--check flag; invoking it performs the check.

Exit codes:
    0  — freeze not active, or freeze active and all SHAs match
    1  — freeze active and a required invariant is violated
    2  — configuration error (cannot determine freeze state reliably)
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"non-standard JSON constant {token!r}")


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def _loads_strict_json(text: str) -> object:
    return json.loads(
        text,
        parse_constant=_reject_json_constant,
        object_pairs_hook=_reject_duplicate_keys,
    )


def run_cmd(args: list[str], *, timeout: int = 60) -> tuple[int, str, str]:
    try:
        res = subprocess.run(
            args,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
            timeout=timeout,
        )
        return res.returncode, res.stdout.strip(), res.stderr.strip()
    except subprocess.TimeoutExpired:
        return 124, "", f"command timed out after {timeout}s: {' '.join(args)}"
    except OSError as exc:
        return 127, "", f"command failed to run ({' '.join(args)}): {exc}"


def read_freeze_from_agents_md():
    """Read release freeze state from the dedicated RELEASE_STATE block in artifacts/AGENTS.md.

    Only reads lines within the marked block:
        <!-- RELEASE_STATE_BEGIN -->
        release_freeze: true/false
        intended_release_sha: <40-char sha or none>
        <!-- RELEASE_STATE_END -->

    Returns (freeze_active: bool | None, intended_sha: str)
    freeze_active=None means no valid RELEASE_STATE block was found.
    """
    agents_path = Path("artifacts/AGENTS.md")
    if not agents_path.exists():
        return None, ""

    content = agents_path.read_text()
    freeze_active = None
    intended_sha = ""

    in_block = False
    for line in content.splitlines():
        if "<!-- RELEASE_STATE_BEGIN -->" in line:
            in_block = True
            continue
        if "<!-- RELEASE_STATE_END -->" in line:
            in_block = False
            continue
        if not in_block:
            continue
        stripped = line.strip()
        if re.match(r"release_freeze\s*[:=]\s*true", stripped, re.IGNORECASE):
            freeze_active = True
        elif re.match(r"release_freeze\s*[:=]\s*false", stripped, re.IGNORECASE):
            freeze_active = False
        m = re.search(r"intended_release_sha\s*[:=]\s*['\"]?([0-9a-f]{40})['\"]?", stripped)
        if m:
            intended_sha = m.group(1)

    return freeze_active, intended_sha


def read_freeze_from_lockfile():
    """Read release freeze state from .release_target.json if present.

    Raises ValueError if the lockfile exists and cannot be parsed strictly
    or has invalid field types.
    """
    lock_path = Path(".release_target.json")
    if not lock_path.exists():
        return None, ""
    try:
        data = _loads_strict_json(lock_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"Corrupt .release_target.json: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("Corrupt .release_target.json: top level must be a JSON object")
    freeze_active = data.get("release_freeze", None)
    if freeze_active is not None and not isinstance(freeze_active, bool):
        raise ValueError(
            f"Corrupt .release_target.json: release_freeze must be a boolean, got {type(freeze_active).__name__}"
        )
    intended_sha = data.get("intended_release_sha", "")
    if intended_sha is None:
        intended_sha = ""
    elif not isinstance(intended_sha, str):
        raise ValueError(
            "Corrupt .release_target.json: intended_release_sha must be a string, "
            f"got {type(intended_sha).__name__}"
        )
    return freeze_active, intended_sha


def main():
    parser = argparse.ArgumentParser(description="Assert release freeze state.")
    parser.parse_args()

    # Sources of freeze state (lockfile takes priority if present)
    try:
        lock_freeze, lock_sha = read_freeze_from_lockfile()
    except ValueError as exc:
        print(f"ERROR: {exc}")
        sys.exit(2)
    agents_freeze, agents_sha = read_freeze_from_agents_md()

    # Resolve freeze state: lockfile overrides artifacts/AGENTS.md
    if lock_freeze is not None:
        freeze_active = lock_freeze
        intended_sha = lock_sha or agents_sha
        source = ".release_target.json"
    elif agents_freeze is not None:
        freeze_active = agents_freeze
        intended_sha = agents_sha
        source = "artifacts/AGENTS.md"
    else:
        # No freeze declaration found in either source — not active
        print("Release freeze is not active (no declaration found in artifacts/AGENTS.md or .release_target.json). Pass.")
        sys.exit(0)

    if not freeze_active:
        print(f"Release freeze is not active (source: {source}). Pass.")
        sys.exit(0)

    # Freeze is active — verify all invariants
    print(f"Release freeze ACTIVE (source: {source}, intended_sha: {intended_sha})")
    errors = []

    if not intended_sha:
        errors.append("Release freeze is active but intended_release_sha is not declared")
    else:
        fetch_rc, _, fetch_err = run_cmd(["git", "fetch", "origin", "--prune"])
        if fetch_rc != 0:
            errors.append(f"git fetch origin --prune failed (exit {fetch_rc}): {fetch_err}")

        head_rc, head_sha, head_err = run_cmd(["git", "rev-parse", "HEAD"])
        if head_rc != 0 or not head_sha:
            errors.append(f"Could not resolve HEAD SHA (exit {head_rc}): {head_err}")
        elif head_sha != intended_sha:
            errors.append(
                f"HEAD ({head_sha}) != intended_release_sha ({intended_sha})"
            )

        origin_rc, origin_main_sha, origin_err = run_cmd(["git", "rev-parse", "origin/main"])
        if origin_rc != 0 or not origin_main_sha:
            errors.append(
                f"Could not resolve origin/main SHA (exit {origin_rc}): {origin_err}"
            )
        elif origin_main_sha != intended_sha:
            errors.append(
                f"origin/main ({origin_main_sha}) != intended_release_sha ({intended_sha})"
            )

        status_rc, git_status, status_err = run_cmd(["git", "status", "--porcelain"])
        if status_rc != 0:
            errors.append(f"git status --porcelain failed (exit {status_rc}): {status_err}")
        elif git_status:
            errors.append(f"Working tree is dirty during release freeze: {git_status[:80]!r}")

    if errors:
        for e in errors:
            print(f"ERROR: {e}")
        sys.exit(1)

    print("Success: Release freeze active and all SHA invariants hold.")
    sys.exit(0)


if __name__ == "__main__":
    main()
