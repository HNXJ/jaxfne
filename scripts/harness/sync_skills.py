#!/usr/bin/env python3
"""Harness v2.1 skill synchronization: canonical artifacts/control/skills/ -> generated client mirrors.

--check             verify canonical skills match the manifest (and any
                    configured mirrors are byte-identical)
--update            regenerate mirrors from canonical artifacts/control/skills/
--update --manifest also refresh mirror/canonical hashes in the project HARNESS_MANIFEST.json
Exit codes: 0 ok, 1 drift/missing.

NOTE: mirrors are tool-local outside the repository, so MIRRORS is empty
and no mirror bytes are checked here. --check is non-vacuous via the
canonical-vs-manifest comparison below; it must fail on deliberate drift.
"""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts._eol import write_text_keep_eol  # noqa: E402

CANONICAL = ROOT / "artifacts" / "control" / "skills"
# Mirrors are now tool-local outside the repository (e.g., ~/.config/opencode/skills).
# Keeping the list empty satisfies the "project authority not in tool-specific hidden directory" invariant.
MIRRORS: list[Path] = []
MANIFEST = ROOT / "scripts/harness/HARNESS_MANIFEST.json"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


write_keep_eol = write_text_keep_eol


def canonical_skills() -> list[Path]:
    return sorted(CANONICAL.glob("*/SKILL.md"))


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"invalid JSON constant: {token!r}")


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    out: dict = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key!r}")
        out[key] = value
    return out


def _load_json_strict(path: Path) -> dict:
    data = json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=_reject_json_constant,
        object_pairs_hook=_reject_duplicate_keys,
    )
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def check() -> int:
    canon = {p.parent.name: p for p in canonical_skills()}
    if not canon:
        print("ERROR: no canonical skills under", CANONICAL)
        return 1
    if not MANIFEST.exists():
        print("FAIL: manifest missing:", MANIFEST)
        return 1
    # Mirrors in .opencode/ and .cursor/ are now tool-local, gitignored, and not required for harness integrity.
    # If the mirror parent directory is gitignored, skip the check (tool will regenerate outside repo if needed).
    import subprocess

    def is_ignored(p: Path) -> bool:
        try:
            subprocess.check_output(["git", "check-ignore", "-q", str(p)], cwd=ROOT, timeout=60)
            return True
        except subprocess.CalledProcessError:
            return False

    try:
        m = _load_json_strict(MANIFEST)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        print(f"FAIL: invalid manifest {MANIFEST}: {exc}")
        return 1
    components = m.get("components", {})
    if not isinstance(components, dict):
        print(f"FAIL: invalid manifest {MANIFEST}: components must be an object")
        return 1
    manifest_hashes = components.get("mirrors", {})
    canonical_hashes = components.get("canonical_skills", {})
    if not isinstance(manifest_hashes, dict) or not isinstance(canonical_hashes, dict):
        print(f"FAIL: invalid manifest {MANIFEST}: mirrors/canonical_skills must be objects")
        return 1
    failures = []
    # Non-vacuous core: every canonical skill must match the manifest record,
    # and stale manifest entries removed from disk must be flagged.
    # (Mirror bytes are tool-local and unmanaged; the loop below checks zero
    # mirrors by design and must never be the sole basis for success.)
    for name, cp in canon.items():
        want = canonical_hashes.get(name)
        if want is None:
            failures.append(f"MANIFEST-MISSING canonical_skills/{name}")
        elif sha(cp) != want:
            failures.append(f"CANONICAL-MISMATCH canonical_skills/{name}")
    for name in sorted(set(canonical_hashes) - set(canon)):
        failures.append(f"MANIFEST-STALE canonical_skills/{name}")
    for mirror in MIRRORS:
        if is_ignored(mirror):
            continue
        for name, cp in canon.items():
            mp = mirror / name / "SKILL.md"
            if not mp.exists():
                failures.append(f"MISSING {mp.relative_to(ROOT)}")
                continue
            if sha(cp) != sha(mp):
                failures.append(f"DRIFT {mp.relative_to(ROOT)} != canonical/{name}")
            rel = str((mirror / name / "SKILL.md").relative_to(ROOT))
            if rel in manifest_hashes and manifest_hashes[rel] != sha(mp):
                failures.append(f"MANIFEST-MISMATCH {rel}")
    if failures:
        for f in failures:
            print("FAIL:", f)
        return 1
    print(
        f"sync OK: {len(canon)} canonical skills match manifest; "
        f"{len(MIRRORS)} mirrors (tool-local, unmanaged, unchecked)"
    )
    return 0


def update(refresh_manifest: bool) -> int:
    canon = {p.parent.name: p for p in canonical_skills()}
    if not canon:
        print("ERROR: no canonical skills under", CANONICAL)
        return 1
    for mirror in MIRRORS:
        for name, cp in canon.items():
            mp = mirror / name / "SKILL.md"
            mp.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(cp, mp)
        print("mirror updated:", mirror.relative_to(ROOT))
    if refresh_manifest:
        if not MANIFEST.exists():
            print("ERROR: manifest missing; create it before --manifest", MANIFEST)
            return 1
        try:
            m = _load_json_strict(MANIFEST)
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            print(f"ERROR: invalid manifest {MANIFEST}: {exc}")
            return 1
        m["components"]["canonical_skills"] = {n: sha(p) for n, p in canon.items()}
        m["components"]["mirrors"] = {
            str((mirror / n / "SKILL.md").relative_to(ROOT)): sha(mirror / n / "SKILL.md")
            for mirror in MIRRORS
            for n in canon
        }
        comp = m["components"]
        if "project_agents" in comp:
            comp["project_agents"]["sha256"] = sha(ROOT / "artifacts" / "AGENTS.md")
        if "project_config" in comp:
            comp["project_config"]["sha256"] = sha(ROOT / comp["project_config"]["file"])
        if "harness_scripts" in comp:
            comp["harness_scripts"] = {
                name: {
                    "file": f"scripts/harness/{name}.py",
                    "sha256": sha(ROOT / "scripts" / "harness" / f"{name}.py"),
                }
                for name in comp["harness_scripts"]
            }
        m["generated_at"] = __import__("datetime").datetime.now().isoformat(timespec="seconds")
        write_text_keep_eol(MANIFEST, json.dumps(m, indent=2) + "\n")
        print("manifest refreshed:", MANIFEST)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--update", action="store_true")
    ap.add_argument("--manifest", action="store_true")
    a = ap.parse_args()
    if a.update:
        return update(a.manifest)
    # --check or bare invocation: verify canonical skills match the manifest.
    return check()


if __name__ == "__main__":
    sys.exit(main())
