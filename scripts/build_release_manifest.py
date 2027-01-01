#!/usr/bin/env python3
"""Bind built distributions to the source they were built from.

The manifest is *generated*, never committed. A manifest that names the commit
containing it cannot exist: writing it changes the tree, which changes the SHA
it claims to certify. So it is produced next to the artifacts it describes and
carried as a CI artifact, and ``--verify`` re-derives the hashes at consumption
time instead of trusting the recorded ones.

Usage
-----
Generate (release-build, after ``python -m build``)::

    python scripts/build_release_manifest.py --dist dist \
        --source-sha "$GITHUB_SHA" --ci-run-url "$URL" --out dist/RELEASE_MANIFEST.json

Verify (publish, before upload)::

    python scripts/build_release_manifest.py --verify dist/RELEASE_MANIFEST.json --dist dist
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_SCHEMA = "jaxfne.release_manifest/1"
_REQUIRED_MANIFEST_KEYS = (
    "schema",
    "version",
    "source_sha",
    "source_tree_sha",
    "build_backend",
    "python_support",
    "wheel",
    "sdist",
)


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"invalid JSON constant {token!r}")


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def _load_strict_json(path: Path) -> object:
    return json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=_reject_json_constant,
        object_pairs_hook=_reject_duplicate_keys,
    )


def _is_plain_basename(name: object) -> bool:
    return (
        isinstance(name, str)
        and bool(name)
        and name not in (".", "..")
        and "\x00" not in name
        and "/" not in name
        and "\\" not in name
        and not Path(name).is_absolute()
        and Path(name).name == name
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _one(dist: Path, pattern: str) -> Path:
    matches = sorted(dist.glob(pattern))
    if len(matches) != 1:
        raise SystemExit(
            f"expected exactly one {pattern} in {dist}, found {len(matches)}: "
            f"{[m.name for m in matches]}"
        )
    return matches[0]


def _describe(path: Path) -> dict:
    return {"filename": path.name, "size_bytes": path.stat().st_size, "sha256": _sha256(path)}


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args],
            cwd=ROOT,
            capture_output=True,
            check=True,
            text=True,
            encoding="utf-8",
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


def _wheel_generator(wheel: Path) -> str | None:
    """Read ``Generator:`` out of the wheel's own WHEEL metadata.

    This is the build backend that actually produced these bytes, not the one a
    version range happens to resolve to now.
    """
    with zipfile.ZipFile(wheel) as archive:
        names = [n for n in archive.namelist() if n.endswith(".dist-info/WHEEL")]
        if len(names) != 1:
            return None
        for line in archive.read(names[0]).decode("utf-8").splitlines():
            if line.startswith("Generator:"):
                return line.split(":", 1)[1].strip()
    return None


def _require_backend_matches_pin(declared: list[str], observed: str | None) -> None:
    """The pin is only worth having if it is the version that actually built.

    Pinning ``hatchling==1.29.0`` while the wheel reports a different Generator
    means the build ran against something else -- a stale lock, a cached
    environment, a vendored backend -- and the pin is decorative.
    """
    if observed is None:
        raise SystemExit("wheel carries no Generator field; build backend unverifiable")
    name, _, version = observed.partition(" ")
    for spec in declared:
        pinned_name, sep, pinned_version = spec.partition("==")
        if not sep or pinned_name.strip() != name:
            continue
        if pinned_version.strip() != version.strip():
            raise SystemExit(
                f"build backend pin {spec!r} does not match the wheel's "
                f"Generator {observed!r}; the pinned backend is not what built these bytes"
            )
        return
    raise SystemExit(
        f"wheel Generator {observed!r} matches no exact pin in build-system.requires "
        f"{declared}; the build backend is unpinned or mismatched"
    )


def build(dist: Path, source_sha: str, ci_run_url: str | None) -> dict:
    if not isinstance(source_sha, str) or not _HEX40_RE.fullmatch(source_sha):
        raise SystemExit(
            f"source_sha must be a 40-character lowercase hex commit SHA, got {source_sha!r}"
        )
    commit_sha = _git("rev-parse", "--verify", f"{source_sha}^{{commit}}")
    if commit_sha != source_sha:
        raise SystemExit(f"source_sha {source_sha} does not resolve to a git commit")
    source_tree_sha = _git("rev-parse", "--verify", f"{source_sha}^{{tree}}")
    if not source_tree_sha or not _HEX40_RE.fullmatch(source_tree_sha):
        raise SystemExit(f"could not resolve git tree SHA for commit {source_sha}")

    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = pyproject["project"]
    wheel = _one(dist, "*.whl")
    sdist = _one(dist, "*.tar.gz")
    for artifact in (wheel, sdist):
        if artifact.is_symlink():
            raise SystemExit(f"refusing symlink artifact: {artifact}")

    version = project["version"]
    norm_name = re.sub(r"[-_.]+", "_", project["name"]).lower()
    wheel_parts = wheel.name.removesuffix(".whl").split("-")
    if (
        not wheel.name.endswith(".whl")
        or len(wheel_parts) not in (5, 6)
        or wheel_parts[0] != norm_name
        or wheel_parts[1] != version
    ):
        raise SystemExit(
            f"{wheel.name} does not carry pyproject package/version {norm_name}-{version}; "
            "the dist directory holds artifacts from another version"
        )
    if sdist.name != f"{norm_name}-{version}.tar.gz":
        raise SystemExit(
            f"{sdist.name} does not carry pyproject package/version {norm_name}-{version}; "
            "the dist directory holds artifacts from another version"
        )

    declared = pyproject["build-system"]["requires"]
    observed = _wheel_generator(wheel)
    _require_backend_matches_pin(declared, observed)

    return {
        "schema": _SCHEMA,
        "version": version,
        "source_sha": source_sha,
        "source_tree_sha": source_tree_sha,
        "ci_run_url": ci_run_url,
        "python_support": {
            "requires_python": project["requires-python"],
            "classifiers": [
                c for c in project.get("classifiers", []) if "Programming Language :: Python ::" in c
            ],
        },
        "build_backend": {
            "declared": declared,
            "observed_generator": observed,
        },
        "wheel": _describe(wheel),
        "sdist": _describe(sdist),
    }


def _fail_verify(failures: list[str]) -> int:
    print("RELEASE MANIFEST VERIFY: FAIL", file=sys.stderr)
    for failure in failures:
        print(f"  - {failure}", file=sys.stderr)
    return 1


def verify(manifest_path: Path, dist: Path) -> int:
    if manifest_path.is_symlink():
        return _fail_verify([f"manifest path must not be a symlink: {manifest_path}"])
    if dist.is_symlink() or not dist.is_dir():
        return _fail_verify([f"dist path must be a real directory: {dist}"])

    try:
        manifest = _load_strict_json(manifest_path)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        return _fail_verify([f"cannot read manifest {manifest_path}: {exc}"])

    if not isinstance(manifest, dict):
        return _fail_verify(["manifest root must be a JSON object"])
    missing_keys = [key for key in _REQUIRED_MANIFEST_KEYS if key not in manifest]
    if missing_keys:
        return _fail_verify([f"manifest missing required keys: {missing_keys}"])
    if manifest["schema"] != _SCHEMA:
        return _fail_verify([f"unexpected manifest schema: {manifest['schema']!r}"])
    if not isinstance(manifest["version"], str) or not manifest["version"]:
        return _fail_verify([f"invalid manifest version: {manifest['version']!r}"])
    for sha_key in ("source_sha", "source_tree_sha"):
        sha_val = manifest[sha_key]
        if not isinstance(sha_val, str) or not _HEX40_RE.fullmatch(sha_val):
            return _fail_verify([f"invalid {sha_key}: {sha_val!r}"])
    for obj_key in ("build_backend", "python_support"):
        if not isinstance(manifest[obj_key], dict):
            return _fail_verify([f"{obj_key} must be a JSON object"])

    resolved_dist = dist.resolve()
    failures: list[str] = []
    verified_filenames: list[str] = []
    for kind in ("wheel", "sdist"):
        recorded = manifest[kind]
        if not isinstance(recorded, dict):
            failures.append(f"{kind}: entry must be a JSON object")
            continue
        filename = recorded.get("filename")
        if not _is_plain_basename(filename):
            failures.append(f"{kind}: invalid filename {filename!r} (must be a plain basename)")
            continue
        verified_filenames.append(filename)

        size_bytes = recorded.get("size_bytes")
        if not isinstance(size_bytes, int) or isinstance(size_bytes, bool) or size_bytes < 0:
            failures.append(f"{kind}: invalid size_bytes {size_bytes!r}")
            continue
        expected_sha = recorded.get("sha256")
        if not isinstance(expected_sha, str) or not _HEX64_RE.fullmatch(expected_sha):
            failures.append(f"{kind}: invalid sha256 {expected_sha!r}")
            continue

        candidate = dist / filename
        if candidate.is_symlink():
            failures.append(f"{kind}: {filename} must not be a symlink")
            continue
        if not candidate.resolve().is_relative_to(resolved_dist):
            failures.append(f"{kind}: {filename} resolves outside {dist}")
            continue
        if not candidate.is_file():
            failures.append(f"{kind}: {filename} missing from {dist}")
            continue

        observed_size = candidate.stat().st_size
        observed_sha = _sha256(candidate)
        ok = True
        if observed_size != size_bytes:
            failures.append(f"{kind}: size {observed_size} != manifest {size_bytes}")
            ok = False
        if observed_sha != expected_sha:
            failures.append(f"{kind}: sha256 {observed_sha} != manifest {expected_sha}")
            ok = False
        if ok:
            print(f"OK  {kind:5s} {filename}  sha256={observed_sha}")

    if len(verified_filenames) == 2 and len(set(verified_filenames)) != 2:
        failures.append(f"wheel and sdist must refer to distinct filenames: {verified_filenames}")

    # Anything else in dist/ would be publishable-by-accident.
    expected = set(verified_filenames)
    if manifest_path.resolve().parent == resolved_dist:
        expected.add(manifest_path.name)
    extra = sorted(
        p.name
        for p in dist.iterdir()
        if p.name not in expected or p.is_symlink() or not p.is_file()
    )
    if extra:
        failures.append(f"unattested entries present in {dist}: {extra}")

    if failures:
        return _fail_verify(failures)
    print(f"RELEASE MANIFEST VERIFY: PASS ({manifest['version']} @ {manifest['source_sha']})")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, default=ROOT / "dist")
    parser.add_argument("--verify", type=Path, help="verify an existing manifest against --dist")
    parser.add_argument("--source-sha")
    parser.add_argument("--ci-run-url")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)

    if args.verify:
        return verify(args.verify, args.dist)

    if not args.source_sha:
        parser.error("--source-sha is required when generating a manifest")
    manifest = build(args.dist, args.source_sha, args.ci_run_url)
    text = json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8", newline="\n")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
