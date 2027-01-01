"""Unit tests for scripts/build_release_manifest.py fail-closed checks."""

from __future__ import annotations

import hashlib
import json
import subprocess
import tarfile
import zipfile
from pathlib import Path

import pytest

from scripts import build_release_manifest as brm

REPO = Path(__file__).resolve().parents[1]


def _head_sha() -> str:
    return subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"],
        capture_output=True,
        check=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()


def _make_wheel(dist: Path, name: str, version: str, generator: str = "hatchling 1.33.0") -> Path:
    path = dist / f"{name}-{version}-py3-none-any.whl"
    dist_info = f"{name}-{version}.dist-info"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(f"{dist_info}/WHEEL", f"Wheel-Version: 1.0\nGenerator: {generator}\n")
        zf.writestr(f"{dist_info}/METADATA", f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    return path


def _make_sdist(dist: Path, name: str, version: str) -> Path:
    path = dist / f"{name}-{version}.tar.gz"
    with tarfile.open(path, "w:gz"):
        pass
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_valid_bundle(tmp_path: Path, version: str = "0.5.20") -> tuple[Path, Path, dict]:
    dist = tmp_path / "dist"
    dist.mkdir()
    whl = _make_wheel(dist, "jaxfne", version)
    sdist = _make_sdist(dist, "jaxfne", version)
    sha = _head_sha()
    manifest = brm.build(dist, sha, "https://example.invalid/run/1")
    manifest_path = dist / "RELEASE_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    assert whl.is_file() and sdist.is_file()
    return dist, manifest_path, manifest


def test_git_uses_utf8_encoding(monkeypatch):
    calls = []

    def fake_run(*args, **kwargs):
        calls.append(kwargs)
        return subprocess.CompletedProcess(args[0], 0, stdout="deadbeef\n", stderr="")

    monkeypatch.setattr(brm.subprocess, "run", fake_run)
    assert brm._git("rev-parse", "HEAD") == "deadbeef"
    assert calls and calls[0].get("encoding") == "utf-8"


@pytest.mark.parametrize("bad_sha", ["", "HEAD", "abc123", "0" * 39, "0" * 41, "g" * 40, "A" * 40])
def test_build_rejects_invalid_source_sha(tmp_path, bad_sha):
    dist = tmp_path / "dist"
    dist.mkdir()
    _make_wheel(dist, "jaxfne", "0.5.20")
    _make_sdist(dist, "jaxfne", "0.5.20")
    with pytest.raises(SystemExit):
        brm.build(dist, bad_sha, None)


def test_build_fails_closed_when_tree_sha_lookup_fails(tmp_path):
    dist = tmp_path / "dist"
    dist.mkdir()
    _make_wheel(dist, "jaxfne", "0.5.20")
    _make_sdist(dist, "jaxfne", "0.5.20")
    missing_sha = "0" * 40
    with pytest.raises(SystemExit):
        brm.build(dist, missing_sha, None)


@pytest.mark.parametrize(
    ("declared_version", "artifact_version"),
    [("0.5.2", "0.5.20"), ("0.5.20", "0.5.2"), ("0.5.20", "0.5.200")],
)
def test_build_rejects_version_prefix_collision(tmp_path, monkeypatch, declared_version, artifact_version):
    fake_root = tmp_path / "repo"
    fake_root.mkdir()
    (fake_root / "pyproject.toml").write_text(
        f'[build-system]\nrequires = ["hatchling==1.33.0"]\n\n'
        f'[project]\nname = "jaxfne"\nversion = "{declared_version}"\nrequires-python = ">=3.11"\n',
        encoding="utf-8",
    )
    dist = tmp_path / "dist"
    dist.mkdir()
    _make_wheel(dist, "jaxfne", artifact_version)
    _make_sdist(dist, "jaxfne", artifact_version)
    monkeypatch.setattr(brm, "ROOT", fake_root)
    monkeypatch.setattr(brm, "_git", lambda *args: _head_sha())
    with pytest.raises(SystemExit):
        brm.build(dist, _head_sha(), None)


def test_verify_accepts_valid_manifest_and_artifacts(tmp_path):
    dist, manifest_path, _ = _make_valid_bundle(tmp_path)
    assert brm.verify(manifest_path, dist) == 0


@pytest.mark.parametrize(
    "raw_bytes",
    [
        b"\xff\xfe",
        b"{not json",
        b'{"a": NaN}',
        b'{"a": Infinity}',
        b'{"a": -Infinity}',
        b'{"schema": "jaxfne.release_manifest/1", "schema": "jaxfne.release_manifest/1"}',
        b"[]",
        b"null",
    ],
)
def test_verify_rejects_malformed_and_strict_json(tmp_path, raw_bytes):
    dist = tmp_path / "dist"
    dist.mkdir()
    manifest_path = dist / "RELEASE_MANIFEST.json"
    manifest_path.write_bytes(raw_bytes)
    assert brm.verify(manifest_path, dist) == 1


@pytest.mark.parametrize(
    "missing_key",
    ["schema", "version", "source_sha", "source_tree_sha", "build_backend", "python_support", "wheel", "sdist"],
)
def test_verify_rejects_missing_required_keys(tmp_path, missing_key):
    dist, manifest_path, manifest = _make_valid_bundle(tmp_path)
    del manifest[missing_key]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert brm.verify(manifest_path, dist) == 1


@pytest.mark.parametrize(
    "bad_name",
    ["", ".", "..", "../evil.whl", "sub/a.whl", "sub\\a.whl", "a\x00.whl", "/abs/a.whl"],
)
def test_verify_rejects_path_traversal_filenames(tmp_path, capsys, bad_name):
    dist, manifest_path, manifest = _make_valid_bundle(tmp_path)
    if bad_name == "../evil.whl":
        evil = tmp_path / "evil.whl"
        evil.write_bytes(b"escaped")
        manifest["wheel"]["size_bytes"] = evil.stat().st_size
        manifest["wheel"]["sha256"] = _sha256(evil)
    manifest["wheel"]["filename"] = bad_name
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert brm.verify(manifest_path, dist) == 1
    assert "plain basename" in capsys.readouterr().err


def test_verify_rejects_symlink_manifest_and_artifact(tmp_path):
    dist, manifest_path, manifest = _make_valid_bundle(tmp_path)

    # Symlink manifest
    link_manifest = tmp_path / "link_manifest.json"
    link_manifest.symlink_to(manifest_path)
    assert brm.verify(link_manifest, dist) == 1

    # Symlink wheel inside dist pointing to real file outside dist
    wheel_name = manifest["wheel"]["filename"]
    real_wheel = tmp_path / wheel_name
    (dist / wheel_name).replace(real_wheel)
    (dist / wheel_name).symlink_to(real_wheel)
    assert brm.verify(manifest_path, dist) == 1


def test_verify_rejects_subdir_and_broken_symlink_in_dist(tmp_path):
    dist, manifest_path, _ = _make_valid_bundle(tmp_path)
    (dist / "subdir").mkdir()
    assert brm.verify(manifest_path, dist) == 1
    (dist / "subdir").rmdir()

    (dist / "broken.whl").symlink_to(tmp_path / "does_not_exist.whl")
    assert brm.verify(manifest_path, dist) == 1


def test_verify_does_not_exempt_unattested_file_when_manifest_outside_dist(tmp_path):
    dist, manifest_path, _ = _make_valid_bundle(tmp_path)
    outside_manifest = tmp_path / "RELEASE_MANIFEST.json"
    outside_manifest.write_bytes(manifest_path.read_bytes())
    # Leave dist/RELEASE_MANIFEST.json in place: it is now an unattested file in dist/.
    assert brm.verify(outside_manifest, dist) == 1


def test_verify_rejects_bool_size_bytes(tmp_path):
    dist, manifest_path, manifest = _make_valid_bundle(tmp_path)
    wheel_path = dist / manifest["wheel"]["filename"]
    wheel_path.write_bytes(b"x")
    manifest["wheel"]["size_bytes"] = True
    manifest["wheel"]["sha256"] = _sha256(wheel_path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert brm.verify(manifest_path, dist) == 1


def test_verify_size_mismatch_does_not_print_ok(tmp_path, capsys):
    dist, manifest_path, manifest = _make_valid_bundle(tmp_path)
    manifest["wheel"]["size_bytes"] += 1
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert brm.verify(manifest_path, dist) == 1
    captured = capsys.readouterr()
    assert "OK  wheel" not in captured.out


def test_verify_rejects_duplicate_wheel_and_sdist_filenames(tmp_path):
    dist, manifest_path, manifest = _make_valid_bundle(tmp_path)
    manifest["sdist"] = dict(manifest["wheel"])
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert brm.verify(manifest_path, dist) == 1


def test_verify_rejects_missing_or_symlink_dist(tmp_path):
    dist, manifest_path, _ = _make_valid_bundle(tmp_path)
    assert brm.verify(manifest_path, tmp_path / "nonexistent") == 1
    link_dist = tmp_path / "link_dist"
    link_dist.symlink_to(dist)
    assert brm.verify(manifest_path, link_dist) == 1


def test_main_rejects_nan_and_writes_lf(tmp_path, monkeypatch):
    out_path = tmp_path / "manifest.json"
    monkeypatch.setattr(brm, "build", lambda dist, sha, url: {"bad": float("nan")})
    with pytest.raises(ValueError):
        brm.main(["--dist", str(tmp_path), "--source-sha", _head_sha(), "--out", str(out_path)])
    assert not out_path.exists()

    monkeypatch.setattr(brm, "build", lambda dist, sha, url: {"ok": 1})
    assert brm.main(["--dist", str(tmp_path), "--source-sha", _head_sha(), "--out", str(out_path)]) == 0
    assert b"\r\n" not in out_path.read_bytes()
