"""Regression tests for fail-closed guards in scripts/release/."""

from __future__ import annotations

import io
import json
import stat
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts.release import assert_release_freeze as arf
from scripts.release import reconcile_release_target as rrt
from scripts.release import validate_release_artifacts as vra
from scripts.run_test_gate import ATTESTATION_SCHEMA, GATE_CHECK_FAMILIES, RELEASE_CI_GATE_FAMILIES

SHA_A = "a" * 40
SHA_B = "b" * 40
TREE_A = "c" * 40


def _family_record(family: str, *, exit_code: object = 0, cmd_exit_code: object = 0) -> dict:
    argv = ["python", "-m", "pytest", f"--family={family}"]
    return {
        "family": family,
        "command": " ".join(argv),
        "commands": [{"argv": argv, "exit_code": cmd_exit_code}],
        "started": "2026-01-01T00:00:00+00:00",
        "completed": "2026-01-01T00:01:00+00:00",
        "exit_code": exit_code,
        "status": "PASS",
        "evidence": [f"exit={exit_code}"],
    }


def _valid_attestation(sha: str = SHA_A, tree_sha: str = TREE_A) -> dict:
    families = [_family_record(f) for f in sorted(GATE_CHECK_FAMILIES["rc"])]
    return {
        "schema": ATTESTATION_SCHEMA,
        "gate": "rc",
        "commit_sha": sha,
        "tree_sha": tree_sha,
        "working_tree_clean": True,
        "timestamp_utc": "2026-01-01T00:01:00+00:00",
        "required_families": sorted(RELEASE_CI_GATE_FAMILIES),
        "declared_families": sorted(GATE_CHECK_FAMILIES["rc"]),
        "observed_pass_families": sorted(r["family"] for r in families),
        "families": families,
        "pre_release_subsumes_ci": True,
        "status": "PASS",
    }


def _install_attestation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, payload: dict | str) -> Path:
    path = tmp_path / "rc_gate_attestation.json"
    path.write_text(payload if isinstance(payload, str) else json.dumps(payload), encoding="utf-8")
    monkeypatch.setenv("JAXFNE_RC_ATTESTATION", str(path))
    return path


def _make_sdist(path: Path, entries: list[tuple[tarfile.TarInfo, bytes | None]]) -> Path:
    with tarfile.open(path, "w:gz") as tar:
        for info, data in entries:
            if data is None:
                tar.addfile(info)
            else:
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    return path


def _file_tarinfo(name: str, mode: int = 0o644) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name=name)
    info.type = tarfile.REGTYPE
    info.mode = mode
    return info


# ---------------------------------------------------------------------------
# assert_release_freeze.py
# ---------------------------------------------------------------------------


class TestAssertReleaseFreezeGuards:
    def test_run_cmd_returns_tuple_and_uses_timeout(self, monkeypatch):
        seen: dict[str, object] = {}

        def fake_run(args, **kwargs):
            seen["args"] = args
            seen["timeout"] = kwargs.get("timeout")
            return subprocess.CompletedProcess(args, 0, stdout="ok\n", stderr="")

        monkeypatch.setattr(arf.subprocess, "run", fake_run)
        result = arf.run_cmd(["git", "rev-parse", "HEAD"])
        assert result == (0, "ok", "")
        assert seen["timeout"] == 60

    def test_run_cmd_reports_timeout_nonzero(self, monkeypatch):
        def fake_run(args, **kwargs):
            raise subprocess.TimeoutExpired(args, timeout=kwargs.get("timeout", 60))

        monkeypatch.setattr(arf.subprocess, "run", fake_run)
        rc, out, err = arf.run_cmd(["git", "fetch"])
        assert rc != 0
        assert out == ""
        assert "timed out" in err.lower()

    def test_run_cmd_reports_oserror_nonzero(self, monkeypatch):
        def fake_run(args, **kwargs):
            raise FileNotFoundError("git not found")

        monkeypatch.setattr(arf.subprocess, "run", fake_run)
        rc, out, err = arf.run_cmd(["git", "status"])
        assert rc != 0
        assert out == ""
        assert err

    @pytest.mark.parametrize(
        "raw",
        [
            "{not json",
            '{"release_freeze": NaN}',
            '{"release_freeze": Infinity}',
            '{"release_freeze": -Infinity}',
            '{"release_freeze": true, "release_freeze": false}',
            "[]",
            '{"release_freeze": 1}',
            '{"release_freeze": 0}',
            '{"release_freeze": "false"}',
            '{"release_freeze": "true"}',
            '{"release_freeze": true, "intended_release_sha": 123}',
        ],
    )
    def test_corrupt_or_invalid_lockfile_fails_closed(self, tmp_path, monkeypatch, raw):
        monkeypatch.chdir(tmp_path)
        (tmp_path / ".release_target.json").write_text(raw, encoding="utf-8")
        monkeypatch.setattr(sys, "argv", ["assert_release_freeze.py"])
        with pytest.raises(SystemExit) as exc:
            arf.main()
        assert exc.value.code == 2

    def test_active_freeze_fails_on_git_fetch_error(self, tmp_path, monkeypatch, capsys):
        monkeypatch.chdir(tmp_path)
        (tmp_path / ".release_target.json").write_text(
            json.dumps({"release_freeze": True, "intended_release_sha": SHA_A}),
            encoding="utf-8",
        )
        monkeypatch.setattr(sys, "argv", ["assert_release_freeze.py"])

        def fake_run_cmd(args, *, timeout=60):
            if args[:2] == ["git", "fetch"]:
                return 128, "", "network unreachable"
            if args == ["git", "rev-parse", "HEAD"]:
                return 0, SHA_A, ""
            if args == ["git", "rev-parse", "origin/main"]:
                return 0, SHA_A, ""
            if args == ["git", "status", "--porcelain"]:
                return 0, "", ""
            raise AssertionError(f"unexpected cmd: {args}")

        monkeypatch.setattr(arf, "run_cmd", fake_run_cmd)
        with pytest.raises(SystemExit) as exc:
            arf.main()
        assert exc.value.code == 1
        assert "fetch" in capsys.readouterr().out.lower()

    def test_active_freeze_fails_on_origin_main_rev_parse_error(self, tmp_path, monkeypatch, capsys):
        monkeypatch.chdir(tmp_path)
        (tmp_path / ".release_target.json").write_text(
            json.dumps({"release_freeze": True, "intended_release_sha": SHA_A}),
            encoding="utf-8",
        )
        monkeypatch.setattr(sys, "argv", ["assert_release_freeze.py"])

        def fake_run_cmd(args, *, timeout=60):
            if args[:2] == ["git", "fetch"]:
                return 0, "", ""
            if args == ["git", "rev-parse", "HEAD"]:
                return 0, SHA_A, ""
            if args == ["git", "rev-parse", "origin/main"]:
                return 128, "", "unknown revision origin/main"
            if args == ["git", "status", "--porcelain"]:
                return 0, "", ""
            raise AssertionError(f"unexpected cmd: {args}")

        monkeypatch.setattr(arf, "run_cmd", fake_run_cmd)
        with pytest.raises(SystemExit) as exc:
            arf.main()
        assert exc.value.code == 1
        assert "origin/main" in capsys.readouterr().out

    def test_active_freeze_fails_on_git_status_error(self, tmp_path, monkeypatch, capsys):
        monkeypatch.chdir(tmp_path)
        (tmp_path / ".release_target.json").write_text(
            json.dumps({"release_freeze": True, "intended_release_sha": SHA_A}),
            encoding="utf-8",
        )
        monkeypatch.setattr(sys, "argv", ["assert_release_freeze.py"])

        def fake_run_cmd(args, *, timeout=60):
            if args[:2] == ["git", "fetch"]:
                return 0, "", ""
            if args == ["git", "rev-parse", "HEAD"]:
                return 0, SHA_A, ""
            if args == ["git", "rev-parse", "origin/main"]:
                return 0, SHA_A, ""
            if args == ["git", "status", "--porcelain"]:
                return 128, "", "fatal: not a git repository"
            raise AssertionError(f"unexpected cmd: {args}")

        monkeypatch.setattr(arf, "run_cmd", fake_run_cmd)
        with pytest.raises(SystemExit) as exc:
            arf.main()
        assert exc.value.code == 1
        assert "status" in capsys.readouterr().out.lower()

    def test_active_freeze_passes_when_all_git_checks_succeed(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        (tmp_path / ".release_target.json").write_text(
            json.dumps({"release_freeze": True, "intended_release_sha": SHA_A}),
            encoding="utf-8",
        )
        monkeypatch.setattr(sys, "argv", ["assert_release_freeze.py"])

        def fake_run_cmd(args, *, timeout=60):
            if args[:2] == ["git", "fetch"]:
                return 0, "", ""
            if args == ["git", "rev-parse", "HEAD"]:
                return 0, SHA_A, ""
            if args == ["git", "rev-parse", "origin/main"]:
                return 0, SHA_A, ""
            if args == ["git", "status", "--porcelain"]:
                return 0, "", ""
            raise AssertionError(f"unexpected cmd: {args}")

        monkeypatch.setattr(arf, "run_cmd", fake_run_cmd)
        with pytest.raises(SystemExit) as exc:
            arf.main()
        assert exc.value.code == 0


# ---------------------------------------------------------------------------
# reconcile_release_target.py
# ---------------------------------------------------------------------------


class TestReconcileReleaseTargetGuards:
    @pytest.mark.parametrize(
        "value",
        [False, True, 0.0, 0.5, float("nan"), float("inf"), float("-inf"), "0", None, []],
    )
    def test_as_exit_code_rejects_bool_and_non_int(self, value):
        assert rrt._as_exit_code(value) == 1

    def test_as_exit_code_accepts_ints(self):
        assert rrt._as_exit_code(0) == 0
        assert rrt._as_exit_code(2) == 2

    def test_verify_receipt_rejects_bool_exit_code(self, tmp_path, monkeypatch):
        data = _valid_attestation()
        data["families"][0]["exit_code"] = False
        _install_attestation(monkeypatch, tmp_path, data)
        errs = rrt.verify_pre_release_gate_receipt(SHA_A, expected_tree_sha=TREE_A)
        assert errs

    def test_verify_receipt_rejects_bool_command_exit_code(self, tmp_path, monkeypatch):
        data = _valid_attestation()
        data["families"][0]["commands"][0]["exit_code"] = False
        _install_attestation(monkeypatch, tmp_path, data)
        errs = rrt.verify_pre_release_gate_receipt(SHA_A, expected_tree_sha=TREE_A)
        assert errs

    @pytest.mark.parametrize(
        "raw",
        [
            '{"schema": "x", "bad": NaN}',
            '{"schema": "x", "bad": Infinity}',
            '{"schema": "x", "bad": -Infinity}',
            '{"schema": "a", "schema": "b"}',
        ],
    )
    def test_verify_receipt_rejects_nonstandard_json(self, tmp_path, monkeypatch, raw):
        _install_attestation(monkeypatch, tmp_path, raw)
        errs = rrt.verify_pre_release_gate_receipt(SHA_A)
        assert any("Corrupt release candidate gate attestation" in e for e in errs)

    def test_run_cmd_returns_tuple_and_uses_timeout(self, monkeypatch):
        seen: dict[str, object] = {}

        def fake_run(args, **kwargs):
            seen["timeout"] = kwargs.get("timeout")
            return subprocess.CompletedProcess(args, 0, stdout="hello\n", stderr="")

        monkeypatch.setattr(rrt.subprocess, "run", fake_run)
        assert rrt.run_cmd(["git", "rev-parse", "HEAD"]) == (0, "hello", "")
        assert seen["timeout"] == 60

    def test_run_cmd_reports_timeout_and_oserror_nonzero(self, monkeypatch):
        def fake_timeout(args, **kwargs):
            raise subprocess.TimeoutExpired(args, timeout=kwargs.get("timeout", 60))

        monkeypatch.setattr(rrt.subprocess, "run", fake_timeout)
        rc, out, err = rrt.run_cmd(["git", "fetch"])
        assert rc != 0 and out == "" and "timed out" in err.lower()

        def fake_oserror(args, **kwargs):
            raise FileNotFoundError("missing")

        monkeypatch.setattr(rrt.subprocess, "run", fake_oserror)
        rc, out, err = rrt.run_cmd(["git", "fetch"])
        assert rc != 0 and out == "" and err

    def _base_cmd_map(self) -> dict[tuple[str, ...], tuple[int, str, str]]:
        return {
            ("git", "fetch", "origin", "--prune", "--tags"): (0, "", ""),
            ("git", "rev-parse", "origin/main"): (0, SHA_A, ""),
            ("git", "rev-parse", "HEAD"): (0, SHA_A, ""),
            ("gh", "run", "view", "123", "--json", "headSha", "-q", ".headSha"): (0, SHA_A, ""),
            ("gh", "run", "view", "123", "--json", "conclusion", "-q", ".conclusion"): (
                0,
                "success",
                "",
            ),
            ("git", "ls-remote", "origin", "refs/tags/v0.1.0"): (0, "", ""),
            ("git", "ls-remote", "origin", "refs/tags/v0.1.0^{}"): (0, "", ""),
            ("git", "status", "--porcelain"): (0, "", ""),
            ("git", "rev-parse", f"{SHA_A}^{{tree}}"): (0, TREE_A, ""),
        }

    def _run_main(self, tmp_path, monkeypatch, capsys, overrides):
        _install_attestation(monkeypatch, tmp_path, _valid_attestation())
        table = self._base_cmd_map()
        table.update(overrides)
        monkeypatch.setattr(
            rrt,
            "run_cmd",
            lambda args, *, timeout=60: table[tuple(args)],
        )
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "reconcile_release_target.py",
                "--version",
                "0.1.0",
                "--target-sha",
                SHA_A,
                "--ci-run-id",
                "123",
            ],
        )
        with pytest.raises(SystemExit) as exc:
            rrt.main()
        report = json.loads(capsys.readouterr().out)
        return exc.value.code, report

    def test_main_passes_when_all_gates_succeed(self, tmp_path, monkeypatch, capsys):
        code, report = self._run_main(tmp_path, monkeypatch, capsys, {})
        assert code == 0
        assert report["release_target_reconciled"] is True
        assert report["working_tree_clean"] is True
        assert report["failure_reasons"] == []

    @pytest.mark.parametrize(
        "cmd, needle",
        [
            (("git", "fetch", "origin", "--prune", "--tags"), "fetch"),
            (("git", "rev-parse", "HEAD"), "head"),
            (("gh", "run", "view", "123", "--json", "headSha", "-q", ".headSha"), "headsha"),
            (("gh", "run", "view", "123", "--json", "conclusion", "-q", ".conclusion"), "success"),
            (("git", "ls-remote", "origin", "refs/tags/v0.1.0"), "tag"),
            (("git", "ls-remote", "origin", "refs/tags/v0.1.0^{}"), "tag"),
            (("git", "status", "--porcelain"), "status"),
            (("git", "rev-parse", f"{SHA_A}^{{tree}}"), "tree"),
        ],
    )
    def test_main_fails_closed_on_command_failure(self, tmp_path, monkeypatch, capsys, cmd, needle):
        code, report = self._run_main(tmp_path, monkeypatch, capsys, {cmd: (128, "", "boom")})
        assert code == 1
        assert report["release_target_reconciled"] is False
        assert any(needle in r.lower() for r in report["failure_reasons"])
        if cmd == ("git", "status", "--porcelain"):
            assert report["working_tree_clean"] is False

    def test_main_fails_when_ci_conclusion_empty(self, tmp_path, monkeypatch, capsys):
        cmd = ("gh", "run", "view", "123", "--json", "conclusion", "-q", ".conclusion")
        code, report = self._run_main(tmp_path, monkeypatch, capsys, {cmd: (0, "", "")})
        assert code == 1
        assert report["release_target_reconciled"] is False
        assert any("not 'success'" in r.lower() for r in report["failure_reasons"])


# ---------------------------------------------------------------------------
# validate_release_artifacts.py
# ---------------------------------------------------------------------------


class TestValidateReleaseArtifactsGuards:
    def test_sdist_rejects_substring_only_pyproject(self, tmp_path):
        sdist = _make_sdist(
            tmp_path / "pkg-1.0.0.tar.gz",
            [(_file_tarinfo("pkg-1.0.0/pyproject.toml.bak"), b'[project]\nversion = "1.0.0"\n')],
        )
        assert vra.check_sdist(sdist, "1.0.0")

    def test_sdist_rejects_nested_pyproject_fixture(self, tmp_path):
        sdist = _make_sdist(
            tmp_path / "pkg-1.0.0.tar.gz",
            [
                (
                    _file_tarinfo("pkg-1.0.0/tests/fixtures/pyproject.toml"),
                    b'[project]\nversion = "1.0.0"\n',
                )
            ],
        )
        assert vra.check_sdist(sdist, "1.0.0")

    def test_sdist_rejects_directory_pyproject(self, tmp_path):
        info = tarfile.TarInfo(name="pkg-1.0.0/pyproject.toml")
        info.type = tarfile.DIRTYPE
        info.mode = 0o755
        sdist = _make_sdist(tmp_path / "pkg-1.0.0.tar.gz", [(info, None)])
        errs = vra.check_sdist(sdist, "1.0.0")
        assert errs and "regular file" in errs[0].lower()

    def test_sdist_rejects_symlink_pyproject(self, tmp_path):
        info = tarfile.TarInfo(name="pkg-1.0.0/pyproject.toml")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        sdist = _make_sdist(tmp_path / "pkg-1.0.0.tar.gz", [(info, None)])
        errs = vra.check_sdist(sdist, "1.0.0")
        assert errs and "regular file" in errs[0].lower()

    def test_sdist_rejects_extractfile_none(self, tmp_path):
        sdist = _make_sdist(
            tmp_path / "pkg-1.0.0.tar.gz",
            [(_file_tarinfo("pkg-1.0.0/pyproject.toml"), b'[project]\nversion = "1.0.0"\n')],
        )
        with patch.object(tarfile.TarFile, "extractfile", return_value=None):
            errs = vra.check_sdist(sdist, "1.0.0")
        assert errs and "extract" in errs[0].lower()

    def test_sdist_rejects_multiple_top_level_pyprojects(self, tmp_path):
        data = b'[project]\nversion = "1.0.0"\n'
        sdist = _make_sdist(
            tmp_path / "pkg-1.0.0.tar.gz",
            [
                (_file_tarinfo("pkg-1.0.0/pyproject.toml"), data),
                (_file_tarinfo("other-1.0.0/pyproject.toml"), data),
            ],
        )
        errs = vra.check_sdist(sdist, "1.0.0")
        assert errs and "multiple" in errs[0].lower()

    def test_sdist_uses_tomllib_project_version_not_regex_decoy(self, tmp_path):
        content = b'[tool.decoy]\nversion = "1.0.0"\n\n[project]\nversion = "2.0.0"\n'
        sdist = _make_sdist(
            tmp_path / "pkg-1.0.0.tar.gz",
            [(_file_tarinfo("pkg-1.0.0/pyproject.toml"), content)],
        )
        errs = vra.check_sdist(sdist, "1.0.0")
        assert errs and "2.0.0" in errs[0]

    def test_sdist_rejects_missing_project_version_despite_decoy(self, tmp_path):
        content = b'[tool.decoy]\nversion = "1.0.0"\n\n[project]\nname = "pkg"\n'
        sdist = _make_sdist(
            tmp_path / "pkg-1.0.0.tar.gz",
            [(_file_tarinfo("pkg-1.0.0/pyproject.toml"), content)],
        )
        assert vra.check_sdist(sdist, "1.0.0")

    def test_sdist_rejects_invalid_toml_and_invalid_utf8(self, tmp_path):
        bad_toml = _make_sdist(
            tmp_path / "bad_toml.tar.gz",
            [(_file_tarinfo("pkg-1.0.0/pyproject.toml"), b"[project\nversion = 1\n")],
        )
        assert vra.check_sdist(bad_toml, "1.0.0")

        bad_utf8 = _make_sdist(
            tmp_path / "bad_utf8.tar.gz",
            [(_file_tarinfo("pkg-1.0.0/pyproject.toml"), b"\xff\xfe[project]\nversion = \"1.0.0\"\n")],
        )
        assert vra.check_sdist(bad_utf8, "1.0.0")

    def test_sdist_accepts_valid_project_version_with_decoy(self, tmp_path):
        content = b'[tool.decoy]\nversion = "9.9.9"\n\n[project]\nversion = "1.0.0"\n'
        sdist = _make_sdist(
            tmp_path / "pkg-1.0.0.tar.gz",
            [(_file_tarinfo("pkg-1.0.0/pyproject.toml"), content)],
        )
        assert vra.check_sdist(sdist, "1.0.0") == []

    def test_wheel_rejects_symlink_metadata(self, tmp_path):
        wheel = tmp_path / "pkg-1.0.0-py3-none-any.whl"
        with zipfile.ZipFile(wheel, "w") as zf:
            info = zipfile.ZipInfo("pkg-1.0.0.dist-info/METADATA")
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            zf.writestr(info, "Metadata-Version: 2.1\nName: pkg\nVersion: 1.0.0\n")
        assert vra.check_wheel(wheel, "1.0.0")

    def test_wheel_rejects_directory_metadata(self, tmp_path):
        wheel = tmp_path / "pkg-1.0.0-py3-none-any.whl"
        with zipfile.ZipFile(wheel, "w") as zf:
            info = zipfile.ZipInfo("pkg-1.0.0.dist-info/METADATA/")
            zf.writestr(info, b"")
        assert vra.check_wheel(wheel, "1.0.0")

    def test_wheel_rejects_version_in_body_only(self, tmp_path):
        wheel = tmp_path / "pkg-1.0.0-py3-none-any.whl"
        with zipfile.ZipFile(wheel, "w") as zf:
            zf.writestr(
                "pkg-1.0.0.dist-info/METADATA",
                "Metadata-Version: 2.1\nName: pkg\n\nVersion: 1.0.0\n",
            )
        assert vra.check_wheel(wheel, "1.0.0")

    def test_wheel_rejects_duplicate_version_headers(self, tmp_path):
        wheel = tmp_path / "pkg-1.0.0-py3-none-any.whl"
        with zipfile.ZipFile(wheel, "w") as zf:
            zf.writestr(
                "pkg-1.0.0.dist-info/METADATA",
                "Metadata-Version: 2.1\nName: pkg\nVersion: 9.9.9\nVersion: 1.0.0\n",
            )
        assert vra.check_wheel(wheel, "1.0.0")

    def test_wheel_rejects_multiple_dist_info_metadata(self, tmp_path):
        wheel = tmp_path / "pkg-1.0.0-py3-none-any.whl"
        meta = "Metadata-Version: 2.1\nName: pkg\nVersion: 1.0.0\n"
        with zipfile.ZipFile(wheel, "w") as zf:
            zf.writestr("pkg-1.0.0.dist-info/METADATA", meta)
            zf.writestr("other-1.0.0.dist-info/METADATA", meta)
        assert vra.check_wheel(wheel, "1.0.0")

    def test_wheel_rejects_nested_non_dist_info_metadata(self, tmp_path):
        wheel = tmp_path / "pkg-1.0.0-py3-none-any.whl"
        with zipfile.ZipFile(wheel, "w") as zf:
            zf.writestr(
                "pkg/sub/METADATA",
                "Metadata-Version: 2.1\nName: pkg\nVersion: 1.0.0\n",
            )
        assert vra.check_wheel(wheel, "1.0.0")

    def test_wheel_rejects_invalid_utf8(self, tmp_path):
        wheel = tmp_path / "pkg-1.0.0-py3-none-any.whl"
        with zipfile.ZipFile(wheel, "w") as zf:
            zf.writestr(
                "pkg-1.0.0.dist-info/METADATA",
                b"Metadata-Version: 2.1\nName: pkg\nVersion: 1.0.0\n\xff\xfe",
            )
        assert vra.check_wheel(wheel, "1.0.0")

    def test_wheel_accepts_valid_metadata(self, tmp_path):
        wheel = tmp_path / "pkg-1.0.0-py3-none-any.whl"
        with zipfile.ZipFile(wheel, "w") as zf:
            zf.writestr(
                "pkg-1.0.0.dist-info/METADATA",
                "Metadata-Version: 2.1\nName: pkg\nVersion: 1.0.0\n\nBody text\n",
            )
        assert vra.check_wheel(wheel, "1.0.0") == []
