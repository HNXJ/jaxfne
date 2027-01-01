#!/usr/bin/env python3
"""Executable test gates for jaxfne.

Gate vocabulary (single source of truth for local runs and CI references):

  dev          Curated architectural gate (~1 minute)
  report       All audit checks without the pytest sweeps (~1 minute)
  docs         The documentation subset of the audit checks (~30 seconds)
  broad        Repository-wide ``-m "not slow"`` (~8 minutes). The CLI reuses a passing
               run's stamp when the code tree is unchanged (report audits only);
               --no-stamp forces the full run
  release      Broad + slow markers + release examples/docs checks
  rc           Full release-candidate verification (PRE_RELEASE_GATE >= RELEASE_CI_GATE).
               Pytest sweeps that Release CI ran on this tree are reused from its JUnit when
               that run passed; every other family runs here
  publication  Frozen scientific experiments and artifact validation
  examples     The RELEASE_EXAMPLES smoke list only (owner of the list)
  paper-lanes  The paper-lane pytest sweeps only, the broad gate's lane list
               (--lane NAME, repeatable, selects some lanes; CI job paper-lanes)
  wheel-smoke  The canonical isolated-wheel smoke in a given venv
               (owner of the smoke body; needs --venv-python)

Documentation must refer to these gate names and this script (or Makefile
targets), not duplicate file lists in prose.
"""

from __future__ import annotations

import argparse
import ast
import datetime
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PYTEST_ENV = {
    **os.environ,
    "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
    "PYTHONPATH": str(ROOT),
    "PYTHONIOENCODING": "utf-8",
    "PYTHONUTF8": "1",
}
# xdist workers each preallocate 75% of GPU memory: 12 workers hung the suite (2026-11-25).
PYTEST_ENV.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
# CPU is the CI and exact-equality contract: test_hdp_dispatch fails on GPU, passes on CPU.
PYTEST_ENV.setdefault("JAX_PLATFORMS", "cpu")
def _parse_gate_step_timeout(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(
            f"JAXFNE_GATE_STEP_TIMEOUT_S must be finite and > 0, got {raw!r}"
        )
    return value


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"non-standard JSON constant {token!r}")


def _unique_object_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def _json_loads_strict(text: str) -> object:
    return json.loads(
        text,
        parse_constant=_reject_json_constant,
        object_pairs_hook=_unique_object_pairs,
    )


# Wall-clock cap per gate step; a step past it fails with 124, the coreutils timeout code.
GATE_STEP_TIMEOUT_S = _parse_gate_step_timeout(
    os.environ.get("JAXFNE_GATE_STEP_TIMEOUT_S", "3600")
)
TIMEOUT_RC = 124

# Curated dev gate — owned here, not in docs/reference/project/ci_policy.md prose.
DEV_PYTEST_TARGETS = [
    "tests/test_api_smoke.py",
    "tests/test_root_import_lightweight.py",
    "tests/test_signals_get_v0329.py",
    "tests/test_jnwb_view.py",
    "tests/test_neuronal_tensor_connectivity.py",
    "tests/test_neuronal_tensor.py",
    "tests/test_connection_rule_compile_v0330.py",
    "tests/test_continuation_contract.py",
    "tests/test_mcc.py",
    # TFNE/2 adoption. The specification layer alone is not enough: TFNE-PARAM-01
    # was a total substitution of the declared weight that every edge-count test
    # passed through, so the curated gate holds realization/execution
    # equivalence over topology AND executable parameters, not counts or prose.
    "tests/test_tfne_algebra.py",
    "tests/test_tfne_execution.py",
    "tests/test_tfne_parameter_transfer.py",
    # An atlas regeneration resets figure_state, which silently dropped the
    # canonical atlas from docs/start/gallery.md twice; dev CI never collected this.
    "tests/test_generate_gallery.py",
    # Docs atlas registry and .html link resolution; 34 of 47 docs iframes resolved
    # nowhere under directory URLs before this gate.
    "tests/test_build_docs_assets.py",
    # Docs currency: no published current page states an older minor version as current.
    "tests/test_docs_version_currency.py",
    # Prose hygiene ("X, not Y", em dashes); a docs edit with three hits passed CI Fast
    # and the docs gate on 2026-10-27.
    "tests/test_public_docs_hygiene.py",
    # Canary chains: one seeded run per core data path, frozen in tests/canary_register.json.
    "tests/test_canary_chains.py",
]

# 0.5.1-4b(4): parallelize the independent pytest sweeps with xdist (already
# a dev dependency). PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 in PYTEST_ENV means the
# plugin must be loaded explicitly with -p. The notebook sweep stays serial:
# its scoped paths exist for Windows kernel/zmq stability under load.
PYTEST_XDIST_ARGS = (
    ["-p", "xdist", "-n", "auto", "--dist", "worksteal"]
    if importlib.util.find_spec("xdist") is not None
    else []
)

# Marker selectors for the pytest sweeps.
#
# Together these MUST be exhaustive over the (slow, notebook) marker algebra.
# Release CI on main runs `pytest tests` with no marker filter, so any
# combination not covered here is a test that release CI executes and the RC
# gate does not -- which silently breaks PRE_RELEASE_GATE >= RELEASE_CI_GATE at
# the test-population level even while every check-family name lines up.
# That is exactly how the `notebook` set (30 node ids) went uncovered.
# tests/test_release_gate_hierarchy.py proves exhaustiveness mechanically.
BROAD_MARKER_EXPR = "not slow"
SLOW_MARKER_EXPR = "slow and not notebook"
NOTEBOOK_MARKER_EXPR = "notebook"
RC_MARKER_EXPRS = (BROAD_MARKER_EXPR, SLOW_MARKER_EXPR, NOTEBOOK_MARKER_EXPR)

# Test modules excluded from the broad/release/rc pytest sweeps.
#
# Empty since 0.4.20. The two multi-area modules were excluded in d4e3f72
# because they referenced functions that did not exist yet
# (synaptic_resonance_source, spectrolaminar_similarity). Those symbols are now
# part of jaxfne.fields and both modules pass, so the exclusion was stale and
# has been retired. Adding an entry here removes a test module from every
# blocking gate, so it requires a stated, checkable reason.
BROAD_PYTEST_IGNORE: list[str] = []

# Notebook execution tests only; scoped paths avoid collecting the full 3800+
# test tree before the notebook sweep (Windows kernel/zmq stability under load).
NOTEBOOK_PYTEST_TARGETS = [
    "tests/test_neuronal_tensor_notebook_execution.py",
    "tests/test_notebook_execution_suite.py",
    "tests/test_suite_no1_notebook_execution.py",
    "tests/test_suite_no4_notebook_execution.py",
]

RELEASE_EXAMPLES = [
    "examples/00_minimal_column.py",
    "examples/01_source_field_manifest.py",
    "examples/01_generalized_readout_smoke.py",
    "examples/02_generalized_vis_smoke.py",
    "examples/02_omission_scaffold.py",
    "examples/03_objective_and_tune_smoke.py",
    "examples/04_blackbox_tuning_loop.py",
    "examples/05_dataset_bridge_manifest.py",
    "examples/06_edge_list_recurrent_backend.py",
    "examples/07_jaxley_trace_bridge.py",
    "examples/00_generalized_izhikevich_3d_smoke.py",
    "examples/02_spectrolaminar_oddball_scaffold.py",
    "examples/03_jaxley_bridge_smoke.py",
    "examples/05_network_100_ei_multimodal.py",
    "examples/v031_single_izhikevich_neuron.py",
    "examples/v032_single_neuron_parameter_sweep.py",
    "examples/v033_two_neuron_ei_multimodal.py",
    "examples/08_neuronal_tensor_first.py",
    "examples/10_jdna_growth_ladder.py",
]

CHECK_FAMILIES = {
    "environment_parity",
    "junit_parity",
    "compileall",
    "pytest_dev",
    "pytest_docs",
    "lint_ruff",
    "docs_language_audit",
    "notebook_grammar_audit",
    "vocabulary_audit",
    "docs_orphans_check",
    "doc_code_integrity_audit",
    "errors_index",
    "docs_figures_check",
    "record_integrity",
    "replication_audit",
    "etude_no_resim",
    "harness_integrity",
    "agent_refs",
    "atlas_inheritance",
    "claim_ledger",
    "memory_hygiene",
    "report_hygiene",
    "release_artifacts",
    "release_freeze",
    "notebooks_assets",
    "release_metadata",
    "tree_size_audit",
    "docs_build_strict",
    "pytest_broad",
    "pytest_lanes",
    "pytest_slow",
    "pytest_notebook",
    "examples_smoke",
    "package_build",
    "twine_check",
    "isolated_wheel_smoke",
    "publication_equivalence",
    # The broad stamp's reuse path: the tests that name a stack file, run after a stamp match.
    "pytest_stack_readers",
    "pytest_impact",
}

RELEASE_CI_GATE_FAMILIES = {
    "compileall",
    "lint_ruff",
    "docs_language_audit",
    "notebook_grammar_audit",
    "docs_orphans_check",
    "doc_code_integrity_audit",
    "tree_size_audit",
    "docs_build_strict",
    "pytest_broad",
    "pytest_slow",
    # Release CI on main runs `pytest tests` unfiltered, so it executes the
    # notebook set too. The RC gate must therefore execute it as well.
    "pytest_notebook",
    "examples_smoke",
    "package_build",
    "twine_check",
    "isolated_wheel_smoke",
}

GATE_CHECK_FAMILIES = {
    "dev": {
        "compileall",
        "pytest_dev",
        "docs_language_audit",
        "vocabulary_audit",
        # The dev gate is the quick local check between broad runs, so the
        # audit families below run in it too.
        "record_integrity",
        "replication_audit",
        "etude_no_resim",
        "harness_integrity",
        "agent_refs",
        "errors_index",
    },
    "broad": {
        "compileall",
        "lint_ruff",
        "docs_language_audit",
        "notebook_grammar_audit",
        "vocabulary_audit",
        "docs_orphans_check",
        "doc_code_integrity_audit",
        "errors_index",
        "docs_figures_check",
        "record_integrity",
        "replication_audit",
        "etude_no_resim",
        "harness_integrity",
        "agent_refs",
        "atlas_inheritance",
        "claim_ledger",
        "memory_hygiene",
        "report_hygiene",
        "release_artifacts",
        "release_freeze",
        "notebooks_assets",
        "release_metadata",
        "tree_size_audit",
        "pytest_broad",
        "pytest_lanes",
    },
    "report": {
        "lint_ruff",
        "docs_language_audit",
        "notebook_grammar_audit",
        "vocabulary_audit",
        "docs_orphans_check",
        "doc_code_integrity_audit",
        "errors_index",
        "docs_figures_check",
        "record_integrity",
        "replication_audit",
        "etude_no_resim",
        "harness_integrity",
        "agent_refs",
        "atlas_inheritance",
        "claim_ledger",
        "memory_hygiene",
        "report_hygiene",
        "release_artifacts",
        "release_freeze",
        "notebooks_assets",
        "release_metadata",
        "tree_size_audit",
    },
    "docs": {
        "pytest_docs",
        "docs_language_audit",
        "notebook_grammar_audit",
        "vocabulary_audit",
        "docs_orphans_check",
        "doc_code_integrity_audit",
        "tree_size_audit",
    },
    "release": {
        "compileall",
        "lint_ruff",
        "docs_language_audit",
        "notebook_grammar_audit",
        "vocabulary_audit",
        "docs_orphans_check",
        "doc_code_integrity_audit",
        "errors_index",
        "docs_figures_check",
        "record_integrity",
        "replication_audit",
        "etude_no_resim",
        "harness_integrity",
        "agent_refs",
        "atlas_inheritance",
        "claim_ledger",
        "memory_hygiene",
        "report_hygiene",
        "release_artifacts",
        "release_freeze",
        "notebooks_assets",
        "release_metadata",
        "tree_size_audit",
        "docs_build_strict",
        "pytest_broad",
        "pytest_lanes",
        "pytest_slow",
        "pytest_notebook",
        "examples_smoke",
    },
    "impact": {"pytest_impact"},
    "rc": {
        "environment_parity",
        "junit_parity",
        "compileall",
        "lint_ruff",
        "docs_language_audit",
        "notebook_grammar_audit",
        "vocabulary_audit",
        "docs_orphans_check",
        "doc_code_integrity_audit",
        "errors_index",
        "docs_figures_check",
        "record_integrity",
        "replication_audit",
        "etude_no_resim",
        "harness_integrity",
        "agent_refs",
        "atlas_inheritance",
        "claim_ledger",
        "memory_hygiene",
        "report_hygiene",
        "release_artifacts",
        "release_freeze",
        "notebooks_assets",
        "release_metadata",
        "tree_size_audit",
        "docs_build_strict",
        "pytest_broad",
        "pytest_lanes",
        "pytest_slow",
        "pytest_notebook",
        "examples_smoke",
        "package_build",
        "twine_check",
        "isolated_wheel_smoke",
    },
}


# --- Observed execution ledger -------------------------------------------------
#
# The RC attestation records what was *observed to execute*, never what was
# declared. Every check family accumulates one record carrying the fields the
# authorization contract requires: family, command, started, completed,
# exit_code, status, evidence. A family that is declared but never executed
# simply has no record, and therefore cannot appear in observed_pass_families.

ATTESTATION_SCHEMA: str = "jaxfne.rc_gate_attestation.v2"

# Untracked by design: an attestation that lives in the tree changes the SHA it
# attests to. See .gitignore (artifacts/attestations/).
DEFAULT_ATTESTATION_PATH = ROOT / "artifacts" / "attestations" / "rc_gate_attestation.json"

_OBSERVATIONS: dict[str, dict] = {}


def _utcnow() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def reset_observations() -> None:
    """Clear the observed-execution ledger (used by tests)."""
    _OBSERVATIONS.clear()


def record_execution(
    family: str,
    argv: list[str],
    started: str,
    completed: str,
    exit_code: int,
) -> None:
    """Append one observed command result to ``family``'s record."""
    rec = _OBSERVATIONS.get(family)
    if rec is None:
        rec = {
            "family": family,
            "command": "",
            "commands": [],
            "started": started,
            "completed": completed,
            "exit_code": 0,
            "status": "PASS",
            "evidence": [],
        }
        _OBSERVATIONS[family] = rec
    joined = " ".join(argv)
    rec["commands"].append({"argv": list(argv), "exit_code": int(exit_code)})
    rec["completed"] = completed
    rec["command"] = (
        joined
        if len(rec["commands"]) == 1
        else f"{len(rec['commands'])} commands; first: {' '.join(rec['commands'][0]['argv'])}"
    )
    rec["evidence"].append(f"{started} -> {completed} exit={int(exit_code)}: {joined}")
    if int(exit_code) != 0:
        rec["exit_code"] = int(exit_code)
        rec["status"] = "FAIL"


def record_reuse(family: str, reuse: dict) -> None:
    """Record ``family`` as executed on Release CI for this tree, not by a local run.

    The record names the CI run and tree it rests on. The reconciler reads it like any
    successful execution; ``reused_from`` shows that no local run produced it.
    """
    run_id, tree = reuse["run_id"], reuse["tree_sha"]
    workflow = reuse["workflow"]
    _OBSERVATIONS[family] = {
        "family": family,
        "command": f"reused from {workflow} run {run_id} (tree {tree})",
        "commands": [
            {"argv": ["reused", workflow, f"run={run_id}", f"tree={tree}"], "exit_code": 0}
        ],
        "started": reuse["created"],
        "completed": reuse["updated"],
        "exit_code": 0,
        "status": "PASS",
        "evidence": [
            f"reused: {workflow} run {run_id} concluded success on tree {tree}; "
            f"JUnit {', '.join(reuse['junit'])}"
        ],
        "reused_from": {
            "workflow": workflow,
            "run_id": run_id,
            "head_sha": reuse["head_sha"],
            "tree_sha": tree,
        },
    }


def observed_pass_families() -> set[str]:
    """Families with at least one executed command and no non-zero exit."""
    return {
        rec["family"]
        for rec in _OBSERVATIONS.values()
        if rec["status"] == "PASS" and rec["exit_code"] == 0 and rec["commands"]
    }


def _kill_group(proc: subprocess.Popen) -> None:
    """Stop the step's process group (SIGTERM, then SIGKILL) and reap the child.

    The group holds pytest-xdist workers, which a kill of the direct child leaves running.
    """
    if os.name != "posix":
        proc.kill()
        proc.wait()
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=10)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def _run_capped(cmd: list[str], *, cwd: Path, env: dict[str, str]) -> int:
    """Run ``cmd`` in its own process group; return its exit code, or 124 past the cap.

    On POSIX, SIGTERM and SIGHUP to the gate stop the group before the gate exits, so a
    task stop or a closed terminal leaves no pytest tree behind.
    """
    children: list[subprocess.Popen] = []

    def _stop(signum, frame):
        for child in children:
            _kill_group(child)
        raise SystemExit(128 + signum)

    previous: dict[int, object] = {}
    if os.name == "posix" and threading.current_thread() is threading.main_thread():
        for name in ("SIGTERM", "SIGHUP"):
            sig = getattr(signal, name)
            previous[sig] = signal.signal(sig, _stop)
    try:
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, start_new_session=True)
        children.append(proc)
        try:
            return proc.wait(timeout=GATE_STEP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            print(
                f"TIMEOUT: {' '.join(cmd)} ran past {GATE_STEP_TIMEOUT_S:g} s "
                "(JAXFNE_GATE_STEP_TIMEOUT_S); killed its process group",
                flush=True,
            )
            _kill_group(proc)
            return TIMEOUT_RC
        except BaseException:
            _kill_group(proc)
            raise
    finally:
        for sig, handler in previous.items():
            if handler is not None:  # signal.signal(sig, None) raises TypeError
                signal.signal(sig, handler)


def _run(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    family: str | None = None,
) -> None:
    print("+", " ".join(cmd), flush=True)
    started = _utcnow()
    returncode = _run_capped(cmd, cwd=cwd or ROOT, env=env or PYTEST_ENV)
    completed = _utcnow()
    if family is not None:
        if family not in CHECK_FAMILIES:
            raise RuntimeError(f"Unknown check family {family!r}; add it to CHECK_FAMILIES")
        record_execution(family, cmd, started, completed, returncode)
    if returncode != 0:
        raise subprocess.CalledProcessError(returncode, cmd)


# --- Shared CI-owned checks ----------------------------------------------------
#
# RELEASE_EXAMPLES and the isolated-wheel smoke body below are owned here.
# .github/workflows/release_ci.yml and scripts/release_rehearsal.sh must call the ``examples`` / ``wheel-smoke``
# gates instead of carrying their own copies.


def wheel_smoke_code(expected_version: str) -> str:
    """Canonical isolated-wheel smoke program.

    Union of the bodies formerly in ci.yml, release_ci.yml,
    release_rehearsal.sh and gate_rc: every assertion each of them ran.
    The emitter/field spellings are the values construct realizes for the
    bare calls (``cortical_eig`` is the only accepted preset; the field keys
    accept only these values), so they pin the declaration, not new physics.
    """
    return (
        "from pathlib import Path\n"
        "import json, jaxfne as jtfne\n"
        "assert jtfne.__file__ is not None, 'jaxfne.__file__ is None'\n"
        "_pkg_file = Path(jtfne.__file__).resolve()\n"
        "assert ('site-packages' in _pkg_file.parts or 'dist-packages' in _pkg_file.parts)"
        f" and not _pkg_file.is_relative_to(Path({str(ROOT.resolve())!r}) / 'jaxfne'),"
        " f'Not in site-packages: {_pkg_file}'\n"
        f"assert jtfne.__version__ == {expected_version!r},"
        f" f'version={{jtfne.__version__}}, expected {expected_version}'\n"
        "cfg = (jtfne.configuration()\n"
        "    .network(n=8).emitter(family='izhikevich', preset='cortical_eig')\n"
        "    .field(domain='laminar_column', conductivity='proxy',\n"
        "           boundary='mean_zero_neumann', gauge='mean_zero')\n"
        "    .probe(name='lp', n_contacts=8))\n"
        "model = jtfne.construct(cfg)\n"
        "signals = model.simulate(jtfne.simulation(duration_ms=10.0, dt_ms=0.1, seed=0))\n"
        "readouts = model.compute_readout(signals, [jtfne.readout_spec('r', 'spike_rate_hz')])\n"
        "manifest = model.manifest(signals, readouts)\n"
        "json.dumps(manifest, allow_nan=False)\n"
        "assert manifest['physical_amplitude_calibrated'] is False\n"
        "print('wheel smoke OK:', jtfne.__version__)\n"
    )


def _local_package_version() -> str:
    """Expected wheel version, read from the tree (pyproject, not the env)."""
    import tomllib

    with open(ROOT / "pyproject.toml", "rb") as fh:
        return str(tomllib.load(fh)["project"]["version"])


def run_release_examples() -> None:
    """Run every RELEASE_EXAMPLES entry (family ``examples_smoke``)."""
    for example in RELEASE_EXAMPLES:
        _run([sys.executable, example], family="examples_smoke")
        print(f"PASS: {example}", flush=True)


def run_isolated_wheel_smoke(
    venv_python: str | Path, expected_version: str, *, cwd: str | Path
) -> None:
    """Run the canonical wheel smoke in ``venv_python`` (family ``isolated_wheel_smoke``).

    ``cwd`` must hold no importable ``jaxfne`` package: ``python -c`` puts it
    at the front of ``sys.path``, which would shadow the installed wheel the
    ``site-packages`` assertion guards against.
    """
    isolated_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    isolated_env["PYTHONIOENCODING"] = "utf-8"
    isolated_env["PYTHONUTF8"] = "1"
    # The PYTEST_ENV defaults: CPU and no GPU preallocation unless the caller sets them.
    isolated_env.setdefault("JAX_PLATFORMS", "cpu")
    isolated_env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    print("+ Running isolated wheel smoke simulation...", flush=True)
    _run(
        [str(venv_python), "-c", wheel_smoke_code(expected_version)],
        cwd=Path(cwd),
        env=isolated_env,
        family="isolated_wheel_smoke",
    )


def gate_examples() -> None:
    """The RELEASE_EXAMPLES smoke list only (CI calls this; it owns the list)."""
    run_release_examples()


def gate_wheel_smoke(
    venv_python: str | None = None, expected_version: str | None = None
) -> None:
    """Run the canonical wheel smoke in an existing venv (CI calls this)."""
    if not venv_python:
        raise RuntimeError("wheel-smoke needs --venv-python <path to the venv python>")
    version = expected_version or _local_package_version()
    with tempfile.TemporaryDirectory(prefix="jaxfne_wheel_smoke_cwd_") as tmp_cwd:
        run_isolated_wheel_smoke(venv_python, version, cwd=tmp_cwd)


def gate_dev() -> None:
    _run(
        [sys.executable, "-m", "compileall", "-q", "jaxfne", "tests", "scripts", "examples"],
        family="compileall",
    )
    _run(
        [
            sys.executable,
            "-m",
            "pytest",
            *DEV_PYTEST_TARGETS,
            "-q",
            "-m",
            "not slow and not release",
            "--tb=short",
            *PYTEST_XDIST_ARGS,
        ],
        family="pytest_dev",
    )
    _run(
        [sys.executable, "scripts/audit_public_docs_language.py", "--check"],
        family="docs_language_audit",
    )
    _run([sys.executable, "scripts/audit_vocabulary.py", "--check"], family="vocabulary_audit")
    # The audit families in the dev set run here, from AUDIT_STEPS (the commands' one owner).
    for family, cmd in AUDIT_STEPS:
        if family in DEV_AUDIT_FAMILIES:
            _run(cmd, family=family)


# Audit families the dev gate runs from AUDIT_STEPS (the docs-language and vocabulary
# audits run above with the dev gate's own ordering).
DEV_AUDIT_FAMILIES = (
    "record_integrity",
    "replication_audit",
    "etude_no_resim",
    "harness_integrity",
    "agent_refs",
    "errors_index",
)


# The audit checks the broad gate runs before its pytest sweep, owned here and
# shared with the report and docs gates. Order matters only for readability.
AUDIT_STEPS: list[tuple[str, list[str]]] = [
    ("lint_ruff", [sys.executable, "-m", "ruff", "check", "jaxfne/"]),
    (
        "lint_ruff",
        [
            sys.executable,
            "-m",
            "ruff",
            "check",
            "scripts/",
            "tests/",
            "examples/",
            "--select",
            "E711,E712,E721,E722,F601,F632,F811,F821,F823,F402,F401,F841,E741,E402,F541",
        ],
    ),
    (
        "docs_language_audit",
        [sys.executable, "scripts/audit_public_docs_language.py", "--check"],
    ),
    (
        "notebook_grammar_audit",
        [sys.executable, "scripts/audit_notebook_grammar.py", "--check"],
    ),
    ("vocabulary_audit", [sys.executable, "scripts/audit_vocabulary.py", "--check"]),
    ("docs_orphans_check", [sys.executable, "scripts/check_docs_orphans.py"]),
    (
        "doc_code_integrity_audit",
        [sys.executable, "scripts/audit_doc_code_integrity.py", "--check"],
    ),
    ("errors_index", [sys.executable, "scripts/generate_errors_index.py", "--check"]),
    (
        "docs_figures_check",
        [sys.executable, "scripts/build_docs_assets.py", "--docs-figures-check"],
    ),
    ("tree_size_audit", [sys.executable, "scripts/check_tree_size.py", "--check"]),
    ("record_integrity", [sys.executable, "scripts/check_record_integrity.py", "--check"]),
    (
        "replication_audit",
        [sys.executable, "scripts/check_replications.py", "--check"],
    ),
    (
        "etude_no_resim",
        [sys.executable, "scripts/gate_etude_no_resim.py", "--check"],
    ),
    (
        "harness_integrity",
        [sys.executable, "scripts/harness/check_harness_integrity.py"],
    ),
    ("agent_refs", [sys.executable, "scripts/harness/check_agent_refs.py"]),
    ("atlas_inheritance", [sys.executable, "scripts/check_atlas_inheritance.py"]),
    ("claim_ledger", [sys.executable, "scripts/check_claim_ledger_055.py"]),
    ("memory_hygiene", [sys.executable, "scripts/harness/check_memory_hygiene.py"]),
    ("report_hygiene", [sys.executable, "scripts/report_hygiene_check.py"]),
    (
        "release_artifacts",
        [
            sys.executable,
            "scripts/release/validate_release_artifacts.py",
            "--version",
            _local_package_version(),
            "--allow-missing-dist",
        ],
    ),
    ("release_freeze", [sys.executable, "scripts/release/assert_release_freeze.py"]),
    (
        "notebooks_assets",
        [sys.executable, "scripts/audit_notebooks_and_assets.py", "--check"],
    ),
    (
        "release_metadata",
        [sys.executable, "scripts/sync_release_metadata.py"],
    ),
]

# The documentation subset: what a docs edit needs checked before pushing.
DOCS_AUDIT_FAMILIES = {
    "docs_language_audit",
    "notebook_grammar_audit",
    "vocabulary_audit",
    "docs_orphans_check",
    "doc_code_integrity_audit",
    "docs_figures_check",
    "tree_size_audit",
}


def gate_report() -> None:
    """The audit checks only: a gate status report without the pytest sweeps."""
    for family, cmd in AUDIT_STEPS:
        _run(cmd, family=family)


def gate_docs() -> None:
    """Quick docs gate: the documentation subset of the audit checks, then the prose hygiene tests."""
    for family, cmd in AUDIT_STEPS:
        if family in DOCS_AUDIT_FAMILIES:
            _run(cmd, family=family)
    _run(
        [sys.executable, "-m", "pytest", "tests/test_public_docs_hygiene.py", "-q", "--tb=short"],
        family="pytest_docs",
    )


# --- Paper-lane pytest sweeps (family ``pytest_lanes``) -------------------------
#
# ``testpaths`` is ``tests`` only, so the lane tests under PAPER_LANES_DIR ran in
# no gate. Each lane runs in its own pytest process: caminos enables jax x64 at
# import, and a pcl guard aborts a shared collection.
PAPER_LANES_DIR = "artifacts/etudes/papers"

# Lanes that fail, keyed by lane folder, with the summary line that showed it. A
# listed lane that still fails is printed as skipped; a listed lane that passes
# fails the family (stale entry), so an entry cannot outlive its fault.
LANE_PYTEST_KNOWN_FAILING: dict[str, str] = {}


def discover_pytest_lanes() -> list[str]:
    """Lane folders: directories under PAPER_LANES_DIR holding a tracked ``test_*.py`` at any depth."""
    lanes: set[str] = set()
    prefix = PAPER_LANES_DIR + "/"
    for path in _git_out("ls-files", "--", PAPER_LANES_DIR).splitlines():
        if not path.startswith(prefix):
            continue
        parts = path[len(prefix) :].split("/")
        if len(parts) >= 2 and parts[-1].startswith("test_") and parts[-1].endswith(".py"):
            lanes.add(parts[0])
    return sorted(lanes)


# Lanes whose tests run under xdist (profiled 2026-10-27: pcl 542 s serial, 121 s with
# xdist; caminos 247 s, 65 s; both pass the same tests). Short lanes stay serial, where
# worker start-up would cost more than it saves. wacongne2012 passes in 1681 s on 4 workers
# (2026-12-25, busy host) and ran past the 3600 s step cap when serial.
XDIST_LANES = {"pcl", "caminos", "wacongne2012"}


def _lane_argv(lane: str) -> list[str]:
    return [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        *(PYTEST_XDIST_ARGS if lane in XDIST_LANES else []),
        f"{PAPER_LANES_DIR}/{lane}",
    ]


def _run_lane(lane: str) -> int:
    """Run one lane in its own pytest process; return its exit code."""
    cmd = _lane_argv(lane)
    print("+", " ".join(cmd), flush=True)
    return _run_capped(cmd, cwd=ROOT, env=PYTEST_ENV)


def gate_pytest_lanes(lanes: list[str] | None = None) -> None:
    """One pytest process per paper lane (family ``pytest_lanes``).

    ``lanes`` selects some lanes by folder name; the default is every discovered lane,
    which is what the broad gate runs. An unknown name raises before any lane runs.

    Exit code 5 (no tests collected) fails: a lane is discovered only when it holds a
    tracked ``test_*.py``, so collecting nothing hides its tests. A known-failing lane
    that still fails is recorded in the ledger as exit 0 and named in its printed SKIP
    line; one that passes or collects nothing is a stale entry and fails the family.
    """
    known = discover_pytest_lanes()
    if not known:
        now = _utcnow()
        record_execution("pytest_lanes", ["git", "ls-files", "--", PAPER_LANES_DIR], now, now, 1)
        raise RuntimeError(f"no paper lanes discovered under {PAPER_LANES_DIR}")
    selected = known if lanes is None else list(lanes)
    if not selected:
        raise ValueError("no paper lanes selected")
    unknown = sorted(set(selected) - set(known))
    if unknown:
        raise ValueError(f"unknown paper lane(s) {unknown}; known lanes: {known}")
    failures: list[str] = []
    for lane in selected:
        argv = _lane_argv(lane)
        started = _utcnow()
        rc = _run_lane(lane)
        completed = _utcnow()
        known_reason = LANE_PYTEST_KNOWN_FAILING.get(lane)
        if known_reason is not None and rc in (0, 5):
            failures.append(f"{lane}: listed in LANE_PYTEST_KNOWN_FAILING but passes (stale entry)")
            print(f"FAIL lane {lane}: stale LANE_PYTEST_KNOWN_FAILING entry", flush=True)
            record_execution("pytest_lanes", argv, started, completed, 1)
        elif known_reason is not None and rc == 1:
            print(f"SKIP known-failing lane {lane} (rc={rc}): {known_reason}", flush=True)
            record_execution("pytest_lanes", argv, started, completed, 0)
        elif rc == 0:
            print(f"PASS lane {lane} (rc=0)", flush=True)
            record_execution("pytest_lanes", argv, started, completed, 0)
        else:
            failures.append(f"{lane}: rc={rc}" + (" (no tests collected)" if rc == 5 else ""))
            print(f"FAIL lane {lane} (rc={rc})", flush=True)
            record_execution("pytest_lanes", argv, started, completed, rc)
    if failures:
        raise RuntimeError("pytest_lanes failed: " + "; ".join(failures))


# --- Code-tree stamp (broad CLI only) ------------------------------------------
#
# A passing ``broad`` run writes a stamp keyed by the tree it tested: the index entries of every
# tracked path except the six stack files, the interpreter, and no modified or untracked file
# outside those six. The next ``broad`` whose key matches runs the report audits and the tests
# that name a stack file (their results depend on the stacks, which are excluded from the key).
# Any doubt runs everything: no stamp, an unreadable or mismatched stamp, a dirty tree, no git
# answer, or no stack-reading test. Direct calls (release, rc, tests) never read or write the stamp.

BROAD_STAMP_SCHEMA = "jaxfne.broad_gate_stamp.v1"
# The owner's state files. Edits to them do not change the key; the tests that read them rerun.
STAMP_STATE_FILES = (
    "artifacts/todo_stack.md",
    "artifacts/open_stack.md",
    "artifacts/state.md",
    "artifacts/memory.md",
    "artifacts/goal_stack.md",
    "artifacts/fact_stack.md",
)


def _stamp_pathspec() -> list[str]:
    """Every tracked path, minus the exact state files (exclude magic, same in key and dirty check)."""
    return [".", *(f":(exclude){path}" for path in STAMP_STATE_FILES)]


def _stack_reader_tests() -> list[str]:
    """Tracked .py files under tests/ that name a stack file, found by git grep at run time."""
    args = [arg for path in STAMP_STATE_FILES for arg in ("-e", Path(path).name)]
    try:
        out = _git_out("grep", "-l", "-F", *args, "--", "tests")
    except (OSError, subprocess.CalledProcessError):  # git grep exits 1 when nothing matches
        return []
    return sorted(line for line in out.splitlines() if line.endswith(".py"))


def broad_stamp_path() -> Path:
    """Gitignored (artifacts/_temp/): the receipt of the last passing ``broad`` run."""
    return ROOT / "artifacts" / "_temp" / "broad_gate_stamp.json"


def _installed_versions() -> str:
    """Installed distributions as sorted ``name==version`` lines (a dependency upgrade changes the key)."""
    from importlib import metadata

    return "\n".join(
        sorted({f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions()})
    )


def _interpreter_id() -> str:
    return f"{sys.version}\n{sys.executable}\n{_installed_versions()}"


def _code_tree_key() -> str | None:
    """sha256 over the tracked tree's index entries (minus the state files) and the interpreter; None if git cannot say."""
    try:
        listing = _git_out("ls-files", "-s", "--", *_stamp_pathspec())
    except (OSError, subprocess.CalledProcessError):
        return None
    digest = hashlib.sha256()
    digest.update(listing.encode("utf-8"))
    digest.update(b"\n" + _interpreter_id().encode("utf-8"))
    return digest.hexdigest()


def _tree_dirty() -> str | None:
    """None when no tracked or untracked file outside the state files differs; otherwise why not."""
    try:
        out = _git_out(
            "status", "--porcelain", "--untracked-files=all", "--", *_stamp_pathspec()
        )
    except (OSError, subprocess.CalledProcessError) as e:
        return f"git status failed ({e})"
    if out:
        return f"modified or untracked files outside the state files ({out.splitlines()[0].strip()})"
    return None


def _stamp_mismatch(key: str) -> str | None:
    """None when the stamp on disk is a readable broad stamp for ``key``; otherwise why not."""
    path = broad_stamp_path()
    if not path.is_file():
        return "no broad stamp"
    try:
        data = _json_loads_strict(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return f"unreadable broad stamp ({e})"
    if not isinstance(data, dict) or data.get("schema") != BROAD_STAMP_SCHEMA:
        return "broad stamp has an unknown schema"
    if data.get("key") != key:
        return "the code tree changed since the stamp was written"
    return None


def _write_broad_stamp(key: str) -> Path:
    path = broad_stamp_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = {
        "schema": BROAD_STAMP_SCHEMA,
        "key": key,
        "written_utc": _utcnow(),
        "head": _git_out("rev-parse", "HEAD"),
    }
    path.write_text(json.dumps(stamp, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path


def _run_or_reuse(family: str, cmd: list[str], reuse: dict | None) -> None:
    """Run one pytest sweep, or record it as executed on Release CI when ``reuse`` covers it."""
    if reuse is not None and family in RELEASE_CI_REUSABLE_FAMILIES:
        record_reuse(family, reuse)
        print(
            f"+ {family}: reused from {RELEASE_CI_WORKFLOW} run {reuse['run_id']} "
            f"(tree {reuse['tree_sha']}); not rerun here",
            flush=True,
        )
        return
    _run(cmd, family=family)


def gate_broad(*, stamp: str | None = None, reuse: dict | None = None) -> None:
    """The broad gate: report audits, the broad pytest sweep, then the paper lanes.

    ``stamp`` is for the ``broad`` CLI only. None (release, rc, direct calls) reads and writes
    no stamp. "reuse" runs the report audits and the stack-reading tests when the stamp matches
    the tree (family ``pytest_stack_readers``). "force"
    (--no-stamp) runs everything. A full run in a clean tree writes the stamp.
    ``reuse`` is the Release CI evidence the rc gate found (see ``_release_ci_reuse``).
    """
    key = dirty = None
    if stamp is not None:
        key = _code_tree_key()
        dirty = _tree_dirty()
    if stamp == "reuse":
        block = dirty or ("code-tree key unavailable" if key is None else _stamp_mismatch(key))
        stack_tests = _stack_reader_tests() if block is None else []
        if block is None and not stack_tests:
            block = "no tracked test file names a stack file"
        if block is None:
            print(
                f"+ broad stamp reused: code-tree key {key} matches a passing broad run; "
                f"running the report audits and {len(stack_tests)} stack-reading test file(s)",
                flush=True,
            )
            gate_report()
            _run(
                [sys.executable, "-m", "pytest", *stack_tests, "-q", "-m", BROAD_MARKER_EXPR,
                 "--tb=short", "-rs"],
                family="pytest_stack_readers",
            )
            return
        print(f"+ broad stamp not reused: {block}; running the full broad gate", flush=True)
    _run(
        [sys.executable, "-m", "compileall", "-q", "jaxfne", "tests", "scripts", "examples"],
        family="compileall",
    )
    gate_report()
    # Per-node evidence: each sweep writes JUnit into the gitignored
    # artifacts/attestations/ dir (same provenance home as the RC
    # attestation) so RC outcomes can be compared node-by-node against
    # blocking CI JUnit via scripts/compare_pytest_junit.py. `-rs`
    # keeps skip/xfail reasons in the console log as well.
    junit_dir = ROOT / "artifacts" / "attestations"
    junit_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "tests",
        "-q",
        "-m",
        BROAD_MARKER_EXPR,
        "--tb=short",
        "-rs",
        *PYTEST_XDIST_ARGS,
        f"--junitxml={junit_dir / 'rc-pytest-broad.xml'}",
    ]
    for path in BROAD_PYTEST_IGNORE:
        cmd.extend(["--ignore", path])
    _run_or_reuse("pytest_broad", cmd, reuse)
    gate_pytest_lanes()
    if stamp is not None and key is not None and dirty is None and reuse is None:
        print(f"+ broad stamp written: {_write_broad_stamp(key)}", flush=True)


def gate_release(*, reuse: dict | None = None) -> None:
    gate_broad(reuse=reuse)
    junit_dir = ROOT / "artifacts" / "attestations"
    junit_dir.mkdir(parents=True, exist_ok=True)
    slow_cmd = [
        sys.executable,
        "-m",
        "pytest",
        "tests",
        "-q",
        "-m",
        SLOW_MARKER_EXPR,
        "--tb=short",
        "-rs",
        *PYTEST_XDIST_ARGS,
        f"--junitxml={junit_dir / 'rc-pytest-slow.xml'}",
    ]
    for path in BROAD_PYTEST_IGNORE:
        slow_cmd.extend(["--ignore", path])
    _run_or_reuse("pytest_slow", slow_cmd, reuse)
    notebook_cmd = [
        sys.executable,
        "-m",
        "pytest",
        *NOTEBOOK_PYTEST_TARGETS,
        "-q",
        "-m",
        NOTEBOOK_MARKER_EXPR,
        "--tb=short",
        "-rs",
        f"--junitxml={junit_dir / 'rc-pytest-notebook.xml'}",
    ]
    for path in BROAD_PYTEST_IGNORE:
        notebook_cmd.extend(["--ignore", path])
    _run_or_reuse("pytest_notebook", notebook_cmd, reuse)
    _run([sys.executable, "-m", "mkdocs", "build", "--strict"], family="docs_build_strict")
    run_release_examples()


# --- Release CI evidence for the rc gate (pytest family reuse) ------------------
#
# release_ci.yml runs the unfiltered pytest sweep on a push to main and on dispatch.
# When the run for HEAD passed on this exact tree, its JUnit stands in for the three pytest
# families below and the rc gate does not rerun them. The rc gate still runs the paper lanes
# locally. Any doubt runs the full rc, and the reason is printed.

RELEASE_CI_WORKFLOW = "release_ci.yml"
# The release-test matrix legs in release_ci.yml (tests/test_run_test_gate_stamp_reuse.py pins them).
RELEASE_CI_LEGS = ("3.11", "3.15")
RELEASE_CI_REUSABLE_FAMILIES = ("pytest_broad", "pytest_slow", "pytest_notebook")
RELEASE_CI_RUN_FIELDS = "databaseId,headSha,headBranch,event,status,conclusion,createdAt,updatedAt"


def _gh(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["gh", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def _gh_json(*args: str) -> tuple[object | None, str]:
    """Parsed JSON from one gh call, or (None, why)."""
    try:
        res = _gh(*args)
    except OSError as e:
        return None, f"gh is unavailable ({e})"
    if res.returncode != 0:
        return None, f"gh failed ({res.stderr.strip()})"
    try:
        return _json_loads_strict(res.stdout), ""
    except ValueError as e:
        return None, f"gh printed no JSON ({e})"


def _runs_unfiltered_sweep(run: dict) -> bool:
    """Mirror release_ci.yml: the unfiltered sweep runs on any dispatch, and on a push to main."""
    event = run.get("event")
    return event == "workflow_dispatch" or (event == "push" and run.get("headBranch") == "main")


def _download_release_ci_junit(run_id: str, sha: str) -> list[Path]:
    """Download the run's pytest JUnit into artifacts/attestations/ci-junit/<sha>, cleared first."""
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise RuntimeError(f"{sha!r} is not a full commit SHA")
    target = ROOT / "artifacts" / "attestations" / "ci-junit" / sha
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)
    res = _gh("run", "download", run_id, "--pattern", "pytest-results-*", "--dir", str(target))
    if res.returncode != 0:
        raise RuntimeError(f"gh run download failed ({res.stderr.strip()})")
    found = sorted(target.rglob("pytest-results-*.xml"))
    if not found:
        raise RuntimeError(f"run {run_id} has no pytest-results-*.xml artifact")
    return found


def _test_modules() -> dict[str, str]:
    """Dotted module name -> posix path of each test module; a JUnit classname starts with one of these."""
    found: dict[str, str] = {}
    for path in sorted((ROOT / "tests").rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        found[rel[: -len(".py")].replace("/", ".")] = rel
    return found


def _slow_node_ids() -> frozenset[str]:
    """Node ids of the slow-marked tests, from collection only (no test runs).

    RuntimeError when collection fails or runs past the step cap (rc 124).
    """
    try:
        res = subprocess.run(
            [sys.executable, "-m", "pytest", "tests", "--collect-only", "-q", "-m", "slow", "-p", "no:cacheprovider"],
            cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=False,
            env={**PYTEST_ENV, "JAX_PLATFORMS": "cpu"}, timeout=GATE_STEP_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(
            f"slow-test collection ran past {GATE_STEP_TIMEOUT_S:g} s (rc {TIMEOUT_RC})"
        ) from e
    if res.returncode != 0:
        raise RuntimeError(f"slow-test collection exited {res.returncode}")
    ids = frozenset(
        line.strip() for line in res.stdout.splitlines()
        if re.fullmatch(r"tests/[^\s:]+\.py::\S.*", line.strip())
    )
    if not ids:
        raise RuntimeError("slow-test collection named no node ids")
    return ids


def _node_id_from_junit(classname: str, name: str, modules: dict[str, str]) -> str | None:
    """Pytest node id of a JUnit case: the longest dotted prefix of classname that is a test module, then
    the classes, then the name. None when no test module matches."""
    parts = classname.split(".")
    for k in range(len(parts), 0, -1):
        path = modules.get(".".join(parts[:k]))
        if path is not None:
            return "::".join([path, *parts[k:], name])
    return None


def _junit_key(node_id: str) -> tuple[str, str]:
    """(classname, name) that pytest writes to JUnit for a node id. The inverse of _node_id_from_junit."""
    head, bracket, params = node_id.partition("[")
    path, *scopes = head.split("::")
    func = scopes.pop()
    module = path.removesuffix(".py").replace("/", ".")
    return ".".join([module, *scopes]), func + bracket + params


def _release_family(classname: str, name: str, modules: dict[str, str], slow_keys: frozenset) -> str | None:
    """The reusable family of a JUnit case, or None when no test module matches it.

    Mirrors the gate's expressions: a notebook-target module is pytest_notebook even when slow-marked
    ("slow and not notebook"), a slow-marked case is pytest_slow, every other case is pytest_broad ("not slow").
    """
    node = _node_id_from_junit(classname, name, modules)
    if node is None:
        return None
    if node.split("::", 1)[0] in NOTEBOOK_PYTEST_TARGETS:
        return "pytest_notebook"
    if (classname, name) in slow_keys:
        return "pytest_slow"
    return "pytest_broad"


def _release_ci_junit_problem(paths: list[Path]) -> str | None:
    """None when every matrix leg's JUnit reads, holds test cases, records no failure or error, and holds
    at least one executed case (no <skipped> child) for each family in RELEASE_CI_REUSABLE_FAMILIES.

    A family is read from each case's node id (_release_family). A skipped-only family does not stand in
    for the local sweep; neither does a case that maps to no test module, or a failed slow collection.
    Any returned problem means no reuse: the rc gate runs the families locally.
    """
    names = {p.name for p in paths}
    missing = [
        f"pytest-results-{leg}.xml"
        for leg in RELEASE_CI_LEGS
        if f"pytest-results-{leg}.xml" not in names
    ]
    if missing:
        return f"JUnit missing for {missing}"
    parsed: list[tuple[Path, list]] = []
    for path in paths:
        try:
            root = ET.parse(path).getroot()
        except (ET.ParseError, OSError) as e:
            return f"JUnit {path.name} cannot be read ({e})"
        suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
        for suite in suites:
            for attr in ("errors", "failures"):
                raw = suite.get(attr)
                if raw is None:
                    continue
                try:
                    count = int(raw)
                except ValueError:
                    return f"JUnit {path.name} has non-integer testsuite {attr}={raw!r}"
                if count != 0:
                    return f"JUnit {path.name} testsuite reports {attr}={count}"
        cases = list(root.iter("testcase"))
        if not cases:
            return f"JUnit {path.name} holds no test cases"
        red = sum(1 for c in cases if c.find("failure") is not None or c.find("error") is not None)
        if red:
            return f"JUnit {path.name} records {red} failure(s) or error(s)"
        parsed.append((path, cases))
    try:
        slow_keys = frozenset(_junit_key(node) for node in _slow_node_ids())
    except (OSError, RuntimeError) as e:
        return f"slow-test node ids unavailable ({e})"
    modules = _test_modules()
    for path, cases in parsed:
        executed: set[str] = set()
        for case in cases:
            if case.find("skipped") is not None:
                continue
            classname, name = case.get("classname", ""), case.get("name", "")
            family = _release_family(classname, name, modules, slow_keys)
            if family is None:
                return f"JUnit {path.name} case {classname}::{name} maps to no test module"
            executed.add(family)
        for family in RELEASE_CI_REUSABLE_FAMILIES:
            if family not in executed:
                return f"JUnit {path.name} has no executed {family} case"
    return None


def _release_ci_reuse() -> tuple[dict | None, str]:
    """The Release CI run that stands in for the local pytest sweeps, or (None, why not)."""
    try:
        head = _git_out("rev-parse", "HEAD")
        tree = _git_out("rev-parse", "HEAD^{tree}")
    except (OSError, subprocess.CalledProcessError) as e:
        return None, f"git failed ({e})"
    runs, why = _gh_json(
        "run", "list", "--workflow", RELEASE_CI_WORKFLOW, "--commit", head,
        "--status", "success", "--limit", "1", "--json", RELEASE_CI_RUN_FIELDS,
    )
    if runs is None:
        return None, why
    if not isinstance(runs, list) or not runs or not isinstance(runs[0], dict):
        return None, f"no successful {RELEASE_CI_WORKFLOW} run for HEAD"
    run = runs[0]
    run_id = str(run.get("databaseId", ""))
    if run.get("status") != "completed" or run.get("conclusion") != "success":
        return None, f"run {run_id} concluded {run.get('conclusion')!r}, not 'success'"
    if not _runs_unfiltered_sweep(run):
        return None, (
            f"run {run_id} is a {run.get('event')} run on {run.get('headBranch')!r}; "
            "its pytest sweep is filtered"
        )
    head_sha = str(run.get("headSha", ""))
    if not re.fullmatch(r"[0-9a-f]{40}", head_sha):
        return None, f"run {run_id} has no full head SHA"
    try:
        run_tree = _git_out("rev-parse", f"{head_sha}^{{tree}}")
    except (OSError, subprocess.CalledProcessError):
        return None, f"run {run_id} head {head_sha} is not a local commit"
    if run_tree != tree:
        return None, f"run {run_id} tree {run_tree} differs from HEAD^{{tree}} {tree}"
    if not run.get("createdAt") or not run.get("updatedAt"):
        return None, f"run {run_id} has no timestamps"
    try:
        paths = _download_release_ci_junit(run_id, head_sha)
    except (OSError, RuntimeError) as e:
        return None, str(e)
    problem = _release_ci_junit_problem(paths)
    if problem is not None:
        return None, problem
    reuse = {
        "workflow": RELEASE_CI_WORKFLOW,
        "run_id": run_id,
        "head_sha": head_sha,
        "tree_sha": tree,
        "event": run.get("event"),
        "head_branch": run.get("headBranch"),
        "conclusion": "success",
        "created": run["createdAt"],
        "updated": run["updatedAt"],
        "junit": sorted(p.name for p in paths),
    }
    return reuse, ""


def _reuse_summary(reuse: dict | None) -> dict | None:
    if reuse is None:
        return None
    return {
        **reuse,
        "families": sorted(RELEASE_CI_REUSABLE_FAMILIES),
        # No local RC sweep ran, so there is no RC JUnit for the per-node comparison.
        "skipped_locally": ["junit_parity"],
    }


def gate_rc() -> None:
    """Full Release Candidate verification gate.

    Guarantees the invariant:
        PRE_RELEASE_GATE >= RELEASE_CI_GATE
    for all blocking test and check families.

    Executes:
    0. Release CI reuse, when its run for HEAD passed on this tree: the three pytest
       sweep families are recorded from its JUnit, not rerun (the reason is printed otherwise)
    1. gate_release() (broad + slow + mkdocs strict + release examples)
    2. Isolated package build (wheel and sdist)
    3. Twine check
    4. Isolated virtualenv wheel install and smoke simulation
    5. Clean working tree check
    6. Authoritative machine-readable receipt generation
    """
    print("=== STARTING RELEASE CANDIDATE (RC) GATE ===", flush=True)
    # Precondition, not a test: a missing optional dependency makes modules skip
    # at collection, so their tests produce no node IDs and the gate silently
    # under-covers release CI while still reporting PASS. Checked first so the
    # failure is loud and cheap.
    _run([sys.executable, "scripts/check_environment_parity.py"], family="environment_parity")
    reuse, why = _release_ci_reuse()
    if reuse is None:
        print(f"+ Release CI reuse off: {why}. Running the full RC sweeps.", flush=True)
        gate_release()

        # Per-node RC-vs-CI comparison. gate_release() has just written the three
        # RC JUnit sweeps; this compares every node ID against the blocking CI
        # evidence for this exact commit. Advisory until now, which meant a
        # divergence could pass unread -- a check nobody runs is not a check.
        _run([sys.executable, "scripts/check_junit_parity.py"], family="junit_parity")
    else:
        print(
            f"+ Release CI reuse on: run {reuse['run_id']} (tree {reuse['tree_sha']}) supplies "
            f"{', '.join(sorted(RELEASE_CI_REUSABLE_FAMILIES))}; those sweeps are not rerun",
            flush=True,
        )
        gate_release(reuse=reuse)

    with tempfile.TemporaryDirectory(prefix="jaxfne_rc_dist_") as tmp_dist:
        print(f"+ Building distribution artifacts in {tmp_dist}...", flush=True)
        _run(
            [sys.executable, "-m", "build", "--outdir", tmp_dist, str(ROOT)], family="package_build"
        )

        dist_dir = Path(tmp_dist)
        whls = sorted(dist_dir.glob("*.whl"))
        sdists = sorted(dist_dir.glob("*.tar.gz"))
        if len(whls) != 1:
            raise RuntimeError(
                f"Expected exactly 1 wheel in {tmp_dist}, found {len(whls)}: {[p.name for p in whls]}"
            )
        if len(sdists) != 1:
            raise RuntimeError(
                f"Expected exactly 1 sdist (.tar.gz) in {tmp_dist}, found {len(sdists)}: {[p.name for p in sdists]}"
            )
        print("+ Running twine check on candidate artifacts...", flush=True)
        whl_sdist = [str(whls[0]), str(sdists[0])]
        _run([sys.executable, "-m", "twine", "check", *whl_sdist], family="twine_check")

        candidate_whl = whls[0]

        with tempfile.TemporaryDirectory(prefix="jaxfne_rc_venv_") as tmp_venv:
            print(f"+ Creating isolated test venv in {tmp_venv}...", flush=True)
            _run([sys.executable, "-m", "venv", tmp_venv])

            venv_py = (
                Path(tmp_venv)
                / ("Scripts" if os.name == "nt" else "bin")
                / ("python.exe" if os.name == "nt" else "python")
            )
            print("+ Installing candidate wheel into isolated venv...", flush=True)
            _run(
                [str(venv_py), "-m", "pip", "install", "--upgrade", "pip"],
                family="isolated_wheel_smoke",
            )
            _run(
                [str(venv_py), "-m", "pip", "install", str(candidate_whl)],
                family="isolated_wheel_smoke",
            )

            run_isolated_wheel_smoke(venv_py, _local_package_version(), cwd=tmp_venv)

    attestation = build_rc_attestation(reuse=reuse)
    attestation_out = write_rc_attestation(reuse=reuse, attestation=attestation)
    if attestation["status"] != "PASS":
        raise RuntimeError(
            f"RC GATE FAIL: attestation status={attestation['status']!r}, "
            f"working_tree_clean={attestation['working_tree_clean']!r}, "
            f"pre_release_subsumes_ci={attestation['pre_release_subsumes_ci']!r} "
            f"(written to {attestation_out})"
        )
    print(f"\nRC GATE PASS: attestation written to {attestation_out}", flush=True)


def _git_out(*args: str) -> str:
    res = subprocess.run(
        ["git", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return res.stdout.strip()


def build_rc_attestation(reuse: dict | None = None) -> dict:
    """Assemble the RC attestation strictly from observed execution results.

    Nothing here is asserted as a literal: ``observed_pass_families`` is derived
    from the execution ledger, ``pre_release_subsumes_ci`` is derived from that
    set, and ``status`` is derived from both. A family that was declared but
    never executed has no ledger record and therefore cannot appear. A family
    reused from Release CI has a record that names its run and tree
    (``reused_from``); ``release_ci_reuse`` names the run for the whole gate.
    """
    families = [_OBSERVATIONS[k] for k in sorted(_OBSERVATIONS)]
    observed = observed_pass_families()
    subsumes = RELEASE_CI_GATE_FAMILIES.issubset(observed)
    all_passed = all(rec["status"] == "PASS" for rec in families)
    working_tree_clean = not bool(_git_out("status", "--porcelain"))
    return {
        "schema": ATTESTATION_SCHEMA,
        "gate": "rc",
        "commit_sha": _git_out("rev-parse", "HEAD"),
        "tree_sha": _git_out("rev-parse", "HEAD^{tree}"),
        "working_tree_clean": working_tree_clean,
        "timestamp_utc": _utcnow(),
        "required_families": sorted(RELEASE_CI_GATE_FAMILIES),
        "declared_families": sorted(GATE_CHECK_FAMILIES["rc"]),
        "observed_pass_families": sorted(observed),
        "families": families,
        # DERIVED from the ledger, never asserted as a literal.
        "pre_release_subsumes_ci": bool(subsumes),
        "release_ci_reuse": _reuse_summary(reuse),
        "status": "PASS" if (subsumes and all_passed and working_tree_clean) else "FAIL",
    }


def attestation_path() -> Path:
    """Untracked by design: a tracked attestation changes the SHA it attests to."""
    override = os.environ.get("JAXFNE_RC_ATTESTATION")
    return Path(override) if override else DEFAULT_ATTESTATION_PATH


def write_rc_attestation(
    out_path: Path | None = None,
    *,
    reuse: dict | None = None,
    attestation: dict | None = None,
) -> Path:
    out = out_path or attestation_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = attestation if attestation is not None else build_rc_attestation(reuse)
    out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return out


def gate_publication() -> None:
    """The frozen publication record: frozen-path hashes, then Figures 1-7 re-rendered and
    compared pixel-for-pixel with their frozen PNGs, then the repository state snapshot.

    Render and report go under the gitignored ``artifacts/_temp/``, so the tracked
    ``artifacts/publication/equivalence_report.json`` is not rewritten by a gate run.
    """
    for family, cmd in AUDIT_STEPS:
        if family in PUBLICATION_AUDIT_FAMILIES:
            _run(cmd, family=family)
    out = ROOT / "artifacts" / "_temp" / "publication_gate"
    _run(
        [
            sys.executable,
            "scripts/publication_figures/equivalence_gate.py",
            "--render-dir",
            str(out / "render"),
            "--report",
            str(out / "equivalence_report.json"),
        ],
        family="publication_equivalence",
    )
    _run([sys.executable, "scripts/repo_state_snapshot.py"])


# Frozen-path checks the publication gate runs from AUDIT_STEPS.
PUBLICATION_AUDIT_FAMILIES = ("record_integrity", "harness_integrity")


def _changed_files_for_impact(base: str | None = None) -> list[str]:
    """Collect changed repo-relative paths vs ``base`` (or working tree + index vs HEAD)."""
    cmds: list[list[str]] = []
    if base is not None:
        cmds.append(["git", "diff", "--name-only", f"{base}...HEAD"])
    else:
        cmds.append(["git", "diff", "--name-only", "HEAD"])
        cmds.append(["git", "ls-files", "--others", "--exclude-standard"])
    paths: set[str] = set()
    for cmd in cmds:
        proc = subprocess.run(
            cmd,
            cwd=ROOT,
            text=True,
            encoding="utf-8",
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()
            raise RuntimeError(
                f"impact gate git command failed (rc={proc.returncode}): {' '.join(cmd)}"
                + (f": {detail}" if detail else "")
            )
        for line in proc.stdout.splitlines():
            line = line.strip()
            if line:
                paths.add(line)
    return sorted(paths)


_IMPACT_HUB_MODULES = frozenset({"jaxfne", "jaxfne.core", "jaxfne.public_surface"})


def _module_name_for_path(rel_path: Path) -> str | None:
    if rel_path.suffix != ".py":
        return None
    parts = list(rel_path.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts) if parts else None


def _imported_modules(py_file: Path, pkg_parts: list[str]) -> set[str]:
    try:
        tree = ast.parse(py_file.read_text(encoding="utf-8", errors="ignore"))
    except SyntaxError:
        return set()
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                anchor = pkg_parts[: max(0, len(pkg_parts) - (node.level - 1))]
                base = ".".join(anchor)
                if node.module:
                    full = f"{base}.{node.module}" if base else node.module
                    mods.add(full)
                    for alias in node.names:
                        mods.add(f"{full}.{alias.name}")
                elif base:
                    mods.add(base)
                    for alias in node.names:
                        mods.add(f"{base}.{alias.name}")
            elif node.module:
                mods.add(node.module)
                for alias in node.names:
                    mods.add(f"{node.module}.{alias.name}")
    return mods


def _select_impact_tests(changed: list[str]) -> list[str]:
    """Map changed repo-relative paths to impacted ``tests/test_*.py`` files."""
    all_tests = sorted((ROOT / "tests").glob("test_*.py"))
    all_test_rels = [tf.relative_to(ROOT).as_posix() for tf in all_tests]
    all_test_set = set(all_test_rels)

    # Build static AST reverse-import map across jaxfne/ and tests/.
    rev_deps: dict[str, set[str]] = {}
    for base_dir in (ROOT / "jaxfne", ROOT / "tests"):
        if not base_dir.is_dir():
            continue
        for py_file in base_dir.rglob("*.py"):
            rel = py_file.relative_to(ROOT)
            rel_s = rel.as_posix()
            pkg_parts = list(rel.parent.parts)
            for imp in _imported_modules(py_file, pkg_parts):
                rev_deps.setdefault(imp, set()).add(rel_s)

    targets: set[str] = set()
    seed_modules: set[str] = set()
    for rel in changed:
        p = Path(rel)
        if p.parts and p.parts[0] == "tests" and p.name.startswith("test_") and p.suffix == ".py":
            if (ROOT / p).is_file():
                targets.add(rel)
        elif p.suffix == ".py":
            stem = p.stem.lstrip("_")
            for tf, tf_rel in zip(all_tests, all_test_rels):
                if stem and stem in tf.stem:
                    targets.add(tf_rel)
            mod = _module_name_for_path(p)
            if mod:
                seed_modules.add(mod)

        # Structural rules for non-module or harness surfaces.
        if rel.startswith(".github/"):
            targets.update({"tests/test_release_gate_hierarchy.py", "tests/test_run_test_gate_stamp_reuse.py"})
        if rel.startswith("artifacts/"):
            targets.update({
                "tests/test_artifacts_root_layout.py",
                "tests/test_artifacts_tree_degree.py",
                "tests/test_agent_context_hygiene.py",
            })
        if rel == "docs/reference/errors.md" or rel == "scripts/generate_errors_index.py":
            targets.add("tests/test_generate_errors_index.py")
        if rel.startswith("dashboard/"):
            targets.add("tests/test_replications_page.py")
        if rel == "scripts/run_test_gate.py":
            targets.update({
                "tests/test_release_gate_hierarchy.py",
                "tests/test_run_test_gate_stamp_reuse.py",
                "tests/test_gate_docs.py",
            })

    # Reverse-import closure (depth <= 2 inside jaxfne/ avoiding hub modules).
    visited_mods: set[str] = set()
    frontier: list[tuple[str, int]] = [(m, 0) for m in sorted(seed_modules)]
    while frontier:
        mod, depth = frontier.pop(0)
        if mod in visited_mods:
            continue
        visited_mods.add(mod)
        for dep_rel in rev_deps.get(mod, ()):
            if dep_rel in all_test_set:
                targets.add(dep_rel)
            elif dep_rel.startswith("jaxfne/") and depth < 2:
                dep_mod = _module_name_for_path(Path(dep_rel))
                if dep_mod and dep_mod not in _IMPACT_HUB_MODULES and dep_mod not in visited_mods:
                    frontier.append((dep_mod, depth + 1))

    return sorted(t for t in targets if t in all_test_set)


def gate_impact(*, base: str | None = None, list_only: bool = False) -> None:
    """Impact-scoped pytest gate mapping changed files to matching ``tests/test_*.py``."""
    changed = _changed_files_for_impact(base)
    targets = _select_impact_tests(changed)
    selected = targets if targets else list(DEV_PYTEST_TARGETS)
    print(f"+ impact gate: {len(changed)} changed file(s) -> {len(selected)} test file(s)", flush=True)
    if list_only:
        for path in selected:
            print(path)
        return
    _run(
        [sys.executable, "-m", "pytest", *selected, "-q", "--tb=short", *PYTEST_XDIST_ARGS],
        family="pytest_impact",
    )


GATES = {
    "dev": gate_dev,
    "report": gate_report,
    "docs": gate_docs,
    "broad": gate_broad,
    "release": gate_release,
    "rc": gate_rc,
    "release-candidate": gate_rc,
    "publication": gate_publication,
    "examples": gate_examples,
    "impact": gate_impact,
    "paper-lanes": gate_pytest_lanes,
    "wheel-smoke": gate_wheel_smoke,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "gate",
        choices=sorted(GATES),
        help="which validation gate to run",
    )
    parser.add_argument(
        "--venv-python",
        default=None,
        help="venv python for the wheel-smoke gate",
    )
    parser.add_argument(
        "--expected-version",
        default=None,
        help="expected jaxfne version for the wheel-smoke gate (default: pyproject version)",
    )
    parser.add_argument(
        "--lane",
        action="append",
        default=None,
        help="paper-lanes gate only: run this lane folder (repeatable; default: every discovered lane)",
    )
    parser.add_argument(
        "--no-stamp",
        action="store_true",
        help="broad gate only: run every family even when a passing run's stamp matches the code tree",
    )
    parser.add_argument(
        "--base",
        default=None,
        help="impact gate only: git base ref to diff against (default: working tree vs HEAD)",
    )
    parser.add_argument(
        "--list-only",
        action="store_true",
        help="impact gate only: print selected test paths without running pytest",
    )
    args = parser.parse_args(argv)
    if args.lane is not None and args.gate != "paper-lanes":
        parser.error("--lane applies to the paper-lanes gate only")
    if args.no_stamp and args.gate != "broad":
        parser.error("--no-stamp applies to the broad gate only")
    if args.base is not None and args.gate != "impact":
        parser.error("--base applies to the impact gate only")
    if args.list_only and args.gate != "impact":
        parser.error("--list-only applies to the impact gate only")
    if not args.list_only:
        try:
            _git_head = subprocess.check_output(
                ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                text=True,
                encoding="utf-8",
                stderr=subprocess.DEVNULL,
            ).strip()
        except Exception:
            _git_head = "unknown"
        print(f"[gate-provenance] root={ROOT} git_head={_git_head} python={sys.executable}", flush=True)
    if args.gate == "wheel-smoke":
        gate_wheel_smoke(venv_python=args.venv_python, expected_version=args.expected_version)
    elif args.gate == "paper-lanes":
        gate_pytest_lanes(args.lane)
    elif args.gate == "broad":
        gate_broad(stamp="force" if args.no_stamp else "reuse")
    elif args.gate == "impact":
        gate_impact(base=args.base, list_only=args.list_only)
    else:
        GATES[args.gate]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
