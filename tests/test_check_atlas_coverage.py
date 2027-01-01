"""Coverage gate: rows owned by a sealed release may not stay PLANNED."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import re
from pathlib import Path
from artifacts.atlas.manuscript_progression import SIM_ORDER, STAGES, check_progression
from artifacts.atlas.figure_columns import COLUMNS, check_figure_spec
import artifacts.atlas.at01_at06_052 as A
import shutil
import subprocess
import sys
from scripts import check_claim_ledger_055
import math
import jaxfne as J
from artifacts.atlas import g20_genome as G
import numpy as np
import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "check_atlas_coverage", REPO / "scripts" / "check_atlas_coverage.py"
)
cac = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cac)


def _row(rid: str, release: str, candidate: bool) -> dict:
    return {
        "id": rid,
        "sim": f"S{int(rid.split('-')[1])}",
        "requirement": "r",
        "capability": "c",
        "release": release,
        "candidate": candidate,
        "evidence": None,
        "state": "PLANNED",
    }


def _doc(rows: list[dict]) -> dict:
    return {
        "schema": cac.SCHEMA_TAG,
        "states": {s: s for s in cac.KNOWN_STATES},
        "seal_rule": "x",
        "sealed_releases": ["0.5.3"],
        "requirements": rows,
    }


def test_planned_in_sealed_release_fails_candidate_warns(tmp_path):
    doc = _doc(
        [
            _row("AT-07-R1", "0.5.3", candidate=False),  # sealed, not candidate
            _row("AT-07-R4", "0.5.3", candidate=True),  # sealed, candidate
            _row("AT-10-R1", "0.5.5", candidate=False),  # open release
        ]
    )
    path = tmp_path / "cov.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    warnings: list[str] = []
    errors = cac.check(path, tmp_path, warnings)
    assert errors == ["AT-07-R1: PLANNED in sealed release 0.5.3"]
    assert len(warnings) == 1 and warnings[0].startswith("AT-07-R4:")


def test_repository_coverage_valid():
    errors = cac.check(REPO / "artifacts" / "programme" / "coverage" / "atlas_coverage.json", REPO)
    assert errors == []


def test_coverage_rejects_unsafe_evidence_paths_and_directories(tmp_path):
    ev_dir = tmp_path / "subdir"
    ev_dir.mkdir()
    outside = tmp_path.parent / f"{tmp_path.name}_outside.txt"
    outside.write_text("secret", encoding="utf-8")
    link = tmp_path / "escape.txt"
    link.symlink_to(outside)
    try:
        rows = []
        bad_non_planned = [
            ("AT-01-R1", "nul\x00path"),
            ("AT-01-R2", str(outside)),
            ("AT-01-R3", "../escape"),
            ("AT-01-R4", "."),
            ("AT-01-R5", ""),
            ("AT-01-R6", "escape.txt"),
            ("AT-01-R7", "subdir"),
        ]
        for rid, ev in bad_non_planned:
            r = _row(rid, "0.5.5", candidate=False)
            r["state"] = "VALIDATED"
            r["evidence"] = ev
            rows.append(r)
        for rid, ev in [
            ("AT-02-R1", "nul\x00path"),
            ("AT-02-R2", str(outside)),
            ("AT-02-R3", "../escape"),
            ("AT-02-R4", "."),
            ("AT-02-R5", "escape.txt"),
            ("AT-02-R6", "subdir"),
        ]:
            r = _row(rid, "0.5.5", candidate=False)
            r["state"] = "PLANNED"
            r["evidence"] = ev
            rows.append(r)
        path = tmp_path / "cov.json"
        path.write_text(json.dumps(_doc(rows)), encoding="utf-8")
        errors = cac.check(path, tmp_path)
        for rid, _ in bad_non_planned:
            assert any(e.startswith(f"{rid}:") for e in errors), (rid, errors)
        for rid in ("AT-02-R1", "AT-02-R2", "AT-02-R3", "AT-02-R4", "AT-02-R5", "AT-02-R6"):
            assert any(e.startswith(f"{rid}:") for e in errors), (rid, errors)
    finally:
        outside.unlink(missing_ok=True)


def test_coverage_rejects_inverted_and_degenerate_release_ranges(tmp_path):
    r1 = _row("AT-01-R1", "0.5.5-0.5.1", candidate=False)
    r2 = _row("AT-01-R2", "0.5.2-0.5.2", candidate=False)
    r3 = _row("AT-01-R3", "0.5.1-0.5.3", candidate=False)
    path = tmp_path / "cov.json"
    path.write_text(json.dumps(_doc([r1, r2, r3])), encoding="utf-8")
    errors = cac.check(path, tmp_path)
    assert any(e.startswith("AT-01-R1: bad release") for e in errors), errors
    assert any(e.startswith("AT-01-R2: bad release") for e in errors), errors
    assert not any(e.startswith("AT-01-R3:") for e in errors), errors


def test_coverage_handles_bad_utf8_non_dict_root_and_unhashable_id(tmp_path):
    bad_utf8 = tmp_path / "bad_utf8.json"
    bad_utf8.write_bytes(b"\xff\xfe")
    assert any("cannot load" in e for e in cac.check(bad_utf8, tmp_path))

    non_dict = tmp_path / "list.json"
    non_dict.write_text("[]", encoding="utf-8")
    assert any("object" in e for e in cac.check(non_dict, tmp_path))

    r_bad = _row("AT-01-R1", "0.5.5", candidate=False)
    r_bad["id"] = ["unhashable"]
    r_bad["release"] = ["unhashable"]
    r_bad["state"] = ["unhashable"]
    bad_id = tmp_path / "bad_id.json"
    bad_id.write_text(json.dumps(_doc([r_bad])), encoding="utf-8")
    errors = cac.check(bad_id, tmp_path)
    assert any("bad id" in e for e in errors), errors


def test_coverage_rejects_duplicate_json_keys_and_non_finite_constants(tmp_path):
    dup = tmp_path / "dup.json"
    dup.write_text('{"schema": "a", "schema": "b"}', encoding="utf-8")
    assert any("duplicate JSON key" in e for e in cac.check(dup, tmp_path))

    nan = tmp_path / "nan.json"
    nan.write_text('{"schema": NaN}', encoding="utf-8")
    assert any("invalid JSON constant" in e for e in cac.check(nan, tmp_path))

    inf = tmp_path / "inf.json"
    inf.write_text('{"schema": Infinity}', encoding="utf-8")
    assert any("invalid JSON constant" in e for e in cac.check(inf, tmp_path))

    ninf = tmp_path / "ninf.json"
    ninf.write_text('{"schema": -Infinity}', encoding="utf-8")
    assert any("invalid JSON constant" in e for e in cac.check(ninf, tmp_path))


# --- Consolidated from tests/test_atlas_manuscript_progression_055.py ---



_ATLAS_MANUSCRIPT_PROGRESSION_055__ROOT = Path(__file__).resolve().parents[1]


def _outline():
    return [{"stage": n, "sims": list(s)} for n, s in STAGES]


def test_progression_covers_every_coverage_sim_once_in_order():
    rows = json.loads((_ATLAS_MANUSCRIPT_PROGRESSION_055__ROOT / "artifacts/programme/coverage/atlas_coverage.json").read_text())["requirements"]
    sims = {r["sim"] for r in rows if re.fullmatch(r"S\d+", r["sim"])}
    assert sims == set(SIM_ORDER) and len(SIM_ORDER) == len(set(SIM_ORDER)) == 10
    assert SIM_ORDER == tuple(f"S{i}" for i in range(1, 11))


def test_matching_outline_passes_and_swapped_or_missing_fail():
    assert check_progression(_outline()) == []
    swapped = _outline()
    swapped[1], swapped[2] = swapped[2], swapped[1]
    assert check_progression(swapped)
    missing = _outline()
    missing[3]["sims"] = ["S8"]
    assert any("adaptive" in d for d in check_progression(missing))


# --- Consolidated from tests/test_atlas_figure_columns_055.py ---



_ATLAS_FIGURE_COLUMNS_055__ROOT = Path(__file__).resolve().parents[1]
SRC = "artifacts/atlas/results/at10_n20_055.json"


def _atlas_figure_columns_055__spec(cols, src=SRC):
    return {"id": "F", "panels": [{"column": c, "source": src} for c in cols]}


def test_order_is_the_declared_seven():
    assert COLUMNS == (
        "structure", "dynamics", "state_plasticity", "source", "field",
        "observation", "computation",
    )


def test_conforming_subset_passes_and_existing_source_resolves():
    assert check_figure_spec(_atlas_figure_columns_055__spec(["structure", "source", "computation"]), root=_ATLAS_FIGURE_COLUMNS_055__ROOT) == []


def test_out_of_order_unknown_missing_and_empty_are_flagged():
    assert any("out of order" in d for d in check_figure_spec(_atlas_figure_columns_055__spec(["field", "structure"])))
    assert any("unknown column" in d for d in check_figure_spec(_atlas_figure_columns_055__spec(["lfp"])))
    assert any("missing" in d for d in check_figure_spec(_atlas_figure_columns_055__spec(["structure"], "nope.json"), root=_ATLAS_FIGURE_COLUMNS_055__ROOT))
    assert check_figure_spec({"id": "F", "panels": []}) == ["F: no panels"]


# --- Consolidated from tests/test_atlas_at05_isolation_055.py ---



def test_isolation_arm_structure_and_verdict_consistency(monkeypatch):
    monkeypatch.setattr(A, "AT05_ISO_ARMS", {"n4_s7": {"n": 4, "seed": 7}})
    monkeypatch.setattr(A, "AT05_ISO_GAINS", (10.0,))
    out = A.run_at05_isolation()
    arm = out["arms"]["n4_s7"]
    assert arm["isolated"]["within_gain"] == 0.0
    c = arm["coupled"]["10.0"]
    assert c["rel_dev_from_isolated"] == abs(
        c["a_phi_mid_contact"] / arm["isolated"]["a_phi_mid_contact"] - 1.0
    )
    assert c["superposition_holds"] == (c["rel_dev_from_isolated"] <= A.AT05_ISO_REL_TOL)
    assert c["spikes_identical_to_isolated"] == (c["n_spikes"] == arm["isolated"]["n_spikes"])
    assert out["tolerance_predeclared"]["rel_dev"] == 0.01
    # within_gain must reach the field: a strong gain moves it off the isolated twin
    assert c["rel_dev_from_isolated"] > 0.0
    assert arm["isolated"]["a_phi_mid_contact"] != c["a_phi_mid_contact"]


def test_gain_zero_is_the_isolated_twin_of_itself():
    a = A._iso_arm(4, 7, 0.0)
    b = A._iso_arm(4, 7, 0.0)
    assert a == {**b, "within_gain": 0.0}


def test_run_at05_is_unchanged_by_the_isolation_addition():
    assert set(A.AT05_ARMS) == {"n8_s11", "n8_s7", "n4_s7", "n2_s7"}
    assert A.AT05_RATIO_MARGIN == 1e-4


# --- Consolidated from tests/test_claim_ledger_055.py ---


_CLAIM_LEDGER_055__REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_CLAIM_LEDGER_055__REPO_ROOT / "scripts"))



def test_checker_passes_on_repo():
    assert check_claim_ledger_055.main([]) == 0


def test_checker_fails_on_altered_state_in_temp_copy(tmp_path, capsys):
    ledger = tmp_path / "claim_ledger_055.md"
    coverage = tmp_path / "atlas_coverage.json"
    shutil.copyfile(_CLAIM_LEDGER_055__REPO_ROOT / "artifacts" / "programme" / "coverage" / "claim_ledger_055.md", ledger)
    shutil.copyfile(_CLAIM_LEDGER_055__REPO_ROOT / "artifacts" / "programme" / "coverage" / "atlas_coverage.json", coverage)
    text = ledger.read_text(encoding="utf-8")
    target = (
        "| AT-10-R6 | Reduced fast model with very long T | RESULT | VALIDATED | "
        "`artifacts/atlas/results/at10_r6_long_quiet_055.json` | yes | under the tested conditions |"
    )
    altered = target.replace("| RESULT | VALIDATED |", "| RESULT | SUPPORTED |")
    assert target in text and altered != target
    ledger.write_text(text.replace(target, altered), encoding="utf-8", newline="")

    rc = check_claim_ledger_055.main(["--ledger", str(ledger), "--coverage", str(coverage)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "AT-10-R6" in out and "VALIDATED" in out


def test_checker_runs_from_outside_repo_root(tmp_path):
    script = _CLAIM_LEDGER_055__REPO_ROOT / "scripts" / "check_claim_ledger_055.py"
    res = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    assert "claim_ledger_055 VALID" in res.stdout


def test_checker_resolves_relative_cli_overrides_against_cwd():
    script = _CLAIM_LEDGER_055__REPO_ROOT / "scripts" / "check_claim_ledger_055.py"
    cov_dir = _CLAIM_LEDGER_055__REPO_ROOT / "artifacts" / "programme" / "coverage"
    res = subprocess.run(
        [
            sys.executable,
            str(script),
            "--ledger",
            "claim_ledger_055.md",
            "--coverage",
            "atlas_coverage.json",
        ],
        cwd=cov_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    assert "claim_ledger_055 VALID" in res.stdout


def test_claim_ledger_fails_closed_on_malformed_inputs(tmp_path):
    ledger = tmp_path / "ledger.md"
    ledger.write_text(
        "| AT-01-R1 | c | RESULT | VALIDATED | `none` | yes | model produced |\n"
        "| AT-01-R2 | c | RESULT | VALIDATED | `n/a` | yes | model produced |\n",
        encoding="utf-8",
    )
    bad_utf8_cov = tmp_path / "bad_utf8.json"
    bad_utf8_cov.write_bytes(b"\xff\xfe")
    assert any("cannot load" in e for e in check_claim_ledger_055.check(ledger, bad_utf8_cov))

    non_dict_cov = tmp_path / "list.json"
    non_dict_cov.write_text("[]", encoding="utf-8")
    assert any("object" in e for e in check_claim_ledger_055.check(ledger, non_dict_cov))

    bad_utf8_ledger = tmp_path / "bad_ledger.md"
    bad_utf8_ledger.write_bytes(b"\xff\xfe")
    valid_cov = tmp_path / "valid.json"
    valid_cov.write_text(
        json.dumps(
            {
                "requirements": [
                    "not-a-dict",
                    {"id": ["unhashable"], "state": "VALIDATED", "evidence": "x"},
                    {"id": "AT-01-R1", "state": "VALIDATED", "evidence": False},
                    {"id": "AT-01-R1", "state": "VALIDATED", "evidence": "x"},
                    {"id": "AT-01-R2", "state": "VALIDATED", "evidence": "x"},
                ]
            }
        ),
        encoding="utf-8",
    )
    assert any("cannot load" in e for e in check_claim_ledger_055.check(bad_utf8_ledger, valid_cov))

    errors = check_claim_ledger_055.check(ledger, valid_cov)
    assert any("AT-01-R1: non-PLANNED row names no evidence path" in e for e in errors), errors
    assert any("AT-01-R2: non-PLANNED row names no evidence path" in e for e in errors), errors
    assert any("not an object" in e for e in errors), errors
    assert any("invalid coverage id" in e for e in errors), errors
    assert any("duplicate coverage row" in e for e in errors), errors
    assert any("must be str or null" in e for e in errors), errors


def test_claim_ledger_rejects_duplicate_json_keys_and_non_finite_constants(tmp_path):
    ledger = tmp_path / "ledger.md"
    ledger.write_text("", encoding="utf-8")

    dup = tmp_path / "dup.json"
    dup.write_text('{"requirements": [], "requirements": []}', encoding="utf-8")
    assert any("duplicate JSON key" in e for e in check_claim_ledger_055.check(ledger, dup))

    nan = tmp_path / "nan.json"
    nan.write_text('{"requirements": NaN}', encoding="utf-8")
    assert any("invalid JSON constant" in e for e in check_claim_ledger_055.check(ledger, nan))

    inf = tmp_path / "inf.json"
    inf.write_text('{"requirements": Infinity}', encoding="utf-8")
    assert any("invalid JSON constant" in e for e in check_claim_ledger_055.check(ledger, inf))


# --- Consolidated from tests/test_atlas_g20_055.py ---




def test_frozen_genome_equals_its_constants():
    assert json.loads(G.GENOME_PATH.read_text(encoding="utf-8")) == G.genome_dict()


def test_n20_realizes_the_declared_hierarchy():
    g = G.load_g20()
    t = G.develop_n20()
    assert [a.name for a in t.areas] == G.area_names()
    assert all(sum(L.n_neurons for L in a.layers) == G.G20_N_PER_AREA for a in t.areas)
    h = g.area_connection_rules[0]["positions"]
    by_pair = {}
    for c in t.area_connections:
        d = abs(h[c.source_area] - h[c.target_area])
        assert math.isclose(c.probability, G.G20_P_MAX * math.exp(-d / G.G20_DECAY))
        assert math.isclose(c.delay_ms, d * G.G20_TRAVERSAL_MS)
        assert c.probability >= G.G20_P_MIN
        assert c.plastic.w_mech == G.G20_CROSS_GAIN
        by_pair[c.source_area, c.target_area] = c
    assert ("H01", "H02") in by_pair and ("H01", "H20") not in by_pair  # p_min prunes far pairs
    assert t.provenance["development_seed"] == G.G20_DEV_SEED


def test_n20_constructs_with_delayed_cross_area_edges():
    cfg = J.neuronal_tensor_to_configuration(G.develop_n20(), seed=5, duration_ms=10.0, dt_ms=0.5)
    model = J.construct(cfg)
    area = {r["neuron_id"]: r["area"] for r in model.neuron_table()}
    assert len(area) == G.G20_N_AREAS * G.G20_N_PER_AREA
    cross = [e for e in model.edge_table() if area[e["pre"]] != area[e["post"]]]
    assert cross and min(e["delay_steps"] for e in cross) >= 2  # adjacent: 20/19 ms at 0.5 ms


# --- Consolidated from tests/test_atlas_at01_extraction_055.py ---



pytest.importorskip("jaxley")


def test_default_trace_is_unchanged_3_tuple_and_currents_variant_agrees():
    base = J.hh_jaxley_reference_trace(duration_ms=20.0, dt_ms=0.5, current_amplitude=2.0)
    ext = J.hh_jaxley_reference_trace(
        duration_ms=20.0, dt_ms=0.5, current_amplitude=2.0, return_currents=True
    )
    assert len(base) == 3 and len(ext) == 4
    for a, b in zip(base, ext[:3]):
        np.testing.assert_array_equal(a, b)
    cur = ext[3]
    assert set(("I_Na", "I_K", "I_L", "m", "h", "n", "params", "area_cm2")) <= set(cur)
    assert "I_m" not in cur and cur["I_Na"].shape == ext[1].shape


def test_extraction_spans_regimes_and_charge_balance_closes():
    out = A.run_at01_extraction()
    assert out["status"] == "OK" and out["sweep_spans_subthreshold_to_ap"]
    assert out["I_m"]["state"] == "ABSENT"
    for arm in out["arms"].values():
        assert arm["closure_pass"] and arm["closure_rel"] <= A.AT01_CLOSURE_REL_TOL
        assert set(arm["charge_uC_cm2"]) == {"I_Na", "I_K", "I_L"}
    ap = [a for a in out["arms"].values() if a["regime"] == "action_potential"]
    assert ap and all(a["peak_abs_current_mA_cm2"]["I_Na"] > 0.1 for a in ap)


def test_phi_series_follow_the_ionic_current_and_closure_is_tight():
    out = A.run_at01_extraction()
    ap = next(a for a in out["arms"].values() if a["regime"] == "action_potential")
    ph = ap["phi_e_relative"]["2.0"]["phi_rel_t"]
    t, v, i_inj, cur = J.hh_jaxley_reference_trace(
        duration_ms=A.AT01_DURATION_MS, dt_ms=A.DT_MS,
        current_amplitude=ap["current_amplitude"], return_currents=True,
    )
    ion = 1e3 * (cur["I_Na"] + cur["I_K"] + cur["I_L"])
    np.testing.assert_allclose(ph, ion / 2.0, rtol=1e-5, atol=1e-6)
    # regression guard well inside the predeclared 0.10 tolerance
    assert max(a["closure_rel"] for a in out["arms"].values()) < 0.03
