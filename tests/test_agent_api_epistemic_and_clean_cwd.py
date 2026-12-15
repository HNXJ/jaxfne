"""Tests for jaxfne.agent epistemic reconciliation (A4) and clean-CWD execution (A5)."""

from __future__ import annotations

import dataclasses
import subprocess
import sys
from pathlib import Path

import jaxfne as jtfne
from jaxfne import agent
from jaxfne.fields.probes import (
    CalibrationTransform,
    EPISTEMIC_CALIBRATED,
    EPISTEMIC_REDUCED_PHYSICAL,
    EPISTEMIC_RELATIVE_PROXY,
    apply_calibration,
)


def test_agent_observe_tracks_field_epistemic_level():
    cfg = (
        jtfne.configuration()
        .network(name="V1", kind="cortical_column", n=12, cell_types={"E": 0.8, "PV": 0.2})
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann", gauge="mean_zero")
        .probe(name="p", modes=["spikes", "V_m", "CSD", "LFP"])
    )
    run = agent.simulate(cfg, duration_ms=10.0, dt_ms=0.5, seed=0)

    import numpy as np
    import pytest
    from jaxfne.fields.probes import EpistemicRefusal

    # Default proxy field -> RELATIVE_PROXY + relative units + no calibration provenance
    obs_proxy = agent.observe(run, "lfp_proxy")
    assert obs_proxy.level == EPISTEMIC_RELATIVE_PROXY
    assert obs_proxy.units == "relative"
    assert obs_proxy.calibration is None
    assert np.all(np.isfinite(obs_proxy.values))
    assert np.array_equal(obs_proxy.values, np.asarray(run.signals.field.lfp_proxy))

    # Native emitter readout -> NATIVE_UNCALIBRATED + mV + physiological voltage range
    obs_vm = agent.observe(run, "V_m")
    assert obs_vm.level == "NATIVE_UNCALIBRATED"
    assert obs_vm.units == "mV"
    assert obs_vm.calibration is None
    assert np.all(np.isfinite(obs_vm.values))
    assert np.all((obs_vm.values >= -100.0) & (obs_vm.values <= 60.0))
    assert np.array_equal(obs_vm.values, np.asarray(run.signals.get("V_m")))
    obs_spk = agent.observe(run, "spikes")
    assert obs_spk.level == "NATIVE_UNCALIBRATED" and obs_spk.units == "boolean"
    assert np.all(np.isin(obs_spk.values, (0.0, 1.0)))

    raw_lfp = np.asarray(run.signals.field.lfp_proxy)
    raw_csd = np.asarray(run.signals.field.csd_proxy)

    # REDUCED_PHYSICAL field with numeric scale=1e-3 (e.g. mV -> V)
    tx_phys = CalibrationTransform(
        units="V",
        conductivity=0.33,
        distance=100.0,
        target_level=EPISTEMIC_REDUCED_PHYSICAL,
        method="point_source_greens_function",
        declared_by="test_r4",
        scale=1e-3,
    )
    fld_phys = apply_calibration(run.signals.field, tx_phys)
    sig_phys = dataclasses.replace(run.signals, field=fld_phys)
    run_phys = dataclasses.replace(run, signals=sig_phys)
    obs_phys = agent.observe(run_phys, "lfp_proxy")
    assert obs_phys.level == EPISTEMIC_REDUCED_PHYSICAL
    assert obs_phys.units == "V"
    assert obs_phys.calibration is fld_phys.calibration
    assert obs_phys.calibration.transform.method == "point_source_greens_function"
    assert obs_phys.calibration.transform.declared_by == "test_r4"
    assert np.allclose(obs_phys.values, raw_lfp * 1e-3, rtol=1e-6, atol=1e-12)

    # CALIBRATED field with scale=1e3 (e.g. mV -> uV) + dimensional consistency check
    tx = CalibrationTransform(
        units="uV",
        conductivity=0.33,
        distance=100.0,
        target_level=EPISTEMIC_CALIBRATED,
        method="explicit_boundary_transform",
        declared_by="test_r4",
        scale=1e3,
    )
    fld_cal = apply_calibration(run.signals.field, tx)
    sig_cal = dataclasses.replace(run.signals, field=fld_cal)
    run_cal = dataclasses.replace(run, signals=sig_cal)
    obs_cal = agent.observe(run_cal, "lfp_proxy")
    assert obs_cal.level == EPISTEMIC_CALIBRATED
    assert obs_cal.units == "uV"
    assert obs_cal.calibration is fld_cal.calibration
    assert obs_cal.calibration.transform.conductivity == 0.33
    assert obs_cal.calibration.transform.distance == 100.0
    assert obs_cal.calibration.transform.target_level == EPISTEMIC_CALIBRATED
    assert np.allclose(obs_cal.values, raw_lfp * 1e3, rtol=1e-6, atol=1e-12)
    nz = np.abs(obs_phys.values) > 0
    if np.any(nz):
        assert np.allclose(obs_cal.values[nz] / obs_phys.values[nz], 1e6, rtol=1e-5)

    # Cross-quantity honesty: potential-only calibration does NOT relabel csd_proxy as uV
    obs_csd_uncal = agent.observe(run_cal, "csd_proxy")
    assert obs_csd_uncal.level == EPISTEMIC_RELATIVE_PROXY
    assert obs_csd_uncal.units == "relative"
    assert obs_csd_uncal.calibration is None
    assert np.array_equal(obs_csd_uncal.values, raw_csd)

    # Explicit per-quantity unit mapping propagates both LFP and CSD units accurately
    tx_multi = CalibrationTransform(
        units="uV",
        conductivity=0.33,
        distance=100.0,
        target_level=EPISTEMIC_CALIBRATED,
        method="explicit_boundary_transform",
        declared_by="test_r4",
        scale=10.0,
        quantity_units={"lfp_proxy": "uV", "csd_proxy": "uA/mm^3"},
    )
    fld_multi = apply_calibration(run.signals.field, tx_multi)
    run_multi = dataclasses.replace(run, signals=dataclasses.replace(run.signals, field=fld_multi))
    obs_csd_cal = agent.observe(run_multi, "csd_proxy")
    assert obs_csd_cal.level == EPISTEMIC_CALIBRATED and obs_csd_cal.units == "uA/mm^3"
    assert np.allclose(obs_csd_cal.values, raw_csd * 10.0, rtol=1e-6, atol=1e-12)

    # Adversarial refusal: uncalibrated relabeling or invalid scale/offset must raise EpistemicRefusal
    with pytest.raises(EpistemicRefusal):
        dataclasses.replace(run.signals.field, epistemic_level=EPISTEMIC_CALIBRATED)
    with pytest.raises(EpistemicRefusal):
        CalibrationTransform(units="uV", conductivity=-0.1, distance=100.0)
    for bad_kw in ({"scale": 0.0}, {"scale": float("nan")}, {"scale": float("inf")}, {"offset": float("nan")}):
        with pytest.raises(EpistemicRefusal):
            CalibrationTransform(units="uV", conductivity=0.33, distance=100.0, **bad_kw)


def test_clean_cwd_runtime_has_no_artifacts_dependency(tmp_path):
    """Execute core construct -> simulate -> observe -> discover_capabilities outside repo CWD."""
    script = tmp_path / "probe_clean_cwd.py"
    script.write_text(
        "\n".join(
            [
                "import jaxfne as jtfne",
                "from jaxfne import agent",
                "from jaxfne.public_surface import discover_capabilities",
                "assert discover_capabilities('simulate_adex')",
                "cfg = (",
                "    jtfne.configuration()",
                "    .network(name='V1', kind='cortical_column', n=8, cell_types={'E': 0.75, 'PV': 0.25})",
                "    .emitter(family='izhikevich', preset='cortical_eig')",
                "    .field(domain='laminar_column', conductivity='proxy', boundary='mean_zero_neumann', gauge='mean_zero')",
                "    .probe(name='p', modes=['spikes', 'V_m', 'LFP'])",
                ")",
                "run = agent.simulate(cfg, duration_ms=5.0, dt_ms=0.5, seed=0)",
                "assert agent.observe(run, 'lfp_proxy').level == 'RELATIVE_PROXY'",
                "print('CLEAN_CWD_OK')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    repo_root = str(Path(__file__).resolve().parents[1])
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(tmp_path),
        env={"JAX_PLATFORMS": "cpu", "PYTHONPATH": repo_root, "PATH": ""},
        capture_output=True,
        text=True,
        check=True,
    )
    assert "CLEAN_CWD_OK" in proc.stdout
