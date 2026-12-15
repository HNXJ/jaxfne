"""Tests for jaxfne.agent epistemic reconciliation (A4) and clean-CWD execution (A5)."""

from __future__ import annotations

import dataclasses
import subprocess
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np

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

    # Default proxy field -> RELATIVE_PROXY
    obs_proxy = agent.observe(run, "lfp_proxy")
    assert obs_proxy.level == EPISTEMIC_RELATIVE_PROXY

    # Native emitter readout -> NATIVE_UNCALIBRATED
    obs_vm = agent.observe(run, "V_m")
    assert obs_vm.level == "NATIVE_UNCALIBRATED"

    # REDUCED_PHYSICAL field -> agent.observe must reflect REDUCED_PHYSICAL
    tx_phys = CalibrationTransform(
        units="V",
        conductivity=0.33,
        distance=100.0,
        target_level=EPISTEMIC_REDUCED_PHYSICAL,
    )
    fld_phys = apply_calibration(run.signals.field, tx_phys)
    sig_phys = dataclasses.replace(run.signals, field=fld_phys)
    run_phys = dataclasses.replace(run, signals=sig_phys)
    assert agent.observe(run_phys, "lfp_proxy").level == EPISTEMIC_REDUCED_PHYSICAL

    # CALIBRATED field after apply_calibration -> agent.observe must reflect CALIBRATED
    tx = CalibrationTransform(
        units="uV",
        conductivity=0.33,
        distance=100.0,
        target_level=EPISTEMIC_CALIBRATED,
    )
    fld_cal = apply_calibration(run.signals.field, tx)
    sig_cal = dataclasses.replace(run.signals, field=fld_cal)
    run_cal = dataclasses.replace(run, signals=sig_cal)
    assert agent.observe(run_cal, "lfp_proxy").level == EPISTEMIC_CALIBRATED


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
