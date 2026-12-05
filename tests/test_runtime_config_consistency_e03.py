"""E03: RuntimeConfig legacy alias conflict refusal and simulate() runtime= inheritance."""

from __future__ import annotations

import pytest

import jaxfne as jtfne
from jaxfne._runtime_config import RuntimeConfig


def test_runtime_config_refuses_conflicting_legacy_aliases():
    with pytest.raises(ValueError, match="Conflicting RuntimeConfig device_type"):
        RuntimeConfig(backend="cpu", device_type="gpu")
    with pytest.raises(ValueError, match="Conflicting RuntimeConfig dtype_primary"):
        RuntimeConfig(dtype="float64", dtype_primary="bfloat16")

    # Non-conflicting aliases remain accepted for compatibility.
    rc_dev = RuntimeConfig(device_type="cpu")
    assert rc_dev.selected_backend == "cpu"
    rc_dt = RuntimeConfig(dtype_primary="bfloat16")
    assert rc_dt.requested_dtype == "bfloat16"
    assert rc_dt.compute_dtype == "float32"


def test_simulate_inherits_declared_duration_dt_and_respects_explicit_runtime_seed():
    cfg = (
        jtfne.configuration()
        .network(n=8, cell_types={"E": 0.75, "PV": 0.25})
        .emitter(family="izhikevich", preset="cortical_eig")
        .runtime(duration_ms=12.0, dt_ms=0.2, seed=7)
        .field(domain="laminar_column", conductivity="proxy")
        .probe(name="p", n_contacts=2)
    )
    model = jtfne.construct(cfg)
    # Explicit RuntimeConfig(seed=0) is never silently overwritten by cfg.metadata["seed"].
    sig_s0 = jtfne.simulate(model, runtime=RuntimeConfig(jit=False, seed=0), record_fields=False)
    assert sig_s0.V_m.shape[0] == 60  # 12.0 / 0.2 inherited
    assert sig_s0.metadata["dt_ms"] == 0.2
    sig_ref0 = jtfne.simulate(
        model, duration_ms=12.0, dt_ms=0.2, seed=0, runtime=RuntimeConfig(jit=False), record_fields=False
    )
    assert (sig_s0.V_m == sig_ref0.V_m).all()

    # Explicit RuntimeConfig(seed=3) propagates to Simulation.seed without mismatch.
    sig_s3 = jtfne.simulate(model, runtime=RuntimeConfig(jit=False, seed=3), record_fields=False)
    sig_ref3 = jtfne.simulate(
        model, duration_ms=12.0, dt_ms=0.2, seed=3, runtime=RuntimeConfig(jit=False), record_fields=False
    )
    assert (sig_s3.V_m == sig_ref3.V_m).all()

    # Non-vacuity: stochastic poisson_drive (no drive-local seed) diverges between seed=0 and seed=3.
    sig_noise_s0 = jtfne.simulate(
        model,
        runtime=RuntimeConfig(jit=False, seed=0),
        poisson_drive={"rate_hz": 200.0, "amplitude": 5.0},
        record_fields=False,
    )
    sig_noise_s3 = jtfne.simulate(
        model,
        runtime=RuntimeConfig(jit=False, seed=3),
        poisson_drive={"rate_hz": 200.0, "amplitude": 5.0},
        record_fields=False,
    )
    assert not (sig_noise_s0.V_m == sig_noise_s3.V_m).all()

    # runtime=None behaves identically to omitting runtime= (no AttributeError).
    sig_none = jtfne.simulate(model, runtime=None, record_fields=False)
    assert sig_none.V_m.shape[0] == 60

    # Explicit Simulation defaults remain distinct from RuntimeConfiguration defaults.
    assert jtfne.Simulation().dt_ms == 0.05
    assert RuntimeConfig().jit == "auto"
    assert jtfne.RuntimeConfiguration().dt_ms == 0.1
    assert jtfne.RuntimeConfiguration().jit is False


def test_simulate_dtype_override_clears_legacy_dtype_primary():
    cfg = (
        jtfne.configuration()
        .network(n=8, cell_types={"E": 0.75, "PV": 0.25})
        .emitter(family="izhikevich", preset="cortical_eig")
        .runtime(duration_ms=4.0, dt_ms=0.2, seed=0, jit=False)
        .update_metadata(dtype_primary="bfloat16")
        .field(domain="laminar_column", conductivity="proxy")
        .probe(name="p", n_contacts=2)
    )
    model = jtfne.construct(cfg)
    sig = jtfne.simulate(
        model,
        dtype="float32",
        record_fields=False,
    )
    assert str(sig.V_m.dtype) == "float32"
