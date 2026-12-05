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


def test_simulate_inherits_declared_duration_dt_and_seed_with_explicit_runtime():
    cfg = (
        jtfne.configuration()
        .network(n=8, cell_types={"E": 0.75, "PV": 0.25})
        .emitter(family="izhikevich", preset="cortical_eig")
        .runtime(duration_ms=12.0, dt_ms=0.2, seed=7)
        .field(domain="laminar_column", conductivity="proxy")
        .probe(name="p", n_contacts=2)
    )
    model = jtfne.construct(cfg)
    sig = jtfne.simulate(model, runtime=RuntimeConfig(jit=False), record_fields=False)
    assert sig.V_m.shape[0] == 60  # 12.0 / 0.2
    assert sig.metadata["dt_ms"] == 0.2
    sig_ref = jtfne.simulate(
        model, duration_ms=12.0, dt_ms=0.2, seed=7, runtime=RuntimeConfig(jit=False), record_fields=False
    )
    assert (sig.V_m == sig_ref.V_m).all()

    # Explicit Simulation defaults remain distinct from RuntimeConfiguration defaults.
    assert jtfne.Simulation().dt_ms == 0.05
    assert RuntimeConfig().jit == "auto"
    assert jtfne.RuntimeConfiguration().dt_ms == 0.1
    assert jtfne.RuntimeConfiguration().jit is False
