"""v0.3.40: RuntimeConfig.backend is honored for device placement, honestly.

simulate() pins execution to the requested backend device via jax.default_device
when that device exists; runtime_report() reflects enforcement by device
availability (no false placement claim on absent devices). On a single-device
host these are no-ops, so behavior is unchanged.
"""

from __future__ import annotations

import os
import numpy as np
import pytest
import jaxfne as jtfne
from jaxfne import RuntimeConfig
from jaxfne.core import _resolve_backend_device
from jaxfne import neuronal_tensor as nt
from jaxfne.tfne import TFNEError, parse, realize, resolve
import jaxfne.emitters as emitters
from jaxfne._construct_presets import suite2_celltype_presets
from jaxfne.tutorial_utils import make_cell_type_catalog
import jax.numpy as jnp
import jaxfne
from jaxfne._signals import Signals, _grid_step_index
import jax
from jaxfne import (
    ContinuationState,
    compile_step_fn,
    dynamic_state_from_model,
    run_continuation,
)
from jaxfne._pipeline import run_continuation as _internal_run_continuation
from dataclasses import asdict, replace
from jaxfne.neuronal_tensor import BackgroundNoise
from jaxfne._model_tune import _mask_for_parameter

def test_auto_backend_is_enforced_and_no_device_pin():
    assert _resolve_backend_device("auto") is None
    assert _resolve_backend_device(None) is None
    rep = RuntimeConfig(backend="auto").runtime_report()
    assert rep["backend_enforced"] is True


def test_cpu_backend_resolves_and_is_enforced():
    platforms = [p.strip().lower() for p in os.environ.get("JAX_PLATFORMS", "").split(",") if p.strip()]
    if platforms and "cpu" not in platforms:
        pytest.skip(f"CPU backend excluded by JAX_PLATFORMS={os.environ.get('JAX_PLATFORMS')!r}")
    # A CPU device always exists, so cpu must resolve and report enforced.
    assert _resolve_backend_device("cpu") is not None
    rep = RuntimeConfig(backend="cpu").runtime_report()
    assert rep["actual_backend"] == "cpu"
    assert rep["backend_enforced"] is True
    assert rep["backend_warning"] is None


def test_unavailable_backend_is_honest_downgrade_not_false_claim():
    # On a CPU-only host, gpu must NOT be falsely reported as enforced.
    if _resolve_backend_device("gpu") is None:
        rep = RuntimeConfig(backend="gpu").runtime_report()
        assert rep["backend_enforced"] is False
        assert rep["actual_backend"] != "gpu"
        assert "requested_backend_unavailable" in (rep["backend_warning"] or "")


def test_simulate_runs_under_explicit_cpu_backend():
    cfg = jtfne.configuration().network(n=8).emitter().field().probe(n_contacts=4)
    model = jtfne.construct(cfg)
    rc = RuntimeConfig(backend="cpu", jit=True, dtype="float32")
    sim = jtfne.simulation(duration_ms=5.0, dt_ms=0.1, seed=0, runtime=rc)
    vm = np.asarray(model.simulate(sim).V_m)
    assert vm.dtype == np.float32
    assert bool(np.all(np.isfinite(vm)))


# --- Consolidated from tests/test_tensor_identity_digest_failclosed.py ---




def _tiny_tensor():
    layer = nt.Layer(
        name="L4",
        n_neurons=10,
        neuron_types=[nt.NeuronType.make("E"), nt.NeuronType.make("PV")],
    )
    conn = nt.InterConnection(
        source_layer="L4", source_neuron_type="E",
        target_layer="L4", target_neuron_type="PV",
        mechanism="AMPA",
        static=nt.StaticParams(g_mech={"AMPA": 1.0}, dT_ms=2.0),
        plastic=nt.PlasticParams(w_mech=2.0, H=1.0),
    )
    area = nt.Area(name="V1", layers=[layer], inter_connections=[conn])
    return nt.NeuronalTensor(areas=[area], name="tiny_digest")


def test_identity_digest_raises_when_to_dict_fails(monkeypatch):
    tensor = _tiny_tensor()

    def _boom():
        raise RuntimeError("boom")

    monkeypatch.setattr(tensor, "to_dict", _boom)
    with pytest.raises(RuntimeError, match="boom"):
        tensor.to_dict()
    with pytest.raises(ValueError, match="tiny_digest"):
        nt._tensor_identity_digest(tensor)


# --- Consolidated from tests/test_tfne_rule_bool_params.py ---



PROG = """
O[k] := [direction = >; mechanism = AMPA; probability = 1.0; weight = 0.5; allow_self = %s];
A := [C = {E}; N = 3];
B := [C = {E}; N = 3];
V := A O[k] B;
x : V : y
"""


def _realize(word):
    program = parse(PROG % word)
    return realize(resolve(program), program, seed=0)


@pytest.mark.parametrize(
    "word, expected",
    [("true", True), ("false", False), ("True", True), ("FALSE", False)],
)
def test_allow_self_words_are_read_exactly(word, expected):
    assert parse(PROG % word).rules["k"].params["allow_self"] == word
    realized = _realize(word)
    (origin,) = realized.I["rule_origins"].values()
    assert origin["params"]["allow_self"] is expected


@pytest.mark.parametrize("bad", ["maybe", "1", "0"])
def test_allow_self_other_values_are_refused(bad):
    with pytest.raises(TFNEError, match="allow_self"):
        _realize(bad)


# --- Consolidated from tests/test_izhi_drive_single_source_057.py ---


PATCHED_DRIVE = 6.25


def _canonical_e(monkeypatch):
    canonical = emitters.IZHIKEVICH_CELL_TYPE_DEFAULTS
    assert canonical["E"]["drive"] != PATCHED_DRIVE, "fixture must change the value"
    monkeypatch.setitem(canonical["E"], "drive", PATCHED_DRIVE)


def test_config_drive_default_reads_canonical_table(monkeypatch):
    _canonical_e(monkeypatch)
    cfg = jtfne.Configuration().drive()
    assert cfg.metadata["drive"]["baseline_drive_by_cell_type"]["E"] == PATCHED_DRIVE


def test_tutorial_catalog_drive_reads_canonical_table(monkeypatch):
    _canonical_e(monkeypatch)
    assert make_cell_type_catalog()["E"].drive == PATCHED_DRIVE


def test_suite2_presets_drive_reads_canonical_table(monkeypatch):
    _canonical_e(monkeypatch)
    assert suite2_celltype_presets()["E"]["drive"] == PATCHED_DRIVE


# --- Consolidated from tests/test_simulate_batch_keys.py ---




def _model_and_sim(seed: int):
    cfg = jtfne.suite2_net1_config(seed=7, n=3, duration_ms=40.0, dt_ms=1.0)
    return jtfne.construct(cfg), jtfne.simulation(duration_ms=40.0, dt_ms=1.0, seed=seed)


def test_batch_members_differ_from_serial_seeds():
    model, sim0 = _model_and_sim(0)
    _, sim1 = _model_and_sim(1)
    v0 = np.asarray(jtfne.simulate(model, sim0).V_m)
    v1 = np.asarray(jtfne.simulate(model, sim1).V_m)
    assert not np.array_equal(v0, v1), "fixture must be noisy: seeds 0 and 1 give the same V_m"

    batch = np.asarray(model.simulate_batch(sim0, n_seeds=2)["V_m"])
    assert not np.array_equal(batch[0], v0), "member 0 matches simulate(seed=base_seed)"
    assert not np.array_equal(batch[1], v1), "member 1 matches simulate(seed=1)"


def test_batch_members_follow_the_base_seed():
    model, sim = _model_and_sim(0)
    a = np.asarray(model.simulate_batch(sim, n_seeds=2, seed=3)["V_m"])
    b = np.asarray(model.simulate_batch(sim, n_seeds=2, seed=3)["V_m"])
    c = np.asarray(model.simulate_batch(sim, n_seeds=2, seed=4)["V_m"])
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a[0], a[1]), "members of one batch must differ"
    assert not np.array_equal(a, c), "a different base seed must change the members"


# --- Consolidated from tests/test_simulation_plasticity_refused.py ---




def _cfg():
    return (
        jtfne.configuration()
        .network(name="V1", kind="cortical_column", n=6, cell_types={"E": 0.8, "PV": 0.1, "SST": 0.1})
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann", gauge="mean_zero")
        .probe(name="laminar_probe", modes=["spikes", "V_m", "CSD", "LFP"])
    )


def test_direct_construction_with_nonzero_plasticity_is_refused():
    with pytest.raises(ValueError, match="enable_plasticity"):
        jtfne.Simulation(duration_ms=10.0, dt_ms=0.1, seed=0, plasticity=0.7)
    with pytest.raises(ValueError, match="STDPPlasticityConfig"):
        jtfne.Simulation(duration_ms=10.0, dt_ms=0.1, seed=0, plasticity=0.5)


def test_factory_with_nonzero_plasticity_is_refused():
    with pytest.raises(ValueError, match="Simulation.plasticity"):
        jtfne.simulation(duration_ms=10.0, dt_ms=0.1, seed=0, plasticity=0.7)


def test_with_plasticity_with_nonzero_gain_is_refused():
    sim = jtfne.simulation(duration_ms=10.0, dt_ms=0.1, seed=0)
    with pytest.raises(ValueError, match="Simulation.plasticity"):
        sim.with_plasticity(0.7)
    assert sim.with_plasticity(0.0).plasticity == 0.0


def test_nan_plasticity_is_refused():
    with pytest.raises(ValueError, match="Simulation.plasticity"):
        jtfne.Simulation(duration_ms=10.0, dt_ms=0.1, seed=0, plasticity=float("nan"))


def test_zero_plasticity_stays_valid_and_metadata_key_stays():
    model = jtfne.construct(_cfg())
    signals = model.simulate(jtfne.simulation(duration_ms=10.0, dt_ms=0.1, seed=0))
    assert signals.metadata["plasticity_gain"] == 0.0


# --- Consolidated from tests/test_grid_step_index.py ---



F32_DT = float(np.float32(0.1))


@pytest.mark.parametrize("t_ms, dt_ms, step", [
    (0.7, 0.1, 7),          # float64: int(0.7 / 0.1) == 6
    (100.0, F32_DT, 1000),  # float32 dt: 100 / dt == 999.99998
    (500.0, F32_DT, 5000),
    (0.0, 0.1, 0),
    (0.75, 0.5, 2),         # off grid: next step
    (-1.0, 0.5, -2),
    (1000000.3, 1.0, 1000001),  # tolerance is capped: far off grid at large step counts still takes the next step
    (1.1, 0.1, 11),             # 1.1 / 0.1 == 11.000000000000002: plain ceil gave 12
])
def test_grid_step_index(t_ms, dt_ms, step):
    assert _grid_step_index(t_ms, dt_ms) == step


def _signals(n_steps=5000, n=3):
    t = jnp.arange(n_steps, dtype=jnp.float32) * jnp.float32(0.1)
    spikes = jnp.zeros((n_steps, n), dtype=bool).at[1000, 0].set(True).at[1999, 1].set(True)
    return Signals(time_ms=t, V_m=jnp.zeros((n_steps, n), dtype=jnp.float32), spikes=spikes,
                   sources=None, field=None, metadata={})


def test_readout_window_reads_its_own_steps_on_float32_grid():
    """Window (100, 200) ms on a float32 0.1 ms grid covers steps 1000-1999, both edge spikes included."""
    sig = _signals()
    assert sig.time_ms.dtype == jnp.float32
    model = jaxfne.construct(
        jaxfne.Configuration().runtime(duration_ms=500, dt_ms=0.1, seed=0)
        .column("V1", layers=["L4"], n=3).cell_types({"E": 1.0}).connectivity()
        .set_emitter(family="izhikevich").probes(["spikes", "V_m"]))
    res = model.compute_readout(sig, [jaxfne.ReadoutSpec(name="w", metric="spike_count",
                                                         time_window_ms=(100.0, 200.0))])
    assert res[0].status == "computed"
    assert res[0].value == 2.0


# --- Consolidated from tests/test_gate9_run_continuation.py ---




def test_gate9_run_continuation_is_canonical_identity():
    """Verify jaxfne.run_continuation is strictly identical to _pipeline.run_continuation."""
    assert hasattr(jtfne, "run_continuation")
    assert jtfne.run_continuation is _internal_run_continuation
    assert "run_continuation" in jtfne.__all__


def test_gate9_run_continuation_execution_matches_model_simulate():
    """Verify run_continuation execution step-by-step matches Model.simulate continuation."""
    cfg = jtfne.suite2_net1_config(seed=42, n=4, duration_ms=10.0, dt_ms=0.5)
    model = jtfne.construct(cfg)
    sim = jtfne.simulation(
        duration_ms=10.0,
        dt_ms=0.5,
        seed=101,
        record_sources=True,
        record_fields=False,
        runtime=jtfne.RuntimeConfig(recurrent_backend="edge_list"),
    )

    # 1. Run baseline via Model.simulate with return_state=True
    sig_base, state_out = jtfne.simulate(model, sim, return_state=True)

    # 2. Re-run manually using exported primitives
    dyn = dynamic_state_from_model(model)
    init_state = ContinuationState(dynamic=dyn, prng_key=jax.random.PRNGKey(101), step_index=0)
    step_fn, _ = compile_step_fn(model, dt_ms=0.5, kernel="baseline")
    drive = jnp.zeros((sim.n_steps, 4), dtype=jnp.float32)

    next_state, outputs = run_continuation(step_fn, init_state, drive)

    # Invariance check: CPU matches bitwise; on non-CPU backends XLA may fuse
    # _run_cached_segment's dynamic-arg outer jit differently from
    # compile_step_fn's constant-folded closure (1-ULP float32 rounding).
    np.testing.assert_array_equal(np.asarray(sig_base.spikes), np.asarray(outputs[1]))
    if jax.default_backend() == "cpu":
        np.testing.assert_array_equal(np.asarray(sig_base.V_m), np.asarray(outputs[0]))
        np.testing.assert_array_equal(np.asarray(sig_base.sources), np.asarray(outputs[2]))
    else:
        np.testing.assert_allclose(np.asarray(sig_base.V_m), np.asarray(outputs[0]), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(np.asarray(sig_base.sources), np.asarray(outputs[2]), rtol=1e-6, atol=1e-6)
    assert next_state.step_index == state_out.step_index


# --- Consolidated from tests/test_background_noise_routes.py ---




_BASE = dict(duration_ms=20.0, dt_ms=0.1, seed=0)
_NOISE = BackgroundNoise(rate_hz=200.0, amplitude=4.0, seed=11)
_POIS = {"rate_hz": 200, "amplitude": 4, "target": "all", "seed": 11}


def _background_noise_routes__cfg():
    return (
        jtfne.configuration()
        .network(name="V1", kind="cortical_column", n=12, cell_types={"E": 0.8, "PV": 0.1, "SST": 0.1})
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann", gauge="mean_zero")
        .probe(name="laminar_probe", modes=["spikes", "V_m", "CSD", "LFP"])
    )


@pytest.fixture(scope="module")
def plain():
    return jtfne.construct(_background_noise_routes__cfg())


@pytest.fixture(scope="module")
def preset():
    cfg = _background_noise_routes__cfg()
    return jtfne.construct(replace(cfg, metadata={**cfg.metadata, "background_noise": asdict(_NOISE)}))


def test_preset_noise_is_realized_and_recorded(plain, preset):
    a = plain.simulate(jtfne.Simulation(**_BASE))
    b = preset.simulate(jtfne.Simulation(**_BASE))
    assert "realized_noise" not in a.metadata
    assert b.metadata["realized_noise"] == {
        "rate_hz": 200.0, "amplitude": 4.0, "seed": 11, "target": "all",
    }
    assert not np.array_equal(np.asarray(a.V_m), np.asarray(b.V_m))


def test_caller_poisson_drive_replaces_preset_noise(preset):
    s = preset.simulate(jtfne.Simulation(**_BASE, poisson_drive=_POIS))
    assert "realized_noise" not in s.metadata
    assert "poisson_drive" in s.metadata


def test_caller_noise_with_poisson_drive_is_refused(plain):
    with pytest.raises(ValueError, match="background_noise cannot be combined"):
        plain.simulate(jtfne.Simulation(**_BASE, background_noise=_NOISE, poisson_drive=_POIS))


def test_continuation_with_noise_is_refused(plain, preset):
    with pytest.raises(ValueError, match="does not support background_noise"):
        plain.simulate(jtfne.Simulation(**_BASE, background_noise=_NOISE), return_state=True)
    with pytest.raises(ValueError, match="does not support background_noise"):
        preset.simulate(jtfne.Simulation(**_BASE), return_state=True)


# --- Consolidated from tests/test_matrix_mask_orientation.py ---




@pytest.fixture(scope="module")
def model():
    cfg = (
        jtfne.configuration()
        .network(name="V1", kind="cortical_column", n=12, cell_types={"E": 0.8, "PV": 0.2})
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann", gauge="mean_zero")
        .probe(name="laminar_probe", modes=["spikes", "V_m"])
    )
    return jtfne.construct(cfg)


def _e_label(model) -> np.ndarray:
    labels = model.params["emitter"].labels
    return np.asarray([str(x).startswith("E") for x in labels])


def _mask(model, kind: str) -> np.ndarray:
    return np.asarray(_mask_for_parameter(model, "w", kind), dtype=bool)


def test_fixture_signs_follow_the_source_column(model):
    e = _e_label(model)
    W = np.asarray(model.params["emitter"].W, dtype=float)
    assert e.any() and (~e).any(), "fixture must hold E and I cells"
    assert (W[:, e] >= 0).all() and (W[:, e] > 0).any(), "E sources must give nonnegative columns"
    assert (W[:, ~e] <= 0).all() and (W[:, ~e] < 0).any(), "I sources must give nonpositive columns"


@pytest.mark.parametrize("kind, post_e, pre_e", [
    ("E_to_E", True, True),
    ("E_to_I", False, True),
    ("I_to_E", True, False),
])
def test_population_masks_select_target_rows_and_source_columns(model, kind, post_e, pre_e):
    e = _e_label(model)
    rows = e if post_e else ~e
    cols = e if pre_e else ~e
    np.testing.assert_array_equal(_mask(model, kind), np.outer(rows, cols))


def test_excitatory_to_all_selects_excitatory_source_columns(model):
    e = _e_label(model)
    np.testing.assert_array_equal(_mask(model, "excitatory_to_all"), np.outer(np.ones_like(e), e))


def test_excitatory_to_all_never_selects_an_inhibitory_weight(model):
    W = np.asarray(model.params["emitter"].W, dtype=float)
    mask = _mask(model, "excitatory_to_all")
    assert (W[mask] >= 0).all()
    assert (W[~mask & (W != 0)] < 0).all()


def test_unknown_mask_names_the_supported_set(model):
    with pytest.raises(ValueError, match="I_to_E"):
        _mask(model, "I_to_I")
