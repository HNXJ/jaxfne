"""Seed determinism on the simulate() routes that consume a seed (C2).

Per route: the same seed run twice gives bit-identical spikes and V_m, and seeds 0 and 1
give different V_m. Each fixture holds a seeded random input and is active: spikes > 0,
except the rate route, which emits no spikes, so its rate trace must vary.

Covered:
- izhikevich: per-cell gaussian_drive noise keyed by Simulation.seed.
- homeostatic_ei: default noise_scale keyed by Simulation.seed (the route passes none).
- lif: Poisson drive without a declared seed, so it uses Simulation.seed + 7919.
- rate: noise sigma keyed by Simulation.seed.
- adex: Simulation.seed must stay 0 (refused otherwise, tests/test_adex_route.py). The
  drive seed is poisson_drive["seed"], which this test varies.
- hh: Simulation.seed must stay 0 (refused otherwise,
  jaxfne/_model_simulate.py _simulate_hh); seed 0 run twice gives bit-identical
  V_m, and the V trace is non-constant (so the test cannot pass on an empty run).
"""

import inspect
from typing import Any, Callable, NamedTuple

import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne import neuronal_tensor as nt
from jaxfne.emitters_homeostatic_ei import simulate_homeostatic_ei
import jax
import jax.numpy as jnp
from jaxfne._construct_lif import lif_edge_arrays
from jaxfne._model_simulate import simulate_adex_seed_batch, simulate_lif_seed_batch

DT_MS = 0.5
ADEX_DT_MS = 0.1
DUR_MS = 100.0
N_CELLS = 20
HEI_N_CELLS = 16


def _observe(signals):
    return np.asarray(signals.spikes), np.asarray(signals.V_m, dtype=float)


def _spiking(spikes, _v):
    return int(spikes.sum()) > 0


def _rate_varies(_spikes, v):
    return float(v.std()) > 0.0


# Izhikevich: per-cell gaussian noise on E and I, keyed by Simulation.seed.
def _izh_model():
    cfg = (
        jtfne.configuration()
        .network(name="c2_izh", kind="balanced_ei_population", n=N_CELLS,
                 cell_types={"E": 0.5, "I": 0.5})
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(domain="laminar_column", conductivity="proxy",
               boundary="declared_proxy", gauge="mean_zero")
        .probe(name="spike_probe", modes=["spikes"])
    )
    return jtfne.construct(cfg)


def _izh_sim(seed):
    return jtfne.Simulation(
        duration_ms=DUR_MS, dt_ms=DT_MS, seed=seed,
        runtime=jtfne.RuntimeConfig(recurrent_backend="edge_list"),
        gaussian_drive={"std_by_cell_type": {"E": 3.0, "I": 3.0}},
    )


def _izh_input(_model, sim):
    return max(sim.gaussian_drive["std_by_cell_type"].values()) > 0.0


# Homeostatic EI: the route passes no noise_scale, so the function default applies.
def _hei_model():
    cfg = (
        jtfne.configuration()
        .runtime(seed=0, duration_ms=DUR_MS, dt_ms=DT_MS)
        .network(name="c2_hei", n=HEI_N_CELLS)
        .set_emitter("homeostatic_ei")
        .field()
        .probe(modes=["vm"])
    )
    return jtfne.construct(cfg)


def _hei_sim(seed):
    return jtfne.Simulation(duration_ms=DUR_MS, dt_ms=DT_MS, seed=seed)


def _hei_input(_model, _sim):
    default = inspect.signature(simulate_homeostatic_ei).parameters["noise_scale"].default
    return float(default) > 0.0


# LIF: Poisson drive with no declared seed, so the drive seed is Simulation.seed + 7919.
def _lif_model():
    tensor = nt.NeuronalTensor(
        name="c2-lif",
        areas=[nt.Area(
            name="V1",
            layers=[nt.Layer(
                name="L4", n_neurons=N_CELLS,
                neuron_types=[nt.NeuronType.make("E"), nt.NeuronType.make("PV")])],
            inter_connections=[nt.InterConnection(
                source_layer="L4", source_neuron_type="E",
                target_layer="L4", target_neuron_type="E",
                mechanism="AMPA", static=nt.StaticParams(dT_ms=5.0))],
        )],
    )
    return jtfne.construct(tensor, nt.RuntimeConfiguration(
        seed=0, dt_ms=DT_MS, emitter="lif", duration_ms=DUR_MS))


def _lif_sim(seed):
    return jtfne.Simulation(
        duration_ms=DUR_MS, dt_ms=DT_MS, seed=seed,
        poisson_drive={"rate_hz": 50.0, "amplitude": 100.0},
        runtime=jtfne.RuntimeConfig(recurrent_backend="edge_list"))


def _lif_input(_model, sim):
    return float(sim.poisson_drive["rate_hz"]) > 0.0 and "seed" not in sim.poisson_drive


# Rate: noise sigma on every cell, keyed by Simulation.seed; no spikes are emitted.
def _rate_model():
    types = [
        nt.NeuronType.make(name, fraction=0.5, emitter="rate",
                           emitter_params={"sigma": 0.5})
        for name in ("E", "I")
    ]
    conn = nt.InterConnection(
        source_layer="L4", source_neuron_type="E",
        target_layer="L4", target_neuron_type="I",
        mechanism="AMPA", static=nt.StaticParams(dT_ms=2.0), delay_ms=1.0)
    tensor = nt.NeuronalTensor(
        name="c2-rate",
        areas=[nt.Area(
            name="V1",
            layers=[nt.Layer(name="L4", n_neurons=N_CELLS, neuron_types=types)],
            inter_connections=[conn])],
    )
    return jtfne.construct(tensor, nt.RuntimeConfiguration(
        seed=0, dt_ms=DT_MS, emitter="rate", duration_ms=DUR_MS))


def _rate_sim(seed):
    return jtfne.Simulation(
        duration_ms=DUR_MS, dt_ms=DT_MS, seed=seed,
        runtime=jtfne.RuntimeConfig(recurrent_backend="edge_list"))


def _rate_input(model, _sim):
    return float(np.max(np.asarray(model.params["emitter"].sigma))) > 0.0


# AdEx: the drive seed rides poisson_drive["seed"]; Simulation.seed stays 0.
def _adex_model():
    cfg = (
        jtfne.Configuration()
        .network(name="c2_adex", n=N_CELLS, cell_types={"E": 0.8, "PV": 0.2})
        .emitter(family="adex", adex_decay="exp", adex_step_order="default")
        .mechanisms(name="ampa", kind="receptor", params={"tau_ms": 2.0, "reversal_mV": 0.0})
        .mechanisms(name="gaba", kind="receptor", params={"tau_ms": 8.0, "reversal_mV": -80.0})
        .connections(name="e_e", source={"cell_type": "E"}, target={"cell_type": "E"},
                     probability=0.2, weight=0.5, mechanism="ampa", delay_ms=2.0,
                     sampling="bernoulli")
        .connections(name="e_pv", source={"cell_type": "E"}, target={"cell_type": "PV"},
                     probability=0.2, weight=1.0, mechanism="ampa", delay_ms=1.3,
                     sampling="bernoulli")
        .connections(name="pv_e", source={"cell_type": "PV"}, target={"cell_type": "E"},
                     probability=0.2, weight=-2.0, mechanism="gaba", delay_ms=0.25,
                     sampling="bernoulli")
        .connectivity(edge_seed=11)
    )
    return jtfne.construct(cfg)


def _adex_sim(seed):
    return jtfne.Simulation(
        duration_ms=DUR_MS, dt_ms=ADEX_DT_MS,
        poisson_drive={"n_sources": 560, "rate_hz": 4.0, "weight_nS": 2.5,
                       "mechanism": "ampa", "target_cell_types": ["E", "PV"],
                       "delay_ms": 2.0, "seed": seed})


def _adex_input(_model, sim):
    return float(sim.poisson_drive["rate_hz"]) > 0.0 and sim.seed == 0


class Route(NamedTuple):
    build: Callable[[], Any]
    sim_for: Callable[[int], Any]
    seeded_input: Callable[[Any, Any], bool]
    active: Callable[[np.ndarray, np.ndarray], bool]

ROUTES = {
    "izhikevich": Route(_izh_model, _izh_sim, _izh_input, _spiking),
    "homeostatic_ei": Route(_hei_model, _hei_sim, _hei_input, _spiking),
    "lif": Route(_lif_model, _lif_sim, _lif_input, _spiking),
    "rate": Route(_rate_model, _rate_sim, _rate_input, _rate_varies),
    "adex": Route(_adex_model, _adex_sim, _adex_input, _spiking),
}


def _hh_model():
    """Smallest hh-family builder used in tests/ (same shape as
    tests/test_construct_golden_snapshot.py::_hh_test_config)."""
    cfg = (
        jtfne.configuration()
        .network(n=10, cell_types={"E": 0.6, "Ig": 0.2, "Il": 0.2})
        .emitter(family="hh")
        .mechanisms(name="ampa", kind="receptor",
                    params={"tau_ms": 2.0, "reversal_mV": 0.0, "tau_r_ms": 0.2,
                            "slope_mV": 5.0, "v_th_mV": -20.0, "s0": 0.1})
        .connections(name="e_all", source={"cell_type": "E"}, target={},
                     probability=None, weight=2.5, mechanism="ampa",
                     sign="excitatory")
        .connectivity(edge_seed=0)
    )
    return jtfne.construct(cfg)


def _hh_sim(seed):
    return jtfne.Simulation(duration_ms=2.0, dt_ms=DT_MS, seed=seed)


def test_hh_seed_nonzero_refused():
    """seed != 0 must raise: the hh route has no noise, so there is no keyed
    randomness for Simulation.seed to drive."""
    model = _hh_model()
    with pytest.raises(ValueError, match="does not consume Simulation.seed"):
        model.simulate(_hh_sim(1))


def test_hh_seed_zero_deterministic_and_non_constant():
    model = _hh_model()
    v_a = np.asarray(model.simulate(_hh_sim(0)).V_m, dtype=float)
    v_b = np.asarray(model.simulate(_hh_sim(0)).V_m, dtype=float)
    assert np.array_equal(v_a, v_b), "seed 0 run twice must give bit-identical V_m"
    assert float(v_a.std()) > 0.0, "V trace must be non-constant (else this passes on an empty run)"


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_same_seed_reproduces_and_seed_1_differs(route):
    spec = ROUTES[route]
    model = spec.build()
    assert spec.seeded_input(model, spec.sim_for(0)), "fixture must hold a seeded random input"
    spikes_a, v_a = _observe(model.simulate(spec.sim_for(0)))
    spikes_b, v_b = _observe(model.simulate(spec.sim_for(0)))
    spikes_c, v_c = _observe(model.simulate(spec.sim_for(1)))
    assert spec.active(spikes_a, v_a), "fixture must be active: spikes > 0 (rate: V_m varies)"
    assert np.array_equal(spikes_a, spikes_b), "the same seed must give identical spikes"
    assert np.array_equal(v_a, v_b), "the same seed must give identical V_m"
    assert not np.array_equal(v_a, v_c), "seeds differ: seed 0 and seed 1 must give different V_m"


# ---- R39 seed-batch parity, shape, gradient and refusal ----
# Moved here from tests/test_f5_seed_batch_routes.py (tree-size budget).
# F5 seed-batch routes (checklist F5, plan row R39): ``simulate_adex_seed_batch`` and
# ``simulate_lif_seed_batch`` in ``jaxfne/_model_simulate.py``.
#
# Per route: seed parity (row i equals the serial run for seeds[i]), output shapes, gradients,
# and refusals (bad seed lists, wrong emitter family, a non-default Simulation seed, and the
# plasticity and inhibition refusals the route docstrings and bodies name).
#
# Tolerance: spikes are compared bitwise. V_m is compared with rtol 0 and atol 1e-4 mV, the
# bound the seed-batch contract tests in tests/test_adex_route.py and tests/test_lif_tensor_route.py
# already use for float32 codegen drift across jax builds. Restated AdEx promise (HN, 2026-12-25,
# VERDICT_SCALE.md): 1e-4 mV away from spikes, identical spikes, and a time shift below 1e-4 ms
# on the upstroke. Existing test limits stay unchanged.
#
# Gradients: neither route exposes a differentiable argument. A traced drive amplitude is refused
# by the serial and the batch path alike (AdEx: the drive validation names ``weight_nS``; LIF: a
# ConcretizationTypeError when ``float()`` meets the traced amplitude). No documented gradient contract exists, so the
# gradient tests assert that both paths refuse the same way, and they never invent a gradient.
ADEX_N = 60
ADEX_DUR_MS = 50.0
ADEX_DRIVE = {
    "n_sources": 560, "rate_hz": 4.0, "weight_nS": 2.5, "mechanism": "ampa",
    "target_cell_types": ["E", "PV"], "delay_ms": 2.0, "seed": 7,
}

# LIF fixture: one L4 layer of 6 cells (E and PV) with one AMPA edge type, as in
# tests/test_lif_tensor_route.py.
LIF_DT_MS = 0.5
LIF_DUR_MS = 20.0
LIF_N = 6
LIF_DRIVE = {"rate_hz": 50.0, "amplitude": 100.0}

V_RTOL = 0.0
V_ATOL_MV = 1e-4

BAD_SEEDS = [[], 5, [1.5], [True], [[1, 2]], "12", np.array([[1, 2], [3, 4]])]
BAD_SEED_IDS = ["empty", "scalar", "float", "bool", "nested", "string", "array2d"]


def _adex_cfg():
    cell_types = {"E": 0.8, "PV": 0.1, "SOM": 0.1}
    return (
        jtfne.Configuration()
        .network(name="adex60", n=ADEX_N, cell_types=cell_types)
        .emitter(family="adex", adex_decay="exp", adex_step_order="default")
        .mechanisms(name="ampa", kind="receptor", params={"tau_ms": 2.0, "reversal_mV": 0.0})
        .mechanisms(name="gaba", kind="receptor", params={"tau_ms": 8.0, "reversal_mV": -80.0})
        .connections(name="e_e", source={"cell_type": "E"}, target={"cell_type": "E"},
                     probability=0.2, weight=0.5, mechanism="ampa", delay_ms=2.0,
                     sampling="bernoulli")
        .connections(name="e_pv", source={"cell_type": "E"}, target={"cell_type": "PV"},
                     probability=0.2, weight=1.0, mechanism="ampa", delay_ms=1.3,
                     sampling="bernoulli")
        .connections(name="pv_e", source={"cell_type": "PV"}, target={"cell_type": "E"},
                     probability=0.2, weight=-2.0, mechanism="gaba", delay_ms=0.25,
                     sampling="bernoulli")
        .connections(name="som_e", source={"cell_type": "SOM"}, target={"cell_type": "E"},
                     probability=0.2, weight=1.0, mechanism="gaba", delay_ms=0.8,
                     sampling="bernoulli")
        .connectivity(edge_seed=11)
    )


def _r39_adex_sim(weight_nS=2.5, drive_seed=7, **sim_kwargs):
    """AdEx Simulation with the external drive; ``drive_seed`` is the drive's own seed."""
    drive = dict(ADEX_DRIVE, weight_nS=weight_nS, seed=drive_seed)
    return jtfne.Simulation(duration_ms=ADEX_DUR_MS, dt_ms=ADEX_DT_MS,
                            poisson_drive=drive, **sim_kwargs)


def _nt(*args, **kwargs):
    return nt.NeuronType.make(*args, **kwargs)


def _lif_tensor(local_inhibition=None):
    conn = nt.InterConnection(
        source_layer="L4", source_neuron_type="E",
        target_layer="L4", target_neuron_type="E",
        mechanism="AMPA", static=nt.StaticParams(dT_ms=5.0),
        delay_ms=1.0, local_inhibition=local_inhibition,
    )
    geometry = None
    if local_inhibition is not None:
        # One retinotopic point: all cells share one group, so the inhibition cap is live.
        geometry = nt.Geometry3D(x_range=(0.0, 0.0), y_range=(0.0, 0.0))
    layer = nt.Layer(
        name="L4", n_neurons=LIF_N,
        neuron_types=[_nt("E"), _nt("PV")],
        **({"geometry": geometry} if geometry is not None else {}),
    )
    return nt.NeuronalTensor(
        name="lif-f5",
        areas=[nt.Area(name="V1", layers=[layer], inter_connections=[conn])],
    )


def _r39_lif_model(tensor=None):
    runtime = nt.RuntimeConfiguration(
        seed=0, dt_ms=LIF_DT_MS, emitter="lif", duration_ms=LIF_DUR_MS)
    return jtfne.construct(_lif_tensor() if tensor is None else tensor, runtime)


def _r39_lif_sim(seed=None, poisson=None, **kwargs):
    """LIF Simulation with the Poisson drive; ``seed`` is the Simulation seed (serial path)."""
    base = dict(
        duration_ms=LIF_DUR_MS, dt_ms=LIF_DT_MS,
        poisson_drive=dict(LIF_DRIVE if poisson is None else poisson),
        runtime=jtfne.RuntimeConfig(recurrent_backend="edge_list"),
    )
    if seed is not None:
        base["seed"] = seed
    base.update(kwargs)
    return jtfne.Simulation(**base)


@pytest.fixture(scope="module")
def adex_model():
    return jtfne.construct(_adex_cfg())


@pytest.fixture(scope="module")
def lif_model():
    return _r39_lif_model()


# --- AdEx: seed parity ---------------------------------------------------------------------

def test_adex_seed_batch_rows_match_serial_runs(adex_model):
    """Row k equals the serial run with drive seed seeds[k]: spikes bitwise, V_m within the bound.

    The seed order [7, 9, 8] is neither sorted nor reversal-symmetric, so a reversed or
    shifted batch puts the wrong seed in some row and fails."""
    seeds = [7, 9, 8]
    out = simulate_adex_seed_batch(adex_model, _r39_adex_sim(), seeds)
    spk = np.asarray(out["spikes"])
    assert not np.array_equal(spk[0], spk[1]), "seeds 7 and 9 must give different spike trains"
    for k, s in enumerate(seeds):
        ref = adex_model.simulate(_r39_adex_sim(drive_seed=s))
        r_spk = np.asarray(ref.spikes)
        assert int(r_spk.sum()) > 0, f"fixture must spike at seed {s}"
        assert np.array_equal(spk[k], r_spk), f"spike mismatch at row {k} (seed {s})"
        np.testing.assert_allclose(
            np.asarray(out["V_m"][k]), np.asarray(ref.V_m), rtol=V_RTOL, atol=V_ATOL_MV,
            err_msg=f"V_m mismatch at row {k} (seed {s})")


# --- AdEx: shapes --------------------------------------------------------------------------

def test_adex_seed_batch_shapes_lead_with_the_seed_count(adex_model):
    """Leading dimension is len(seeds); trailing dimensions equal the single-run shapes."""
    seeds = [7, 8, 9]
    serial = adex_model.simulate(_r39_adex_sim(drive_seed=7))
    assert int(np.asarray(serial.spikes).sum()) > 0, "fixture must spike"
    single_spk = np.asarray(serial.spikes).shape
    single_v = np.asarray(serial.V_m).shape
    out = simulate_adex_seed_batch(adex_model, _r39_adex_sim(), seeds)
    assert np.asarray(out["spikes"]).shape == (len(seeds),) + single_spk
    assert np.asarray(out["V_m"]).shape == (len(seeds),) + single_v
    # Per-neuron state (V, w, ref) and per-neuron-per-receptor conductance g (ampa, gaba).
    for key in ("V", "w", "ref"):
        assert np.asarray(out["final"][key]).shape == (len(seeds), ADEX_N), key
    assert np.asarray(out["final"]["g"]).shape == (len(seeds), ADEX_N, 2), "g"
    assert [int(s) for s in out["metadata"]["seeds"]] == seeds
    assert int(out["metadata"]["n_steps"]) == single_spk[0]

    one = simulate_adex_seed_batch(adex_model, _r39_adex_sim(), [7])
    assert np.asarray(one["spikes"]).shape == (1,) + single_spk
    assert np.asarray(one["V_m"]).shape == (1,) + single_v


# --- AdEx: gradients -----------------------------------------------------------------------

def test_adex_seed_batch_grad_refused_like_serial(adex_model):
    """jax.grad of a V_m readout w.r.t. the drive weight: the serial and batch paths both refuse.

    The traced weight fails the drive validation (it names poisson_drive and weight_nS). The
    batch must refuse too, never return a gradient the serial path does not give."""
    ref = adex_model.simulate(_r39_adex_sim(drive_seed=7))
    assert int(np.asarray(ref.spikes).sum()) > 0, "fixture must spike"

    def serial_loss(w):
        return jnp.sum(jnp.asarray(adex_model.simulate(_r39_adex_sim(weight_nS=w, drive_seed=7)).V_m))

    def batch_loss(w):
        out = simulate_adex_seed_batch(adex_model, _r39_adex_sim(weight_nS=w), [7, 8])
        return jnp.sum(jnp.asarray(out["V_m"]))

    with pytest.raises(ValueError, match="weight_nS"):
        jax.grad(serial_loss)(2.5)
    with pytest.raises(ValueError, match="weight_nS"):
        jax.grad(batch_loss)(2.5)


# --- AdEx: refusals ------------------------------------------------------------------------

@pytest.mark.parametrize("bad", BAD_SEEDS, ids=BAD_SEED_IDS)
def test_adex_seed_batch_refuses_bad_seed_lists(adex_model, bad):
    with pytest.raises(ValueError, match="non-empty sequence of int seeds"):
        simulate_adex_seed_batch(adex_model, _r39_adex_sim(), bad)


def test_adex_seed_batch_refuses_a_lif_model(lif_model):
    with pytest.raises(ValueError, match="only realized for emitter family 'adex'"):
        simulate_adex_seed_batch(lif_model, _r39_lif_sim(), [7, 8])


def test_adex_seed_batch_refuses_a_nondefault_simulation_seed(adex_model):
    with pytest.raises(ValueError, match="does not consume Simulation.seed"):
        simulate_adex_seed_batch(adex_model, _r39_adex_sim(seed=3), [7, 8])


def test_adex_seed_batch_refuses_plasticity(adex_model):
    sim = _r39_adex_sim(runtime=jtfne.RuntimeConfig(recurrent_backend="edge_list", enable_hdp=True))
    with pytest.raises(ValueError, match="not realized on simulate_adex_seed_batch"):
        simulate_adex_seed_batch(adex_model, sim, [7, 8])


_BATCH_UNCONSUMED_RUNTIME_CASES = [
    ("recurrent_backend", {"recurrent_backend": "dense"}),
    ("enable_homeostasis", {"enable_homeostasis": True}),
    (
        "homeostasis_params",
        {"homeostasis_params": {**jtfne.RuntimeConfig().homeostasis_params, "k_gain": 2.0}},
    ),
    ("synaptic_kernel", {"synaptic_kernel": "receptor_exponential"}),
    ("vmap", {"vmap": True}),
    ("vmap", {"vmap": "auto"}),
    ("jit", {"jit": False}),
    (
        "hdp_params",
        {"enable_hdp": False, "hdp_params": {**jtfne.RuntimeConfig().hdp_params, "alpha": 0.1}},
    ),
]


@pytest.mark.parametrize(
    "field,rt_kw",
    _BATCH_UNCONSUMED_RUNTIME_CASES,
    ids=[f"{f}-{k}" if k != {"vmap": "auto"} else "vmap-auto" for f, k in _BATCH_UNCONSUMED_RUNTIME_CASES],
)
def test_adex_seed_batch_refuses_unconsumed_runtime_fields(adex_model, field, rt_kw):
    rt = {"recurrent_backend": "edge_list", **rt_kw}
    sim = _r39_adex_sim(runtime=jtfne.RuntimeConfig(**rt))
    with pytest.raises(ValueError, match=field):
        simulate_adex_seed_batch(adex_model, sim, [7, 8])


@pytest.mark.parametrize(
    "key,sim_dt,sim_dur",
    [("dt_ms", 0.2, 10.0), ("duration_ms", 0.1, 20.0)],
)
def test_adex_seed_batch_refuses_conflicting_cfg_metadata(key, sim_dt, sim_dur):
    cfg = (
        jtfne.Configuration()
        .runtime(dt_ms=0.1, duration_ms=10.0)
        .network(name="adex_meta", n=20, cell_types={"E": 0.8, "PV": 0.2})
        .emitter(family="adex", adex_decay="exp", adex_step_order="default")
        .mechanisms(name="ampa", kind="receptor", params={"tau_ms": 2.0, "reversal_mV": 0.0})
        .connections(
            name="e_e", source={"cell_type": "E"}, target={"cell_type": "E"},
            probability=0.2, weight=0.5, mechanism="ampa", delay_ms=1.0, sampling="bernoulli",
        )
        .connectivity(edge_seed=11)
    )
    model = jtfne.construct(cfg)
    sim = jtfne.Simulation(
        duration_ms=sim_dur, dt_ms=sim_dt,
        runtime=jtfne.RuntimeConfig(recurrent_backend="edge_list"),
    )
    with pytest.raises(ValueError, match=key):
        simulate_adex_seed_batch(model, sim, [7, 8])


# --- LIF: seed parity ----------------------------------------------------------------------

def test_lif_seed_batch_rows_match_serial_runs(lif_model):
    """Row k equals the serial run with Simulation(seed=seeds[k]): spikes bitwise, V_m within
    the bound. Each serial run must spike, so a silent batch cannot pass."""
    seeds = [11, 13, 12]
    out = simulate_lif_seed_batch(lif_model, _r39_lif_sim(), seeds)
    spk = np.asarray(out["spikes"])
    assert not np.array_equal(spk[0], spk[1]), "seeds 11 and 13 must give different spike trains"
    for k, s in enumerate(seeds):
        ref = lif_model.simulate(_r39_lif_sim(seed=s))
        r_spk = np.asarray(ref.spikes)
        assert int(r_spk.sum()) > 0, f"fixture must spike at seed {s}"
        assert np.array_equal(spk[k], r_spk), f"spike mismatch at row {k} (seed {s})"
        np.testing.assert_allclose(
            np.asarray(out["V_m"][k]), np.asarray(ref.V_m), rtol=V_RTOL, atol=V_ATOL_MV,
            err_msg=f"V_m mismatch at row {k} (seed {s})")


# --- LIF: shapes ---------------------------------------------------------------------------

def test_lif_seed_batch_shapes_lead_with_the_seed_count(lif_model):
    """Leading dimension is len(seeds); spikes and V_m trail the single-run shape; w_final is
    (seeds, edges)."""
    seeds = [11, 12, 13]
    serial = lif_model.simulate(_r39_lif_sim(seed=11))
    assert int(np.asarray(serial.spikes).sum()) > 0, "fixture must spike"
    single_spk = np.asarray(serial.spikes).shape
    assert single_spk[1] == LIF_N
    n_edges = int(np.asarray(lif_edge_arrays(lif_model)["weight"]).shape[0])
    assert n_edges > 0, "fixture must carry edges"
    out = simulate_lif_seed_batch(lif_model, _r39_lif_sim(), seeds)
    assert np.asarray(out["spikes"]).shape == (len(seeds),) + single_spk
    assert np.asarray(out["V_m"]).shape == (len(seeds),) + single_spk
    assert np.asarray(out["w_final"]).shape == (len(seeds), n_edges)
    assert [int(s) for s in out["metadata"]["seeds"]] == seeds

    one = simulate_lif_seed_batch(lif_model, _r39_lif_sim(), [11])
    assert np.asarray(one["spikes"]).shape == (1,) + single_spk


# --- LIF: gradients ------------------------------------------------------------------------

def test_lif_seed_batch_grad_refused_like_serial(lif_model):
    """jax.grad of a V_m readout w.r.t. the Poisson amplitude: the serial and batch paths both
    refuse with a concretization error (a traced amplitude has no concrete value)."""
    ref = lif_model.simulate(_r39_lif_sim(seed=11))
    assert int(np.asarray(ref.spikes).sum()) > 0, "fixture must spike"

    def serial_loss(a):
        sim = _r39_lif_sim(seed=11, poisson={"rate_hz": 50.0, "amplitude": a})
        return jnp.sum(jnp.asarray(lif_model.simulate(sim).V_m))

    def batch_loss(a):
        sim = _r39_lif_sim(poisson={"rate_hz": 50.0, "amplitude": a})
        return jnp.sum(jnp.asarray(simulate_lif_seed_batch(lif_model, sim, [11, 12])["V_m"]))

    with pytest.raises(TypeError, match="concrete value"):
        jax.grad(serial_loss)(100.0)
    with pytest.raises(TypeError, match="concrete value"):
        jax.grad(batch_loss)(100.0)


# --- LIF: refusals -------------------------------------------------------------------------

@pytest.mark.parametrize("bad", BAD_SEEDS, ids=BAD_SEED_IDS)
def test_lif_seed_batch_refuses_bad_seed_lists(lif_model, bad):
    with pytest.raises(ValueError, match="non-empty sequence of int seeds"):
        simulate_lif_seed_batch(lif_model, _r39_lif_sim(), bad)


def test_lif_seed_batch_refuses_an_adex_model(adex_model):
    with pytest.raises(ValueError, match="only realized for emitter family 'lif'"):
        simulate_lif_seed_batch(adex_model, _r39_adex_sim(), [11, 12])


def test_lif_seed_batch_refuses_a_nondefault_simulation_seed(lif_model):
    with pytest.raises(ValueError, match="does not consume Simulation.seed"):
        simulate_lif_seed_batch(lif_model, _r39_lif_sim(seed=3), [11, 12])


def test_lif_seed_batch_refuses_a_pinned_drive_seed(lif_model):
    """A template pinning poisson_drive['seed'] is refused: members ride the seeds argument."""
    sim = _r39_lif_sim(poisson={"rate_hz": 50.0, "amplitude": 100.0, "seed": 5})
    with pytest.raises(ValueError, match="refuses a template pinning poisson_drive"):
        simulate_lif_seed_batch(lif_model, sim, [11, 12])


def test_lif_seed_batch_refuses_hdp_without_a_registered_rule(lif_model):
    sim = _r39_lif_sim(runtime=jtfne.RuntimeConfig(recurrent_backend="edge_list", enable_hdp=True))
    with pytest.raises(ValueError, match="registered hdp_rule"):
        simulate_lif_seed_batch(lif_model, sim, [11, 12])


def test_lif_seed_batch_refuses_non_whole_step_inhibition():
    """Event-order inhibition stays on serial simulate; the batch route names the resolution.

    ``event_scan`` is not used here: its spec carries no ``rounds``, and the tensor build
    then raises KeyError in jaxfne/connectivity.py (see the report), before the route runs."""
    model = _r39_lif_model(_lif_tensor({"rounds": 1, "resolution": "event_order"}))
    with pytest.raises(ValueError, match="not realized for local_inhibition resolution"):
        simulate_lif_seed_batch(model, _r39_lif_sim(), [11, 12])


@pytest.mark.parametrize(
    "field,rt_kw",
    _BATCH_UNCONSUMED_RUNTIME_CASES,
    ids=[f"{f}-{k}" if k != {"vmap": "auto"} else "vmap-auto" for f, k in _BATCH_UNCONSUMED_RUNTIME_CASES],
)
def test_lif_seed_batch_refuses_unconsumed_runtime_fields(lif_model, field, rt_kw):
    rt = {"recurrent_backend": "edge_list", **rt_kw}
    sim = _r39_lif_sim(runtime=jtfne.RuntimeConfig(**rt))
    with pytest.raises(ValueError, match=field):
        simulate_lif_seed_batch(lif_model, sim, [11, 12])


@pytest.mark.parametrize(
    "field,kw",
    [
        ("silence", {"silence": {"fractions": {"E": 0.5}, "seed": 0}}),
        ("replace", {"replace": {"fractions": {"E": 0.5}, "rate_hz": {"E": 5.0}, "seed": 0}}),
        (
            "edge_gain",
            {"edge_gain": {"pre": "E", "post": "E", "schedule": np.ones(int(round(LIF_DUR_MS / LIF_DT_MS))) * 0.5}},
        ),
        ("ablation", {"ablation": "E_silence"}),
    ],
)
def test_lif_seed_batch_refuses_unconsumed_simulation_interventions(lif_model, field, kw):
    with pytest.raises(ValueError, match=field):
        simulate_lif_seed_batch(lif_model, _r39_lif_sim(**kw), [11, 12])


# ---- F5 equivalence: T-F5-adex (0.75) and T-F5-lif (0.75); split ruled 2026-11-28 ----
# One checker judges each route under the T-32c contract (tests/test_adex_route.py:1043): spikes
# bitwise, V_m rtol 0 and atol 1e-4 mV. Per route: a positive control (the real batch matches its
# serial references, and the fixture spikes and differs row to row), negative controls (defects
# injected at the batch output or at its caller, each the checker must catch), and a boundary
# control (a V_m shift under the bound passes, so the bound is the criterion). The defects are
# injected into arrays after the route runs; the route's own code is not changed. A failure in
# one route is not compensated by the other.

ADEX_F5_SEEDS = [7, 9, 8]
LIF_F5_SEEDS = [11, 13, 12]


def _f5_violations(spikes, v_m, refs):
    """Batch rows against serial references; ``refs[k]`` is ``(spikes, V_m)`` of the serial run
    for row k. Returns the violations; an empty list means equivalent under the contract."""
    spikes = np.asarray(spikes)
    v_m = np.asarray(v_m)
    if spikes.shape[0] != len(refs) or v_m.shape[0] != len(refs):
        return [f"row count: batch {spikes.shape[0]} vs {len(refs)} serial references"]
    bad = []
    for k, (r_spk, r_v) in enumerate(refs):
        if not np.array_equal(spikes[k], r_spk):
            bad.append(f"spikes differ at row {k}")
        if not np.allclose(v_m[k], r_v, rtol=V_RTOL, atol=V_ATOL_MV):
            bad.append(f"V_m outside the contract at row {k}")
    return bad


def _f5_cell(arr, row, flat):
    """Index tuple of element ``flat`` (row-major within the row) of batch row ``row``."""
    return (row,) + np.unravel_index(flat, np.asarray(arr)[row].shape)


def _f5_preconditions(spikes, refs):
    """The check is vacuous unless every serial run spikes and the rows differ from each other."""
    assert all(int(r_spk.sum()) > 0 for r_spk, _ in refs), "fixture must spike in every serial run"
    assert len({r_spk.tobytes() for r_spk, _ in refs}) == len(refs), \
        "serial runs must have distinct spike trains"
    assert len({np.asarray(spikes[k]).tobytes() for k in range(len(refs))}) == len(refs), \
        "batch rows must have distinct spike trains"


def _f5_positive(out, refs):
    spk, v = np.asarray(out["spikes"]), np.asarray(out["V_m"])
    _f5_preconditions(spk, refs)
    assert v.dtype == refs[0][1].dtype, "batch and serial V_m must share a precision"
    assert _f5_violations(spk, v, refs) == []


def _f5_negative(out, refs):
    spk, v = np.asarray(out["spikes"]), np.asarray(out["V_m"])
    _f5_preconditions(spk, refs)
    # caller defect: rows reversed against the seed order
    assert _f5_violations(spk[::-1], v[::-1], refs), "reversed rows must fail"
    # caller defect: row k compared with the serial reference of the next seed
    assert _f5_violations(spk, v, refs[1:] + refs[:1]), "seed misassignment must fail"
    # output defect: V_m shifted just over the bound in one row
    v_hi = v.copy()
    v_hi[_f5_cell(v, 1, 0)] += 2 * V_ATOL_MV
    assert _f5_violations(spk, v_hi, refs), "V_m shift over the bound must fail"
    # output defect: one spike flipped in one row (removed at the first spike of row 0)
    spk_x = spk.copy()
    cell = _f5_cell(spk, 0, int(np.flatnonzero(spk[0])[0]))
    spk_x[cell] = 0 if spk_x[cell] else 1
    assert _f5_violations(spk_x, v, refs), "a flipped spike must fail"


def _f5_boundary(out, refs):
    spk, v = np.asarray(out["spikes"]), np.asarray(out["V_m"])
    _f5_preconditions(spk, refs)
    v_lo = v.copy()
    v_lo[_f5_cell(v, 1, 0)] += 0.5 * V_ATOL_MV
    assert _f5_violations(spk, v_lo, refs) == [], "a V_m shift under the bound must pass"


@pytest.fixture(scope="module")
def adex_f5(adex_model):
    """Batch output and serial references for T-F5-adex: one model, one Simulation template,
    the drive seed the only difference between the serial runs."""
    out = simulate_adex_seed_batch(adex_model, _r39_adex_sim(), ADEX_F5_SEEDS)
    refs = []
    for s in ADEX_F5_SEEDS:
        sig = adex_model.simulate(_r39_adex_sim(drive_seed=s))
        refs.append((np.asarray(sig.spikes), np.asarray(sig.V_m)))
    return out, refs


@pytest.fixture(scope="module")
def lif_f5(lif_model):
    """Batch output and serial references for T-F5-lif: one model, the Simulation seed the only
    difference between the serial runs."""
    out = simulate_lif_seed_batch(lif_model, _r39_lif_sim(), LIF_F5_SEEDS)
    refs = []
    for s in LIF_F5_SEEDS:
        sig = lif_model.simulate(_r39_lif_sim(seed=s))
        refs.append((np.asarray(sig.spikes), np.asarray(sig.V_m)))
    return out, refs


def test_f5_adex_positive_control(adex_f5):
    _f5_positive(*adex_f5)


def test_f5_adex_negative_controls(adex_f5):
    _f5_negative(*adex_f5)


def test_f5_adex_boundary_control(adex_f5):
    _f5_boundary(*adex_f5)


def test_f5_lif_positive_control(lif_f5):
    _f5_positive(*lif_f5)


def test_f5_lif_negative_controls(lif_f5):
    _f5_negative(*lif_f5)


def test_f5_lif_boundary_control(lif_f5):
    _f5_boundary(*lif_f5)


# Route-level planted defects: the real batch route, run with the seed list reversed (a defect
# at its caller), must be caught by the checker against the references in the original order.
# The route's own code is not changed; the batch output is its real output for the wrong input.


def test_f5_adex_route_planted_defect_fails(adex_model, adex_f5, adex_f5_kernel):
    out, refs = adex_f5
    _f5_adex_preconditions(out, adex_f5_kernel)
    rev = simulate_adex_seed_batch(adex_model, _r39_adex_sim(), ADEX_F5_SEEDS[::-1])
    _f5_preconditions(np.asarray(rev["spikes"]), refs)
    assert _f5_violations(rev["spikes"], rev["V_m"], refs), \
        "a route run with reversed seeds must fail the checker"
    assert any(_f5_adex_final_violations(rev["final"], k, adex_f5_kernel[k])
               for k in range(len(ADEX_F5_SEEDS))), \
        "a route run with reversed seeds must fail the final-state check"


def test_f5_lif_route_planted_defect_fails(lif_model, lif_f5):
    _, refs = lif_f5
    rev = simulate_lif_seed_batch(lif_model, _r39_lif_sim(), LIF_F5_SEEDS[::-1])
    _f5_preconditions(np.asarray(rev["spikes"]), refs)
    assert _f5_violations(rev["spikes"], rev["V_m"], refs), \
        "a route run with reversed seeds must fail the checker"


# ---- F5 AdEx output scope: final V, w, ref, g (T-F5-adex) ----
# The batch returns final V, w, ref and g per member. Each member is compared with the raw
# kernel simulate_adex run with the same drive seed, as in tests/test_adex_route.py
# test_adex_seed_batch_final_state_contract: V within V_ATOL_MV; w bitwise (that contract's
# standard); ref and g bitwise too, since no tolerance is stated for them (inferred from w).


def _f5_adex_final_violations(final, k, kernel):
    """Member k's final state against the raw kernel output; an empty list means equivalent."""
    bad = []
    if not np.allclose(np.asarray(final["V"][k]), np.asarray(kernel["V"]),
                       rtol=V_RTOL, atol=V_ATOL_MV):
        bad.append(f"final V outside the contract at row {k}")
    for key in ("w", "ref", "g"):
        if not np.array_equal(np.asarray(final[key][k]), np.asarray(kernel[key])):
            bad.append(f"final {key} differs at row {k}")
    for key in ("V", "w", "ref", "g"):
        if np.asarray(final[key][k]).dtype != np.asarray(kernel[key]).dtype:
            bad.append(f"final {key} dtype differs at row {k}")
    return bad


@pytest.fixture(scope="module")
def adex_f5_kernel(adex_model):
    """Raw kernel outputs, one per F5 drive seed, built with the drive kwargs the batch uses."""
    from jaxfne._construct_adex import adex_external_drive_kwargs, adex_kernel_args
    from jaxfne.emitters_adex import simulate_adex
    kernels = []
    for s in ADEX_F5_SEEDS:
        sim = _r39_adex_sim(drive_seed=s)
        # The batch builds its kernel with this dtype and dt (jaxfne/_model_simulate.py:3807).
        kw = adex_kernel_args(adex_model, sim.dt_ms, dtype=sim.resolved_runtime.compute_dtype)
        kernels.append(simulate_adex(**kw, **adex_external_drive_kwargs(adex_model, sim),
                                     n_steps=sim.n_steps, dt_ms=sim.dt_ms, record_v=True))
    return kernels


def _f5_adex_preconditions(out, kernels):
    """The AdEx final-state comparison is vacuous unless the fixture is live: the declared keys and
    seeds, finite output, distinct final V rows across seeds, an adapting w, a live ref (a 50-step
    countdown, zero unless a spike falls in the last 5 ms), and every g channel live per seed."""
    final = out["final"]
    assert set(final) == {"V", "w", "ref", "g"}, "the batch must return exactly the declared final state"
    assert [int(s) for s in out["metadata"]["seeds"]] == ADEX_F5_SEEDS, "metadata must echo the seeds"
    for key in ("V", "w", "ref", "g"):
        assert np.all(np.isfinite(np.asarray(final[key], dtype=float))), f"final {key} must be finite"
    assert len({np.asarray(final["V"][k]).tobytes() for k in range(len(ADEX_F5_SEEDS))}) \
        == len(ADEX_F5_SEEDS), "final V rows must be distinct across seeds"
    for k, s in enumerate(ADEX_F5_SEEDS):
        kern = kernels[k]
        assert float(np.max(np.abs(np.asarray(kern["w"])))) > 0.0, f"fixture must adapt at seed {s}"
        assert float(np.max(np.abs(np.asarray(kern["ref"])))) > 0.0, f"ref must be live at seed {s}"
        g = np.asarray(kern["g"])
        assert g.ndim == 2, f"g must carry a receptor axis, got shape {g.shape}"
        for r in range(g.shape[1]):
            assert float(np.max(np.abs(g[:, r]))) > 0.0, f"g channel {r} must be live at seed {s}"


def test_f5_adex_final_state_positive_control(adex_f5, adex_f5_kernel):
    out, _ = adex_f5
    _f5_adex_preconditions(out, adex_f5_kernel)
    for k in range(len(ADEX_F5_SEEDS)):
        assert _f5_adex_final_violations(out["final"], k, adex_f5_kernel[k]) == []


def test_f5_adex_final_state_negative_and_boundary_controls(adex_f5, adex_f5_kernel):
    out, _ = adex_f5
    _f5_adex_preconditions(out, adex_f5_kernel)
    final = out["final"]
    kern = adex_f5_kernel[1]
    # Planted defects in one cell of member 1, each the checker must catch.
    for key, delta in (("g", 1.0), ("ref", 1.0), ("V", 2 * V_ATOL_MV), ("w", 1.0)):
        planted = {name: np.array(arr, copy=True) for name, arr in final.items()}
        planted[key][_f5_cell(final[key], 1, 0)] += delta
        assert _f5_adex_final_violations(planted, 1, kern), \
            f"planted single-cell final {key} defect must fail"
    # One float32 ulp in one cell of w and of g: the checker is bitwise on both (O-F5G).
    for key in ("w", "g"):
        planted = {name: np.array(arr, copy=True) for name, arr in final.items()}
        cell = _f5_cell(final[key], 1, 0)
        planted[key][cell] = np.nextafter(planted[key][cell], np.inf)
        assert _f5_adex_final_violations(planted, 1, kern), \
            f"a one-ulp final {key} defect must fail"
    # A dtype defect alone (V stored as float64, values unchanged) must be caught by the dtype check.
    planted = {name: np.array(arr, copy=True) for name, arr in final.items()}
    planted["V"] = planted["V"].astype(np.float64)
    bad = _f5_adex_final_violations(planted, 1, kern)
    assert any("dtype" in b for b in bad), "a float64 final V must fail the dtype check"
    # A V shift at half the bound passes.
    v_ok = np.array(final["V"], copy=True)
    v_ok[_f5_cell(final["V"], 1, 0)] += 0.5 * V_ATOL_MV
    assert _f5_adex_final_violations({**final, "V": v_ok}, 1, kern) == [], \
        "a final V shift under the bound must pass"
