"""N2 extension reduction-identity and planted-break verification tests.

For each N2 dynamical and plasticity extension, this suite verifies two halves
on the same execution backend:
1. Neutral / disabled configuration reproduces the baseline kernel or run
   bitwise across spikes, state traces, and weights where recorded.
2. An explicit planted break activates the extension and turns the exact same
   bitwise identity assertion red (``pytest.raises(AssertionError)``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne import neuronal_tensor as nt
from jaxfne.emitters import (
    simulate_edge_recurrent_izhikevich,
    simulate_edge_recurrent_izhikevich_owned_h_k_delayed,
    simulate_edge_recurrent_izhikevich_rbd,
    simulate_edge_recurrent_izhikevich_static_h_k_recovery,
)
from jaxfne.emitters_lif import make_lif_params, simulate_lif_edge
from jaxfne.hdp_rules_ephaptic import (
    EPHAPTIC_RULE_NAME,
    ephaptic_kernel,
    ephaptic_rule_params,
)
from jaxfne.protocol_d_biological_rbs.d1_execution import (
    _build_isolated_circuit,
    _drive_schedule,
)
from jaxfne.protocol_d_biological_rbs.d1_protocol import load_d1_spec
from jaxfne.protocol_e_integration.e2_execution import build_e2_model
from jaxfne.protocol_e_integration.e3_execution import (
    build_h_k0,
    build_owner_mask,
    owner_flat_indices,
    run_e2_reference_kernel,
)
from jaxfne.protocol_e_integration.e3_protocol import load_e3_spec
from test_hdp_reduction_identity import (
    CASES,
    _assert_cells_active,
    _core_rule_names,
    _net,
)

assert "site-packages" not in jtfne.__file__, (
    "imported jaxfne is the installed copy; run pytest from the worktree root"
)

_LIVE_CORE_RULES = _core_rule_names()
_WEIGHT_MOVING_RULES = tuple(name for name in _LIVE_CORE_RULES if CASES[name].moves_weights)


def _assert_hdp_kernel_identity(
    out: Mapping[str, np.ndarray],
    *,
    base_spikes: np.ndarray,
    base_v: np.ndarray | None,
    w0: np.ndarray,
) -> None:
    np.testing.assert_array_equal(out["spikes"].astype(np.int64), base_spikes.astype(np.int64))
    np.testing.assert_array_equal(out["w"], w0)
    if base_v is not None and "V" in out:
        np.testing.assert_array_equal(out["V"], base_v)


def _assert_signals_bitwise_equal(actual: jtfne.Signals, expected: jtfne.Signals) -> None:
    np.testing.assert_array_equal(np.asarray(actual.spikes), np.asarray(expected.spikes))
    np.testing.assert_array_equal(np.asarray(actual.V_m), np.asarray(expected.V_m))


def _assert_dict_bitwise_equal(
    actual: Mapping[str, np.ndarray],
    expected: Mapping[str, np.ndarray],
    keys: tuple[str, ...],
) -> None:
    for key in keys:
        np.testing.assert_array_equal(np.asarray(actual[key]), np.asarray(expected[key]))


def _public_ei_model(*, n: int = 40, duration_ms: float = 40.0, dt_ms: float = 0.5, seed: int = 0):
    layer = nt.Layer(
        name="L4",
        n_neurons=n,
        neuron_types=[
            nt.NeuronType.make("E", fraction=0.9),
            nt.NeuronType.make("PV", fraction=0.1),
        ],
    )
    tensor = nt.NeuronalTensor(areas=[nt.Area(name="V1", layers=[layer])], name="n2_public")
    return jtfne.construct(
        tensor,
        jtfne.RuntimeConfiguration(seed=seed, duration_ms=duration_ms, dt_ms=dt_ms),
    )


def _public_lif_model(
    emitter_params: Mapping[str, float] | None = None,
    *,
    n: int = 12,
    duration_ms: float = 20.0,
    dt_ms: float = 0.5,
    drive: float = 25.0,
    seed: int = 0,
):
    ep = dict(emitter_params) if emitter_params is not None else {}
    layer = nt.Layer(
        name="L0",
        n_neurons=n,
        neuron_types=[
            nt.NeuronType.make(
                "E",
                fraction=1.0,
                emitter="lif",
                emitter_params=ep,
                drive=drive,
            )
        ],
    )
    tensor = nt.NeuronalTensor(areas=[nt.Area(name="V1", layers=[layer])], name="n2_lif")
    return jtfne.construct(
        tensor,
        nt.RuntimeConfiguration(seed=seed, duration_ms=duration_ms, dt_ms=dt_ms, emitter="lif"),
    )


def _ephaptic_hdp_params(n: int, *, alpha: float, v_rest: float) -> dict[str, object]:
    pos = np.random.default_rng(1).uniform(0.0, 100.0, size=(n, 3))
    kernel = ephaptic_kernel(pos, sigma=15.0, cutoff=40.0)
    return {
        "hdp_rule": EPHAPTIC_RULE_NAME,
        "hdp_rule_params": ephaptic_rule_params(kernel, alpha=alpha, v_rest=v_rest),
    }


def _with_delay_steps(model: jtfne.Model, delay_steps: int) -> jtfne.Model:
    edges = model.params["edge_list"]
    updated = replace(
        edges,
        delay_steps=jnp.full((edges.n_edges,), int(delay_steps), dtype=jnp.int32),
        delay_storage="per_edge",
    )
    return jtfne.Model(
        cfg=model.cfg,
        params={**model.params, "edge_list": updated},
        static=model.static,
    )


# 1. All 8 core registered HDP rules: zero-drive bitwise identity and planted break.


def test_core_registry_matches_expected_rule_counts() -> None:
    live = _core_rule_names()
    assert len(live) == 8
    assert set(live) == set(CASES)
    assert len(_WEIGHT_MOVING_RULES) == 7


@pytest.mark.parametrize("name", _LIVE_CORE_RULES)
def test_core_hdp_rule_zero_drive_identity_and_planted_break(name: str) -> None:
    case = CASES[name]
    net = _net(case.family)
    base_spikes = net.run_base()
    _assert_cells_active(base_spikes, net)
    base_v = net.run_base_v() if net.run_base_v is not None else None

    zero_out = net.run_rule(name, case.zero(net), None)
    _assert_hdp_kernel_identity(zero_out, base_spikes=base_spikes, base_v=base_v, w0=net.w0)

    break_out = net.run_rule(name, case.nonzero(net), None)
    with pytest.raises(AssertionError):
        _assert_hdp_kernel_identity(break_out, base_spikes=base_spikes, base_v=base_v, w0=net.w0)


# 2. All 7 weight-moving core rules under all-False plasticity_mask.


@pytest.mark.parametrize("name", _WEIGHT_MOVING_RULES)
def test_plasticity_mask_all_false_freezes_weights_and_planted_break(name: str) -> None:
    case = CASES[name]
    net = _net(case.family)
    _assert_cells_active(net.run_base(), net)

    masked = net.run_rule(name, case.nonzero(net), np.zeros(net.n_edges, dtype=bool))
    np.testing.assert_array_equal(masked["w"], net.w0)

    unmasked = net.run_rule(name, case.nonzero(net), np.ones(net.n_edges, dtype=bool))
    with pytest.raises(AssertionError):
        np.testing.assert_array_equal(unmasked["w"], net.w0)


# 3. Public Model.simulate() zero-rule HDP on edge_list backend.


@pytest.mark.parametrize("rule", ["synthetic_presyn_gain", EPHAPTIC_RULE_NAME])
def test_public_model_simulate_zero_rule_hdp_identity_and_planted_break(rule: str) -> None:
    n = 40
    duration_ms = 40.0
    dt_ms = 0.5
    seed = 0
    model = _public_ei_model(n=n, duration_ms=duration_ms, dt_ms=dt_ms, seed=seed)

    free = model.simulate(
        jtfne.Simulation(
            duration_ms=duration_ms,
            dt_ms=dt_ms,
            seed=seed,
            runtime=jtfne.RuntimeConfig(recurrent_backend="edge_list"),
        )
    )
    assert (np.asarray(free.spikes) > 0.5).sum() > 0, "fixture must spike"

    if rule == "synthetic_presyn_gain":
        zero_params = {"hdp_rule": rule}
        break_params = {
            "hdp_rule": rule,
            "hdp_rule_params": {"gamma": 5.0, "k_h": 2.0, "k_w": 2.0},
        }
    else:
        zero_params = _ephaptic_hdp_params(n, alpha=0.0, v_rest=-65.0)
        break_params = _ephaptic_hdp_params(n, alpha=0.5, v_rest=-65.0)

    zero = model.simulate(
        jtfne.Simulation(
            duration_ms=duration_ms,
            dt_ms=dt_ms,
            seed=seed,
            runtime=jtfne.RuntimeConfig(
                enable_hdp=True,
                hdp_params=zero_params,
                recurrent_backend="edge_list",
            ),
        )
    )
    _assert_signals_bitwise_equal(zero, free)

    broken = model.simulate(
        jtfne.Simulation(
            duration_ms=duration_ms,
            dt_ms=dt_ms,
            seed=seed,
            runtime=jtfne.RuntimeConfig(
                enable_hdp=True,
                hdp_params=break_params,
                recurrent_backend="edge_list",
            ),
        )
    )
    with pytest.raises(AssertionError):
        _assert_signals_bitwise_equal(broken, free)


# 4. Finite conduction delays: delay_steps = 0 vs un-delayed same-backend run.


def test_finite_conduction_delay_zero_identity_and_planted_break_public() -> None:
    cfg = jtfne.suite2_net1_config(seed=7, n=6, duration_ms=20.0, dt_ms=1.0)
    undelayed_model = jtfne.construct(cfg)
    assert undelayed_model.params["edge_list"].delay_storage == "uniform_zero"
    sim = jtfne.Simulation(
        duration_ms=20.0,
        dt_ms=1.0,
        seed=1,
        runtime=jtfne.RuntimeConfig(
            dtype="float32",
            recurrent_backend="edge_list",
            enable_hdp=False,
            hdp_params={"noise_scale": 0.0},
        ),
    )

    base = undelayed_model.simulate(sim)
    assert (np.asarray(base.spikes) > 0.5).sum() > 0, "fixture must spike"

    zero_delay = _with_delay_steps(undelayed_model, 0).simulate(sim)
    _assert_signals_bitwise_equal(zero_delay, base)

    delayed = _with_delay_steps(undelayed_model, 2).simulate(sim)
    with pytest.raises(AssertionError):
        _assert_signals_bitwise_equal(delayed, base)


def test_finite_conduction_delay_zero_identity_and_planted_break_kernel() -> None:
    cfg = jtfne.suite2_net1_config(seed=7, n=6, duration_ms=20.0, dt_ms=1.0)
    undelayed_model = jtfne.construct(cfg)
    emitter = undelayed_model.params["emitter"]
    edges = undelayed_model.params["edge_list"]
    key = jax.random.PRNGKey(1)
    n_steps = 20
    dt_ms = 1.0

    v_base, sp_base, q_base, _ = simulate_edge_recurrent_izhikevich(
        emitter, edges, n_steps, dt_ms, key, dtype="float32", noise_scale=0.0
    )
    assert (np.asarray(sp_base) > 0.5).sum() > 0, "fixture must spike"
    base_out = {"V": np.asarray(v_base), "spikes": np.asarray(sp_base), "q": np.asarray(q_base)}

    zero_edges = replace(
        edges,
        delay_steps=jnp.zeros((edges.n_edges,), dtype=jnp.int32),
        delay_storage="per_edge",
    )
    v_zero, sp_zero, q_zero, _ = simulate_edge_recurrent_izhikevich_rbd(
        emitter, zero_edges, n_steps, dt_ms, key, dtype="float32", noise_scale=0.0, rbd_family="f0"
    )
    _assert_dict_bitwise_equal(
        {"V": np.asarray(v_zero), "spikes": np.asarray(sp_zero), "q": np.asarray(q_zero)},
        base_out,
        ("V", "spikes", "q"),
    )

    delayed_edges = replace(
        edges,
        delay_steps=jnp.full((edges.n_edges,), 2, dtype=jnp.int32),
        delay_storage="per_edge",
    )
    v_del, sp_del, q_del, _ = simulate_edge_recurrent_izhikevich_rbd(
        emitter,
        delayed_edges,
        n_steps,
        dt_ms,
        key,
        dtype="float32",
        noise_scale=0.0,
        rbd_family="f0",
    )
    with pytest.raises(AssertionError):
        _assert_dict_bitwise_equal(
            {"V": np.asarray(v_del), "spikes": np.asarray(sp_del), "q": np.asarray(q_del)},
            base_out,
            ("V", "spikes", "q"),
        )


# 5. Ephaptic lateral voltage coupling: alpha = 0 on Izhikevich and LIF edge_list.


def test_ephaptic_alpha_zero_identity_and_planted_break_izhikevich() -> None:
    n = 40
    duration_ms = 40.0
    dt_ms = 0.5
    seed = 0
    model = _public_ei_model(n=n, duration_ms=duration_ms, dt_ms=dt_ms, seed=seed)

    base = model.simulate(
        jtfne.Simulation(
            duration_ms=duration_ms,
            dt_ms=dt_ms,
            seed=seed,
            runtime=jtfne.RuntimeConfig(recurrent_backend="edge_list"),
        )
    )
    assert (np.asarray(base.spikes) > 0.5).sum() > 0, "fixture must spike"

    zero = model.simulate(
        jtfne.Simulation(
            duration_ms=duration_ms,
            dt_ms=dt_ms,
            seed=seed,
            runtime=jtfne.RuntimeConfig(
                recurrent_backend="edge_list",
                enable_hdp=True,
                hdp_params=_ephaptic_hdp_params(n, alpha=0.0, v_rest=-65.0),
            ),
        )
    )
    _assert_signals_bitwise_equal(zero, base)

    broken = model.simulate(
        jtfne.Simulation(
            duration_ms=duration_ms,
            dt_ms=dt_ms,
            seed=seed,
            runtime=jtfne.RuntimeConfig(
                recurrent_backend="edge_list",
                enable_hdp=True,
                hdp_params=_ephaptic_hdp_params(n, alpha=0.5, v_rest=-65.0),
            ),
        )
    )
    with pytest.raises(AssertionError):
        _assert_signals_bitwise_equal(broken, base)


def test_ephaptic_alpha_zero_identity_and_planted_break_lif() -> None:
    n = 20
    n_steps = 100
    dt_ms = 0.5
    rng = np.random.default_rng(0)
    pos = rng.uniform(0.0, 100.0, size=(n, 3))
    pre, post = np.nonzero(rng.random((n, n)) < 0.2)
    keep = pre != post
    pre, post = pre[keep], post[keep]
    weight = np.where(rng.random(pre.size) < 0.8, 2.0, -4.0)
    i_ext = jnp.asarray(rng.uniform(0.5, 2.5, size=(n_steps, n)))
    lif_params = make_lif_params(("simple",) * n)
    kernel = ephaptic_kernel(pos, sigma=15.0, cutoff=40.0)

    def _run_lif(rule: str | None, rule_params: dict[str, object] | None):
        return simulate_lif_edge(
            lif_params,
            n_steps=n_steps,
            dt_ms=dt_ms,
            edge_pre=pre,
            edge_post=post,
            edge_weight=weight,
            edge_delay_steps=np.ones(pre.size, dtype=int),
            I_ext_pA=i_ext,
            record_v=True,
            hdp_rule=rule,
            hdp_rule_params=rule_params,
        )

    base = _run_lif(None, None)
    assert np.asarray(base["spikes"]).sum() > 0, "fixture must spike"

    zero = _run_lif(EPHAPTIC_RULE_NAME, ephaptic_rule_params(kernel, alpha=0.0, v_rest=0.0))
    _assert_dict_bitwise_equal(zero, base, ("spikes", "V_mV"))

    broken = _run_lif(EPHAPTIC_RULE_NAME, ephaptic_rule_params(kernel, alpha=0.05, v_rest=0.0))
    with pytest.raises(AssertionError):
        _assert_dict_bitwise_equal(broken, base, ("spikes", "V_mV"))

    # Same check through public Model.simulate() on the LIF edge_list route.
    pub_model = _public_lif_model(n=n, duration_ms=20.0, dt_ms=0.5, drive=15.0, seed=0)
    pub_base = pub_model.simulate(
        jtfne.Simulation(
            duration_ms=20.0,
            dt_ms=0.5,
            seed=0,
            runtime=jtfne.RuntimeConfig(recurrent_backend="edge_list"),
        )
    )
    assert (np.asarray(pub_base.spikes) > 0.5).sum() > 0, "public LIF fixture must spike"
    pub_zero = pub_model.simulate(
        jtfne.Simulation(
            duration_ms=20.0,
            dt_ms=0.5,
            seed=0,
            runtime=jtfne.RuntimeConfig(
                recurrent_backend="edge_list",
                enable_hdp=True,
                hdp_params=_ephaptic_hdp_params(n, alpha=0.0, v_rest=0.0),
            ),
        )
    )
    _assert_signals_bitwise_equal(pub_zero, pub_base)

    pub_broken = pub_model.simulate(
        jtfne.Simulation(
            duration_ms=20.0,
            dt_ms=0.5,
            seed=0,
            runtime=jtfne.RuntimeConfig(
                recurrent_backend="edge_list",
                enable_hdp=True,
                hdp_params=_ephaptic_hdp_params(n, alpha=0.05, v_rest=0.0),
            ),
        )
    )
    with pytest.raises(AssertionError):
        _assert_signals_bitwise_equal(pub_broken, pub_base)


# 6. LIF hard refractory: t_ref_ms = 0.0 vs baseline LIF run.


def test_lif_hard_refractory_zero_identity_and_planted_break() -> None:
    sim = jtfne.Simulation(
        duration_ms=20.0,
        dt_ms=0.5,
        seed=0,
        runtime=jtfne.RuntimeConfig(recurrent_backend="edge_list"),
    )
    base_model = _public_lif_model({}, n=1, duration_ms=20.0, dt_ms=0.5, drive=25.0, seed=0)
    zero_model = _public_lif_model(
        {"t_ref_ms": 0.0}, n=1, duration_ms=20.0, dt_ms=0.5, drive=25.0, seed=0
    )
    break_model = _public_lif_model(
        {"t_ref_ms": 2.0}, n=1, duration_ms=20.0, dt_ms=0.5, drive=25.0, seed=0
    )

    base = base_model.simulate(sim)
    spike_idx = np.flatnonzero(np.asarray(base.spikes).reshape(-1) > 0.5)
    assert len(spike_idx) >= 2, "fixture must spike repeatedly"
    min_isi_ms = float(np.diff(spike_idx).min()) * 0.5
    assert min_isi_ms < 2.0, f"fixture ISI {min_isi_ms} ms must be shorter than planted t_ref_ms=2.0 ms"

    zero = zero_model.simulate(sim)
    _assert_signals_bitwise_equal(zero, base)

    broken = break_model.simulate(sim)
    with pytest.raises(AssertionError):
        _assert_signals_bitwise_equal(broken, base)


# 7. RBS H_K = 1 neutral reduction (Protocol D1 static H_K and Protocol E Gamma_H).


def test_rbs_static_h_k_one_identity_and_planted_break() -> None:
    spec = load_d1_spec()
    sim = spec["simulation_policy"]
    params, edges = _build_isolated_circuit(spec)
    n_steps = int(sim["n_steps"])
    dt_ms = float(sim["dt_ms"])
    dtype = str(sim["dtype"])
    noise_scale = float(sim["noise_scale"])
    sched = jnp.asarray(_drive_schedule(spec))
    key = jax.random.PRNGKey(0)
    n_neurons = int(sim["n_neurons"])

    v_base, sp_base, src_base, _ = simulate_edge_recurrent_izhikevich(
        params,
        edges,
        n_steps,
        dt_ms,
        key,
        dtype=dtype,
        drive_schedule=sched,
        noise_scale=noise_scale,
    )
    assert (np.asarray(sp_base) > 0.5).sum() > 0, "D1 fixture must spike"
    base_out = {"V_m": np.asarray(v_base), "spikes": np.asarray(sp_base), "sources": np.asarray(src_base)}

    v_one, sp_one, src_one, _ = simulate_edge_recurrent_izhikevich_static_h_k_recovery(
        params,
        edges,
        n_steps,
        dt_ms,
        key,
        h_k=jnp.ones((n_neurons,), dtype=jnp.float32),
        dtype=dtype,
        drive_schedule=sched,
        noise_scale=noise_scale,
    )
    _assert_dict_bitwise_equal(
        {"V_m": np.asarray(v_one), "spikes": np.asarray(sp_one), "sources": np.asarray(src_one)},
        base_out,
        ("V_m", "spikes", "sources"),
    )

    v_brk, sp_brk, src_brk, _ = simulate_edge_recurrent_izhikevich_static_h_k_recovery(
        params,
        edges,
        n_steps,
        dt_ms,
        key,
        h_k=jnp.full((n_neurons,), 1.2, dtype=jnp.float32),
        dtype=dtype,
        drive_schedule=sched,
        noise_scale=noise_scale,
    )
    with pytest.raises(AssertionError):
        _assert_dict_bitwise_equal(
            {"V_m": np.asarray(v_brk), "spikes": np.asarray(sp_brk), "sources": np.asarray(src_brk)},
            base_out,
            ("V_m", "spikes", "sources"),
        )


def test_rbs_owned_gamma_h_neutral_identity_and_planted_break() -> None:
    spec = load_e3_spec()
    sim = spec["simulation_policy"]
    n_steps = int(sim["n_steps"])
    dt_ms = float(sim["dt_ms"])
    seed = 11
    model = build_e2_model(zero_delays=False)
    owners = owner_flat_indices(spec)
    n_neurons = int(model.params["emitter"].n_neurons)
    tau_k = float(spec["rbs_primitive"]["dynamics_F_H"]["dynamic_mode"]["tau_K_ms"])
    h_k0_dynamic = float(spec["rbs_primitive"]["initial_perturbation"]["H_K0_dynamic"])
    owner_mask = build_owner_mask(n_neurons, owners)

    classical = run_e2_reference_kernel(model, n_steps=n_steps, dt_ms=dt_ms, seed=seed)
    assert (classical["spikes"] > 0.5).sum() > 0, "E2 fixture must spike"

    def _run_owned(*, mode: str, dynamic: bool, gamma_h_enabled: bool) -> dict[str, np.ndarray]:
        v, sp, src, _ = simulate_edge_recurrent_izhikevich_owned_h_k_delayed(
            model.params["emitter"],
            model.params["edge_list"],
            n_steps,
            dt_ms,
            jax.random.PRNGKey(seed),
            h_k0=build_h_k0(n_neurons, owners, mode=mode, h_k0_dynamic=h_k0_dynamic),
            owner_mask=owner_mask,
            tau_k_ms=tau_k,
            dynamic=dynamic,
            gamma_h_enabled=gamma_h_enabled,
            dtype="float32",
            noise_scale=0.0,
        )
        return {
            "V_m": np.asarray(v, dtype=np.float64),
            "spikes": np.asarray(sp, dtype=np.float64),
            "sources": np.asarray(src, dtype=np.float64),
        }

    # Neutral arm N0 (H_K = 1, Gamma_H disabled) and arm N1 (H_K != 1, Gamma_H disabled).
    neutral_n0 = _run_owned(mode="E3-null", dynamic=False, gamma_h_enabled=False)
    neutral_n1 = _run_owned(mode="E3-dynamic", dynamic=True, gamma_h_enabled=False)
    _assert_dict_bitwise_equal(neutral_n0, classical, ("V_m", "spikes", "sources"))
    _assert_dict_bitwise_equal(neutral_n1, classical, ("V_m", "spikes", "sources"))

    # Planted break arm D: H_K != 1 with active Gamma_H coupling.
    broken_d = _run_owned(mode="E3-dynamic", dynamic=True, gamma_h_enabled=True)
    with pytest.raises(AssertionError):
        _assert_dict_bitwise_equal(broken_d, classical, ("V_m", "spikes", "sources"))
