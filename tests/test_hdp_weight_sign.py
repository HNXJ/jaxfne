"""Plasticity keeps each edge's sign, whatever receptor index its mechanism has.

``receptor_index`` is the position of a mechanism in the declared receptor table. It says nothing
about excitation or inhibition: with AMPA and NMDA declared, NMDA is index 1; with GABA_A declared
first, GABA_A is index 0.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
import jaxfne.hdp_rules_pkpd  # noqa: F401  (registers pkpd_modulation)
from jaxfne._hdp_registrable_kernel import simulate_edge_recurrent_izhikevich_hdp_registered
from jaxfne.emitters import (
    EdgeList,
    IzhikevichParams,
    _excitatory_edges,
    simulate_edge_recurrent_izhikevich_hdp,
)

TAU_MS = {"AMPA": 2.0, "NMDA": 100.0, "GABA_A": 5.0}
CIRCUITS = {
    "ampa_gaba": (["AMPA", "GABA_A"], [("E", "E", "AMPA", 1.0), ("PV", "E", "GABA_A", -1.0)]),
    "ampa_nmda": (["AMPA", "NMDA"], [("E", "PV", "AMPA", 1.0), ("E", "E", "NMDA", 1.0)]),
    "gaba_first": (["GABA_A", "AMPA"], [("PV", "E", "GABA_A", -1.0), ("E", "E", "AMPA", 1.0)]),
}
RULES = {
    "default": {"K_HDP": 1e-3, "K_w_ctrl": 1e-3},
    "pkpd": {"hdp_rule": "pkpd_modulation", "hdp_rule_params": {"infusion_rate": 0.0}},
}


def _model(circuit: str, hdp_params: dict):
    order, connections = CIRCUITS[circuit]
    cfg = jtfne.Configuration().network(name="s", n=20, cell_types={"E": 0.8, "PV": 0.2})
    cfg = cfg.emitter(family="izhikevich")
    for name in order:
        cfg = cfg.mechanisms(name=name, kind="receptor", params={"tau_ms": TAU_MS[name]})
    for i, (source, target, mechanism, weight) in enumerate(connections):
        cfg = cfg.connections(
            name=f"c{i}", source={"cell_type": source}, target={"cell_type": target},
            probability=0.5, weight=weight, mechanism=mechanism,
        )
    cfg = cfg.runtime(enable_hdp=True, recurrent_backend="edge_list", hdp_params=hdp_params)
    cfg = cfg.probes(["spikes", "V_m"], n_contacts=4)
    cfg = cfg.field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann")
    return jtfne.construct(cfg)


@pytest.mark.parametrize("rule", sorted(RULES))
@pytest.mark.parametrize("circuit", sorted(CIRCUITS))
def test_declared_circuit_keeps_weight_signs(circuit, rule):
    model = _model(circuit, RULES[rule])
    before = np.asarray(model.params["edge_list"].weight)
    assert before.size and np.all(before != 0.0)
    jtfne.simulate(model, duration_ms=5.0, dt_ms=0.5, seed=0)
    after = np.asarray(model.last_hdp_diagnostics()["w_final"])
    np.testing.assert_array_equal(np.sign(after), np.sign(before))


def test_zero_weight_takes_its_class_from_the_index():
    w = jnp.array([0.5, -0.5, 0.0, 0.0])
    index = jnp.array([1, 0, 0, 1], dtype=jnp.int32)
    np.testing.assert_array_equal(np.asarray(_excitatory_edges(w, index)), [True, False, True, False])


def _fixture():
    """Edges 0-2 carry (+, index 1), (-, index 0), (+, index 0)."""
    n = 4
    params = IzhikevichParams(
        a=jnp.full((n,), 0.02), b=jnp.full((n,), 0.2), c=jnp.full((n,), -65.0), d=jnp.full((n,), 8.0),
        drive=jnp.zeros((n,)), sign=jnp.ones((n,)), W=jnp.zeros((n, n)),
        v0=jnp.full((n,), -65.0), u0=jnp.full((n,), -13.0), source_scale=jnp.ones((n,)),
        labels=("E",) * n, layer_labels=("L4",) * n, source_calibration_status="x",
    )
    edges = EdgeList(
        pre=jnp.array([0, 1, 2], dtype=jnp.int32), post=jnp.array([3, 3, 3], dtype=jnp.int32),
        weight=jnp.array([0.2, -0.3, 0.4], dtype=jnp.float32),
        receptor_index=jnp.array([1, 0, 0], dtype=jnp.int32),
        tau_ms=jnp.array([100.0, 5.0, 2.0], dtype=jnp.float32), source_calibration_status="x",
    )
    return params, edges


def test_default_target_is_the_inhibitory_edges():
    """With no target given, the drug rule scales the negative edge and leaves the others."""
    params, edges = _fixture()
    _, _, _, diag = simulate_edge_recurrent_izhikevich_hdp_registered(
        params, edges, 200, 1.0, jax.random.PRNGKey(0), noise_scale=0.0,
        hdp_rule="pkpd_modulation", hdp_rule_params={"infusion_rate": 5.0, "gain_w": 1.0},
    )
    before, after = np.asarray(edges.weight), np.asarray(diag["w_final"])
    np.testing.assert_allclose(after[[0, 2]], before[[0, 2]], rtol=1e-5)
    assert after[1] < 0.0 and abs(after[1] - before[1]) > 1e-3 * abs(before[1])


def test_default_kernel_moves_each_class_in_its_own_direction():
    """``signed_linear``: a depleted target weakens positive weights and strengthens negative ones."""
    params, edges = _fixture()
    state = {
        "v": params.v0, "u": params.u0, "prev_spikes": jnp.zeros((4,)), "syn_state": jnp.zeros((3,)),
        "H_final": jnp.array([1.0, 1.0, 1.0, 0.5]), "w_final": edges.weight,
    }
    _, _, _, diag = simulate_edge_recurrent_izhikevich_hdp(
        params, edges, 50, 1.0, jax.random.PRNGKey(0), noise_scale=0.0, init_state=state, K_HDP=1.0,
    )
    before, after = np.asarray(edges.weight), np.asarray(diag["w_final"])
    np.testing.assert_array_equal(np.sign(after), np.sign(before))
    change = np.abs(after) - np.abs(before)
    assert change[0] < 0.0 and change[1] > 0.0 and change[2] < 0.0
