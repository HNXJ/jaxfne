"""Regression tests for shared compile cache on AdEx and AdEx2Comp routes."""

from __future__ import annotations

import warnings

import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jf
from jaxfne import compilation_registry
from jaxfne._model import Model
from jaxfne._model_simulate import _SHARED_COMPILED_CACHE


def _compiled_elsewhere_warnings(caught: list[warnings.WarningMessage]) -> list[warnings.WarningMessage]:
    return [
        w
        for w in caught
        if issubclass(w.category, UserWarning)
        and "was compiled again for another Model" in str(w.message)
    ]


def _make_base_cfg(family: str, *, n_neurons: int = 8, seed: int = 0) -> jf.Configuration:
    cfg = jf.Configuration()
    cfg = cfg.network(name="net", n=n_neurons, cell_types={"E": 0.5, "PV": 0.5})
    cfg = cfg.emitter(family=family, adex_decay="exp")
    cfg = cfg.runtime(seed=seed)
    if family == "adex2comp":
        for ct in ("E", "PV"):
            cfg = cfg.cell_params({"cell_type": ct}, {"alpha_soma": 0.6, "g_c_nS": 10.0})
    cfg = cfg.mechanisms(name="AMPA", kind="receptor", params={"tau_ms": 5.0, "reversal_mV": 0.0})
    conn_kw: dict = {
        "name": "ee",
        "source": {"cell_type": "E"},
        "target": {"cell_type": "E"},
        "mechanism": "AMPA",
        "weight": 0.4,
        "probability": 1.0,
        "delay_ms": 1.0,
    }
    cfg = cfg.connections(**conn_kw)
    return cfg


def _variant_models(family: str, *, n_variants: int = 4, n_neurons: int = 8) -> list[Model]:
    base = jf.construct(_make_base_cfg(family, n_neurons=n_neurons, seed=0))
    st_key = "adex" if family == "adex" else "adex2comp"
    em_base = base.params["emitter"]
    st_base = base.static[st_key]
    w_base = np.asarray(st_base["weight_nS"], dtype=np.float64)
    models: list[Model] = []
    for idx in range(n_variants):
        w_scale = 1.0 + 0.75 * idx
        drive_pA = np.linspace(450.0, 650.0, n_neurons, dtype=np.float64) + 80.0 * idx
        st_mod = {
            **st_base,
            "weight_nS": (w_base * w_scale).copy(),
            "triple_drive_pA": drive_pA.copy(),
        }
        if family == "adex":
            em_mod = em_base._replace(
                C_pF=em_base.C_pF + jnp.asarray(10.0 * idx, dtype=em_base.C_pF.dtype),
                EL_mV=em_base.EL_mV + jnp.asarray(0.5 * idx, dtype=em_base.EL_mV.dtype),
            )
        else:
            em_mod = em_base._replace(
                Cs_pF=em_base.Cs_pF + jnp.asarray(8.0 * idx, dtype=em_base.Cs_pF.dtype),
                ELs_mV=em_base.ELs_mV + jnp.asarray(0.5 * idx, dtype=em_base.ELs_mV.dtype),
            )
        models.append(
            Model(
                cfg=base.cfg,
                params={**base.params, "emitter": em_mod},
                static={**base.static, st_key: st_mod},
            )
        )
    return models


@pytest.mark.parametrize("family", ["adex", "adex2comp"])
@pytest.mark.parametrize("edge_delivery", ["all_edges", "event"])
def test_multi_model_uses_shared_compile_cache_zero_warnings_and_parity(
    family: str, edge_delivery: str
):
    models = _variant_models(family, n_variants=4, n_neurons=8)
    route_name = "simulate_adex" if family == "adex" else "simulate_adex2comp"
    rt_jit = jf.RuntimeConfig(
        recurrent_backend="edge_list",
        jit=True,
        recompilation_guard="warning",
        edge_delivery=edge_delivery,
    )
    rt_eager = jf.RuntimeConfig(
        recurrent_backend="edge_list",
        jit=False,
        edge_delivery=edge_delivery,
    )
    sim_jit = jf.Simulation(duration_ms=25.0, dt_ms=0.1, seed=0, runtime=rt_jit)
    sim_eager = jf.Simulation(duration_ms=25.0, dt_ms=0.1, seed=0, runtime=rt_eager)

    compilation_registry.reset()
    compilation_registry.set_mode("warning")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        outs = [m.simulate(sim_jit) for m in models]

    again = _compiled_elsewhere_warnings(caught)
    assert len(again) == 0, (
        f"Expected 0 compiled_elsewhere warnings for {family} ({edge_delivery}), "
        f"got {len(again)}: {[str(w.message) for w in again]}"
    )

    shared = [
        k for k in _SHARED_COMPILED_CACHE if isinstance(k, tuple) and k and k[0] == route_name
    ]
    assert len(shared) == 1, (
        f"Expected 1 shared {route_name} entry for 4 distinct models ({edge_delivery}), got {len(shared)}"
    )

    refs = [m.simulate(sim_eager) for m in models]
    assert any(float(np.asarray(r.spikes).sum()) > 0.0 for r in refs), (
        f"Fixture must spike so edge weights act ({family})"
    )
    for out, ref, m in zip(outs, refs, models):
        assert out.metadata["runtime"]["jit"] is True
        assert any(k[0] == route_name for k in m._compiled_cache)
        np.testing.assert_allclose(np.asarray(out.V_m), np.asarray(ref.V_m), rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(np.asarray(out.spikes), np.asarray(ref.spikes))

    for i in range(len(outs)):
        for j in range(i + 1, len(outs)):
            assert not np.array_equal(np.asarray(outs[i].V_m), np.asarray(outs[j].V_m))


@pytest.mark.parametrize("family", ["adex", "adex2comp"])
def test_shared_cache_with_poisson_drive_no_stale_closure(family: str):
    models = _variant_models(family, n_variants=3, n_neurons=8)
    drive = {
        "target_cell_types": ["E"],
        "n_sources": 4,
        "rate_hz": 40.0,
        "weight_nS": 1.5,
        "mechanism": "AMPA",
        "delay_ms": 1.0,
        "seed": 7,
    }
    rt_jit = jf.RuntimeConfig(
        recurrent_backend="edge_list",
        jit=True,
        recompilation_guard="exception",
        edge_delivery="all_edges",
    )
    rt_eager = jf.RuntimeConfig(
        recurrent_backend="edge_list",
        jit=False,
        edge_delivery="all_edges",
    )
    sim_jit = jf.Simulation(duration_ms=20.0, dt_ms=0.1, seed=0, poisson_drive=drive, runtime=rt_jit)
    sim_eager = jf.Simulation(duration_ms=20.0, dt_ms=0.1, seed=0, poisson_drive=drive, runtime=rt_eager)

    compilation_registry.reset()
    compilation_registry.set_mode("exception")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        outs = [m.simulate(sim_jit) for m in models]

    assert _compiled_elsewhere_warnings(caught) == []
    refs = [m.simulate(sim_eager) for m in models]
    for out, ref in zip(outs, refs):
        np.testing.assert_allclose(np.asarray(out.V_m), np.asarray(ref.V_m), rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(np.asarray(out.spikes), np.asarray(ref.spikes))
    for i in range(len(outs)):
        for j in range(i + 1, len(outs)):
            assert not np.array_equal(np.asarray(outs[i].V_m), np.asarray(outs[j].V_m))


def test_adex_shared_cache_separates_static_inputs_and_labels():
    base = jf.construct(_make_base_cfg("adex", n_neurons=8, seed=0))
    st_base = base.static["adex"]
    drive_pA = np.linspace(500.0, 700.0, 8, dtype=np.float64)
    model_a = Model(
        cfg=base.cfg,
        params=base.params,
        static={**base.static, "adex": {**st_base, "triple_drive_pA": drive_pA.copy()}},
    )
    model_delay = Model(
        cfg=base.cfg,
        params=base.params,
        static={
            **base.static,
            "adex": {
                **st_base,
                "triple_drive_pA": drive_pA.copy(),
                "delay_ms": np.full_like(np.asarray(st_base["delay_ms"], dtype=np.float64), 3.0),
            },
        },
    )
    model_tau = Model(
        cfg=base.cfg,
        params=base.params,
        static={
            **base.static,
            "adex": {
                **st_base,
                "triple_drive_pA": drive_pA.copy(),
                "receptor_tau_ms": (12.0,),
            },
        },
    )
    rt_jit = jf.RuntimeConfig(recurrent_backend="edge_list", jit=True, recompilation_guard="exception")
    rt_eager = jf.RuntimeConfig(recurrent_backend="edge_list", jit=False)
    sim_jit = jf.Simulation(duration_ms=25.0, dt_ms=0.1, seed=0, runtime=rt_jit)
    sim_eager = jf.Simulation(duration_ms=25.0, dt_ms=0.1, seed=0, runtime=rt_eager)

    compilation_registry.reset()
    compilation_registry.set_mode("exception")

    for m in (model_a, model_delay, model_tau):
        out = m.simulate(sim_jit)
        ref = m.simulate(sim_eager)
        np.testing.assert_allclose(np.asarray(out.V_m), np.asarray(ref.V_m), rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(np.asarray(out.spikes), np.asarray(ref.spikes))

    assert not np.array_equal(
        np.asarray(model_a.simulate(sim_jit).V_m),
        np.asarray(model_delay.simulate(sim_jit).V_m),
    )
    assert not np.array_equal(
        np.asarray(model_a.simulate(sim_jit).V_m),
        np.asarray(model_tau.simulate(sim_jit).V_m),
    )


def test_adex_private_copy_guards_static_mutation():
    base = jf.construct(_make_base_cfg("adex", n_neurons=8, seed=0))
    st_mut = {
        **base.static["adex"],
        "triple_drive_pA": np.full(8, 550.0, dtype=np.float64),
        "delay_ms": np.full_like(np.asarray(base.static["adex"]["delay_ms"], dtype=np.float64), 1.0),
    }
    m1 = Model(cfg=base.cfg, params=base.params, static={**base.static, "adex": st_mut})
    rt_jit = jf.RuntimeConfig(recurrent_backend="edge_list", jit=True, recompilation_guard="exception")
    sim_jit = jf.Simulation(duration_ms=20.0, dt_ms=0.1, seed=0, runtime=rt_jit)

    compilation_registry.reset()
    compilation_registry.set_mode("exception")

    out1 = m1.simulate(sim_jit)
    orig_v = np.asarray(out1.V_m).copy()
    assert np.isfinite(orig_v).all()
    # Mutate caller-owned array in place and re-run: must match eager for the new delay.
    st_mut["delay_ms"][:] = 4.0
    out2 = m1.simulate(sim_jit)
    ref2 = m1.simulate(
        jf.Simulation(duration_ms=20.0, dt_ms=0.1, seed=0, runtime=jf.RuntimeConfig(jit=False))
    )
    np.testing.assert_allclose(np.asarray(out2.V_m), np.asarray(ref2.V_m), rtol=1e-5, atol=1e-5)


def test_adex2comp_scan_unroll_in_shared_key():
    from jaxfne._model_simulate import _simulate_adex2comp

    base = jf.construct(_make_base_cfg("adex2comp", n_neurons=8, seed=0))
    st_mod = {
        **base.static["adex2comp"],
        "triple_drive_pA": np.full(8, 550.0, dtype=np.float64),
    }
    m = Model(cfg=base.cfg, params=base.params, static={**base.static, "adex2comp": st_mod})
    compilation_registry.reset()
    compilation_registry.set_mode("exception")
    for unroll in (1, 2):
        rt = jf.RuntimeConfig(
            recurrent_backend="edge_list", jit=True, recompilation_guard="exception", scan_unroll=unroll
        )
        _simulate_adex2comp(m, jf.Simulation(duration_ms=10.0, dt_ms=0.1, seed=0, runtime=rt), rt)
    entries = [k for k in _SHARED_COMPILED_CACHE if isinstance(k, tuple) and k and k[0] == "simulate_adex2comp"]
    assert len(entries) == 2
