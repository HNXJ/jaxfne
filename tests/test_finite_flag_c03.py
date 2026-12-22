"""Regression tests for C03 chunked _finite_flag nonfinite detection and jit/vmap behavior."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne.fields.diagnostics import _finite_flag


def test_finite_flag_large_concrete_clean_and_remainder_rows():
    # > 4_000_000 elements with non-divisible leading dimension (40_003 x 101 = 4_040_303).
    arr = jnp.ones((40_003, 101), dtype=jnp.float32)
    res = _finite_flag(arr)
    assert type(res) is bool
    assert res is True


@pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("row_idx", [0, 20_001, 40_002])
def test_finite_flag_large_concrete_detects_nonfinite_at_any_chunk(bad_val: float, row_idx: int):
    host = np.ones((40_003, 101), dtype=np.float32)
    host[row_idx, 50] = bad_val
    arr = jnp.asarray(host)
    res = _finite_flag(arr)
    assert type(res) is bool
    assert res is False


def test_finite_flag_preserves_jit_and_vmap_traced_booleans():
    clean = jnp.ones((2, 128), dtype=jnp.float32)
    dirty = clean.at[1, 77].set(jnp.nan)

    jitted = jax.jit(_finite_flag)
    assert bool(jitted(clean)) is True
    assert bool(jitted(dirty)) is False

    vmapped = jax.vmap(_finite_flag)
    out = vmapped(dirty)
    assert out.shape == (2,)
    assert [bool(out[0]), bool(out[1])] == [True, False]


def test_checks_of_fixed_arrays_run_inside_jit():
    """A check of a fixed array inside a compiled function gives the eager answer.

    There a jnp operation is traced even when its operands are fixed, so forcing its result to a
    Python bool raised TracerBoolConversionError.
    """
    from jaxfne.fields.probes import CanonicalSource
    from jaxfne.multiscale.pkpd import CompartmentPKParams, validate_pk_params

    clean = jnp.ones((4, 2), dtype=jnp.float32)
    dirty = clean.at[2, 1].set(jnp.nan)
    big = jnp.ones((40_003, 101), dtype=jnp.float32)
    for arr, want in ((clean, True), (dirty, False), (big, True), (big.at[40_002, 3].set(jnp.nan), False)):
        assert float(jax.jit(lambda x, arr=arr: x * _finite_flag(arr))(1.0)) == float(want)

    got = jax.jit(lambda x: x * CanonicalSource(data=clean).data)(2.0)
    np.testing.assert_array_equal(np.asarray(got), 2.0 * np.ones((4, 2)))
    with pytest.raises(ValueError, match="finite"):
        jax.jit(lambda x: x * CanonicalSource(data=dirty).data)(2.0)

    A, V = jnp.array([[-0.1]]), jnp.array([5.0])

    def checked(x, **change):
        validate_pk_params(CompartmentPKParams(**{
            "rate_matrix_per_s": A, "input_scale": 1.0, "k_e0_per_s": 0.01, "volumes_L": V, **change}))
        return x

    assert float(jax.jit(checked)(3.0)) == 3.0
    bad = (
        ("rate_matrix_per_s", A * jnp.nan), ("volumes_L", -V), ("volumes_L", V * jnp.inf),
        ("input_scale", -1.0), ("input_scale", float("nan")), ("k_e0_per_s", -1.0), ("k_e0_per_s", float("inf")),
    )
    for field, value in bad:
        for call in (checked, jax.jit(lambda x, f=field, v=value: checked(x, **{f: v}))):
            with pytest.raises(ValueError, match=field):
                call(3.0) if call is not checked else checked(3.0, **{field: value})
    # A traced parameter is not checked, so a gradient with respect to it can be taken.
    assert float(jax.grad(lambda k: checked(2.0 * k, k_e0_per_s=k))(0.01)) == 2.0
    assert float(jax.jit(lambda s: checked(s, input_scale=s))(0.5)) == 0.5


def test_record_weight_trace_false_parity_and_refusal():
    import jaxfne as jtfne
    from jaxfne.emitters import simulate_edge_recurrent_izhikevich_homeostatic

    with jax.default_device(jax.devices("cpu")[0]):
        spec = (
            jtfne.configuration()
            .network(name="c03_test", kind="balanced_ei_population", n=20, cell_types={"E": 0.8, "PV": 0.2})
            .emitter(family="izhikevich", preset="cortical_eig")
            .field(domain="laminar_column", conductivity="proxy", boundary="declared_proxy", gauge="mean_zero")
            .probe(name="p", modes=["spikes", "V_m", "source"], n_contacts=4)
        )
        model = jtfne.construct(spec)
        emitter = model.params["emitter"]
        edges = model.params["edge_list"]
        key = jax.random.PRNGKey(0)
        kw = dict(n_steps=40, dt_ms=0.5, key=key, eta=0.01, k_gain=1.0)

        v1, s1, src1, d1 = simulate_edge_recurrent_izhikevich_homeostatic(
            emitter, edges, record_weight_trace=True, **kw
        )
        v2, s2, src2, d2 = simulate_edge_recurrent_izhikevich_homeostatic(
            emitter, edges, record_weight_trace=False, **kw
        )
        assert "w_trace" in d1
        assert "w_trace" not in d2
        np.testing.assert_array_equal(np.asarray(v1), np.asarray(v2))
        np.testing.assert_array_equal(np.asarray(s1), np.asarray(s2))
        np.testing.assert_array_equal(np.asarray(src1), np.asarray(src2))
        np.testing.assert_array_equal(np.asarray(d1["w_final"]), np.asarray(d2["w_final"]))
        np.testing.assert_array_equal(np.asarray(d1["r_trace"]), np.asarray(d2["r_trace"]))

        with pytest.raises(TypeError, match="record_weight_trace must be a bool"):
            simulate_edge_recurrent_izhikevich_homeostatic(
                emitter, edges, record_weight_trace=0, **kw  # type: ignore[arg-type]
            )

    base_hp = dict(eta=0.01, k_gain=1.0)
    sig_on = jtfne.simulate(
        model,
        jtfne.Simulation(
            duration_ms=20.0,
            dt_ms=0.5,
            seed=7,
            runtime=jtfne.RuntimeConfig(
                backend="cpu",
                recurrent_backend="edge_list",
                enable_homeostasis=True,
                homeostasis_params={**base_hp, "record_weight_trace": True},
            ),
        ),
    )
    diag_on = dict(model._last_homeostasis_diag)
    sig_off = jtfne.simulate(
        model,
        jtfne.Simulation(
            duration_ms=20.0,
            dt_ms=0.5,
            seed=7,
            runtime=jtfne.RuntimeConfig(
                backend="cpu",
                recurrent_backend="edge_list",
                enable_homeostasis=True,
                homeostasis_params={**base_hp, "record_weight_trace": False},
            ),
        ),
    )
    diag_off = dict(model._last_homeostasis_diag)
    assert "w_trace" in diag_on
    assert "w_trace" not in diag_off
    np.testing.assert_array_equal(np.asarray(sig_on.spikes), np.asarray(sig_off.spikes))
    np.testing.assert_array_equal(np.asarray(diag_on["w_final"]), np.asarray(diag_off["w_final"]))

    with pytest.raises(TypeError, match="record_weight_trace"):
        jtfne.simulate(
            model,
            jtfne.Simulation(
                duration_ms=20.0,
                dt_ms=0.5,
                seed=7,
                runtime=jtfne.RuntimeConfig(
                    backend="cpu",
                    recurrent_backend="edge_list",
                    enable_homeostasis=True,
                    homeostasis_params={**base_hp, "record_weight_trace": "no"},
                ),
            ),
        )
