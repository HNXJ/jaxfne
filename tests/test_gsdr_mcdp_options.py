"""GSDR-MCDP departures from the authors' optimizer, as explicit options.

Defaults keep the old numbers bit for bit and depart from the authors' public
``optimizers.py`` (GSDR) on three points; each option (except ``a_rule="judged"``,
a variant not in their code) follows it on one point: the walked weight ``a`` is used
in the step that draws it (``a_rule``), the step multiplier is
``t**2 * (1 - exp(-t / tau))`` with ``t`` the steps since the last best
(``lambda_schedule``), and a reset also restores the inner optimizer state
(``reset_inner_state``). All checks use toy functions only.
"""

import hashlib

import numpy as np
import pytest

# Hash of the default-option trajectory below, recorded from the code before
# the options existed (sha256 of float32 bytes: params, updates, a, a_proposed).
DEFAULT_TRAJECTORY_SHA256 = "eaef318561d5207acf29fd256f5ec034854d5675f03863919f9387c2e21fdbfd"


def _rastrigin(x):
    import jax.numpy as jnp

    return 10.0 * x.shape[0] + jnp.sum(x**2 - 10.0 * jnp.cos(2.0 * jnp.pi * x))


def _trajectory(n_steps=80, seed=3, **options):
    import jax
    import jax.numpy as jnp
    import optax

    from jaxfne.optim.gsdr import gsdr_mcdp_transform

    tx = gsdr_mcdp_transform(
        inner_optimizer=optax.sgd(0.02, momentum=0.4),
        a_init=0.2,
        a_dynamic=True,
        a_step=0.1,
        **options,
    )
    x = jnp.asarray([2.3, -1.7], dtype=jnp.float32)
    state = tx.init(x)
    ones = jnp.ones(2, dtype=jnp.float32)
    key = jax.random.PRNGKey(seed)
    xs, us, a_acc, a_prop = [], [], [], []
    for t in range(n_steps):
        value, grad = jax.value_and_grad(_rastrigin)(x)
        upd, state = tx.update(
            grad, state, x, loss=float(value), key=jax.random.fold_in(key, t), mcdp=ones
        )
        xs.append(np.asarray(x))
        us.append(np.asarray(upd))
        a_acc.append(np.float32(state[0].a))
        a_prop.append(np.float32(state[0].a_proposed))
        x = x + upd
    return xs, us, a_acc, a_prop, state


def _hash(xs, us, a_acc, a_prop):
    h = hashlib.sha256()
    for part in (xs, us, a_acc, a_prop):
        h.update(np.asarray(part, dtype=np.float32).tobytes())
    return h.hexdigest()


def _default_digest():
    parts = [[], [], [], []]
    resets = 0
    accepted_values = set()
    for seed in (1, 2, 3):
        *run, state = _trajectory(n_steps=60, seed=seed)
        for dest, src in zip(parts, run):
            dest.extend(src)
        resets += state[0].reset_counter
        accepted_values.update(float(v) for v in run[2])
    return _hash(*parts), resets, accepted_values


def test_defaults_reproduce_old_trajectory_bit_for_bit():
    pytest.importorskip("optax")
    from jaxfne._runtime_config import _device_scope

    # DEFAULT_TRAJECTORY_SHA256 was recorded on CPU float32; GPU float32 rounds differently.
    with _device_scope("cpu"):
        digest, resets, accepted_values = _default_digest()
    assert resets > 0 and len(accepted_values) > 3  # resets happen and `a` moves
    assert digest == DEFAULT_TRAJECTORY_SHA256


def test_explicit_old_option_values_equal_defaults():
    pytest.importorskip("optax")
    base = _trajectory()
    explicit = _trajectory(
        a_rule="legacy", lambda_schedule="constant", reset_inner_state=False
    )
    for left, right in zip(base[:4], explicit[:4]):
        assert np.array_equal(np.asarray(left), np.asarray(right))


def test_option_values_are_validated():
    pytest.importorskip("optax")
    from jaxfne.optim.gsdr import gsdr_mcdp_transform

    with pytest.raises(ValueError):
        gsdr_mcdp_transform(a_rule="sometimes")
    with pytest.raises(ValueError):
        gsdr_mcdp_transform(lambda_schedule="quadratic")
    with pytest.raises(ValueError):
        gsdr_mcdp_transform(lambda_tau=0.0)


def _delta_for(key, params):
    """Stochastic delta at a=1, lambda_d=1, constant schedule (inner step off)."""
    import jax.numpy as jnp

    from jaxfne.optim.gsdr import gsdr_mcdp_transform

    tx = gsdr_mcdp_transform(a_init=1.0, a_dynamic=False)
    upd, _ = tx.update(
        jnp.zeros_like(params), tx.init(params), params=params, loss=5.0, key=key,
        mcdp=jnp.ones_like(params),
    )
    return np.asarray(upd)


def test_judged_a_is_used_in_the_step_that_draws_it():
    pytest.importorskip("optax")
    import jax
    import jax.numpy as jnp

    from jaxfne.optim.gsdr import gsdr_mcdp_transform

    params = jnp.asarray([1.0, 2.0])
    key = jax.random.PRNGKey(11)
    delta = _delta_for(key, params)
    kw = dict(a_init=0.0, a_dynamic=True, a_step=0.3)
    zero = jnp.zeros(2)
    ones = jnp.ones(2)

    legacy = gsdr_mcdp_transform(**kw)
    upd_l, _ = legacy.update(zero, legacy.init(params), params=params, loss=5.0,
                             key=key, mcdp=ones)
    assert np.array_equal(np.asarray(upd_l), np.zeros(2))  # accepted a is 0

    judged = gsdr_mcdp_transform(a_rule="judged", **kw)
    upd_j, st = judged.update(zero, judged.init(params), params=params, loss=5.0,
                              key=key, mcdp=ones)
    used = st[0].a_proposed
    assert used != 0.0
    np.testing.assert_allclose(np.asarray(upd_j), used * delta, rtol=1e-6)


def test_judged_proposal_kept_on_improvement_and_reverted_otherwise():
    pytest.importorskip("optax")
    import jax
    import jax.numpy as jnp

    from jaxfne.optim.gsdr import gsdr_mcdp_transform

    params = jnp.asarray([1.0])
    zero, ones = jnp.zeros(1), jnp.ones(1)
    tx = gsdr_mcdp_transform(a_rule="judged", a_init=0.4, a_dynamic=True, a_step=0.1)
    key = jax.random.PRNGKey(2)
    _, s1 = tx.update(zero, tx.init(params), params=params, loss=5.0, key=key, mcdp=ones)
    used1 = s1[0].a_proposed
    assert s1[0].a == 0.4  # nothing has been judged yet
    _, s_worse = tx.update(zero, s1, params=params, loss=6.0,
                           key=jax.random.fold_in(key, 1), mcdp=ones)
    assert s_worse[0].a == s1[0].a  # step that used `used1` did not improve
    _, s_better = tx.update(zero, s1, params=params, loss=4.0,
                            key=jax.random.fold_in(key, 1), mcdp=ones)
    assert s_better[0].a == used1  # step that used `used1` improved


def test_judged_a_moves_off_zero_where_the_stochastic_term_helps():
    pytest.importorskip("optax")
    import jax
    import jax.numpy as jnp

    from jaxfne.optim.gsdr import gsdr_mcdp_transform

    target = jnp.asarray([0.5, 0.5])

    def run(a_rule, seed):
        tx = gsdr_mcdp_transform(a_rule=a_rule, a_init=0.0, a_dynamic=True,
                                 a_step=0.1, checkpoint_n=50, deselection_threshold=50.0)
        x = jnp.asarray([1.0, 1.0])
        state = tx.init(x)
        key = jax.random.PRNGKey(seed)
        for t in range(40):
            loss = float(jnp.sum((x - target) ** 2)) + 1.0
            # Zero gradient: only the stochastic term can make progress.
            upd, state = tx.update(jnp.zeros(2), state, x, loss=loss,
                                   key=jax.random.fold_in(key, t), mcdp=jnp.ones(2))
            x = x + upd
        return float(state[0].a), float(jnp.sum((x - target) ** 2))

    legacy = [run("legacy", s) for s in range(8)]
    judged = [run("judged", s) for s in range(8)]
    assert all(a == 0.0 for a, _ in legacy)  # a = 0 never moves a flat run
    assert np.mean([a for a, _ in judged]) > 0.05
    assert np.mean([d for _, d in judged]) < np.mean([d for _, d in legacy])


def test_authors_rule_keeps_the_walked_a_without_judging():
    pytest.importorskip("optax")
    import jax
    import jax.numpy as jnp

    from jaxfne.optim.gsdr import gsdr_mcdp_transform

    params = jnp.asarray([1.0])
    zero, ones = jnp.zeros(1), jnp.ones(1)
    tx = gsdr_mcdp_transform(a_rule="authors", a_init=0.5, a_dynamic=True, a_step=0.1)
    key = jax.random.PRNGKey(8)
    _, s1 = tx.update(zero, tx.init(params), params=params, loss=5.0, key=key, mcdp=ones)
    _, s2 = tx.update(zero, s1, params=params, loss=6.0,
                      key=jax.random.fold_in(key, 1), mcdp=ones)  # worse loss
    assert s2[0].a == s1[0].a_proposed  # kept although the loss got worse


def test_authors_lambda_follows_the_formula_and_is_zero_after_improvement():
    pytest.importorskip("optax")
    import math

    import jax
    import jax.numpy as jnp

    from jaxfne.optim.gsdr import gsdr_mcdp_transform

    params = jnp.asarray([1.0, 2.0])
    key = jax.random.PRNGKey(5)
    delta = _delta_for(key, params)
    zero, ones = jnp.zeros(2), jnp.ones(2)
    tx = gsdr_mcdp_transform(a_init=1.0, a_dynamic=False, lambda_schedule="authors",
                             lambda_tau=10.0)
    state = tx.init(params)
    seen = []
    # losses: improve, then 3 non-improving (below the C and checkpoint limits), improve
    for loss in (5.0, 6.0, 6.0, 6.0, 4.0):
        upd, state = tx.update(zero, state, params=params, loss=loss, key=key, mcdp=ones)
        seen.append(np.asarray(upd))
    np.testing.assert_array_equal(seen[0], np.zeros(2))  # t = 0 right after improvement
    for t, got in zip((1, 2, 3), seen[1:4]):
        want = t**2 * (1.0 - math.exp(-t / 10.0)) * delta
        np.testing.assert_allclose(got, want, rtol=1e-5)
    np.testing.assert_array_equal(seen[4], np.zeros(2))  # improvement again


def test_authors_lambda_restarts_after_a_reset():
    pytest.importorskip("optax")
    import math

    import jax
    import jax.numpy as jnp

    from jaxfne.optim.gsdr import gsdr_mcdp_transform

    params = jnp.asarray([1.0, 2.0])
    key = jax.random.PRNGKey(6)
    zero, ones = jnp.zeros(2), jnp.ones(2)
    tx = gsdr_mcdp_transform(a_init=1.0, a_dynamic=False, lambda_schedule="authors",
                             checkpoint_n=2)
    state = tx.init(params)
    for loss in (5.0, 6.0, 6.0):  # third call: stagnant == 2, reset
        upd, state = tx.update(zero, state, params=params, loss=loss, key=key, mcdp=ones)
    assert state[0].reset_counter == 1
    upd, state = tx.update(zero, state, params=params, loss=6.0, key=key, mcdp=ones)
    # The reset counts as the last best: t = 1 here (it would be 3 without it).
    want = 1.0 * (1.0 - math.exp(-0.1)) * _delta_for(key, params)
    np.testing.assert_allclose(np.asarray(upd), want, rtol=1e-5)


def test_reset_inner_state_restores_the_state_of_the_best():
    pytest.importorskip("optax")
    import jax
    import jax.numpy as jnp
    import optax

    from jaxfne.optim.gsdr import gsdr_mcdp_transform

    params = jnp.asarray([1.0, 2.0])
    key = jax.random.PRNGKey(1)
    ones = jnp.ones(2)
    g = jnp.asarray([0.5, -0.25])

    def run(restore):
        tx = gsdr_mcdp_transform(inner_optimizer=optax.sgd(0.1, momentum=0.9),
                                 reset_inner_state=restore, a_dynamic=False)
        state = tx.init(params)
        initial = jax.tree_util.tree_leaves(state[1])
        for loss in (5.0, 6.0, 7.0):  # best at call 1; momentum builds up
            _, state = tx.update(g, state, params, loss=loss, key=key, mcdp=ones)
        _, state = tx.update(g, state, params, loss=100.0, key=key, mcdp=ones)  # > 3 * best
        assert state[0].reset_counter == 1
        return initial, jax.tree_util.tree_leaves(state[1])

    initial, off = run(False)
    _, on = run(True)
    assert any(not np.allclose(a, b) for a, b in zip(initial, off))  # old: stale momentum
    for a, b in zip(initial, on):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b))
