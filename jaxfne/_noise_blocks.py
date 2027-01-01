"""Block-wise draws of the chain unit-noise schedule.

``continuation_noise_schedule`` materializes a ``(n_steps, n_neurons)`` Gaussian array before the
time scan starts; at 20,000 neurons and 10,000 steps that array alone is 800 MB. ``NoiseChain``
holds only the per-step noise keys (``(n_steps, 2)`` per member) and draws the rows of one block of
steps inside the scan. Every row is a function of its own step key, so the rows, and with them the
spikes, voltages and sources, are bit-identical to the dense schedule for any block size.
"""

from __future__ import annotations

import numbers

import jax
import jax.numpy as jnp
import numpy as np

# Steps per drawn block. Fewer than two blocks of steps keep the dense array (a small array, and
# the exact program of the dense route).
NOISE_BLOCK_STEPS = 50

# Schedules of at most this many values (16 MB in float32) stay dense: blocks would save little
# memory, and the nested scan takes longer to compile, which small uncompiled runs do on every call.
NOISE_DENSE_MAX_VALUES = 4_000_000


def _validate_strict_nonneg_int(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be a non-bool integer; got {value!r}")
    out = int(value)
    if out < 0:
        raise ValueError(f"{name} must be >= 0; got {out}")
    return out


def _validate_window(start, length, n_steps: int) -> tuple[int, int]:
    s = _validate_strict_nonneg_int(start, "window start")
    n = _validate_strict_nonneg_int(length, "window length")
    if s + n > n_steps:
        raise ValueError(
            f"window (start={s}, length={n}) is out of bounds for n_steps={n_steps}"
        )
    return s, n


def noise_block_plan(n_steps: int) -> "tuple[int, int, int] | None":
    """``(block, n_blocks, remainder)`` for ``n_steps``, or None when the dense array is kept.

    A divisor of ``n_steps`` within a factor of two of ``NOISE_BLOCK_STEPS`` is preferred, so the
    stacked outputs of the blocks reshape to ``(n_steps, ...)`` without a copy; otherwise the
    last, shorter block runs as a separate scan of ``remainder`` steps.
    """
    n = _validate_strict_nonneg_int(n_steps, "n_steps")
    target = int(NOISE_BLOCK_STEPS)
    if target < 1 or n < 2 * target:
        return None
    best = None
    for d in range(max(1, target // 2), 2 * target + 1):
        if n % d == 0 and (best is None or abs(d - target) < abs(best - target)):
            best = d
    if best is not None:
        return best, n // best, 0
    return target, n // target, n % target


def draws_in_blocks(n_steps: int, n_neurons: int) -> bool:
    """Whether a run draws its noise in blocks inside the scan (else: one dense array before it)."""
    n_s = _validate_strict_nonneg_int(n_steps, "n_steps")
    n_n = _validate_strict_nonneg_int(n_neurons, "n_neurons")
    return n_s * n_n > NOISE_DENSE_MAX_VALUES and noise_block_plan(n_s) is not None


class NoiseChain:
    """Unit-noise rows that are drawn a block at a time.

    ``keys`` holds one ``(n_steps, 2)`` array of per-step noise keys per ensemble member (one
    array for a plain model) and ``counts`` the neurons of each member; the rows of member ``m``
    fill the columns of its neurons, as ``_chain_noise_schedule`` concatenates them.
    """

    def __init__(self, keys, counts, dtype, out_dtype=None):
        self.keys = tuple(keys)
        self.counts = tuple(_validate_strict_nonneg_int(c, "member count") for c in counts)
        if len(self.keys) != len(self.counts):
            raise ValueError(
                f"keys has {len(self.keys)} members but counts has {len(self.counts)}"
            )
        self.dtype = dtype
        self.out_dtype = dtype if out_dtype is None else out_dtype

    @property
    def n_steps(self) -> int:
        return int(self.keys[0].shape[0])

    @property
    def n_neurons(self) -> int:
        return sum(self.counts)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.n_steps, self.n_neurons)

    def astype(self, dtype) -> "NoiseChain":
        return NoiseChain(self.keys, self.counts, self.dtype, dtype)

    def window(self, start: int, length: int) -> "NoiseChain":
        """Rows ``[start, start + length)`` of the chain."""
        s, n = _validate_window(start, length, self.n_steps)
        return NoiseChain([k[s : s + n] for k in self.keys], self.counts, self.dtype, self.out_dtype)

    def rows(self, keys_block) -> jax.Array:
        """Draw the rows of the steps whose per-member noise keys are ``keys_block``."""
        keys_block = tuple(keys_block)
        if len(keys_block) != len(self.counts):
            raise ValueError(
                f"keys_block has {len(keys_block)} members but NoiseChain expects {len(self.counts)}"
            )
        parts = [
            jax.vmap(lambda nk, c=c: jax.random.normal(nk, shape=(c,), dtype=self.dtype))(kb)
            for kb, c in zip(keys_block, self.counts)
        ]
        out = parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=1)
        return out.astype(self.out_dtype)

    def dense(self) -> jax.Array:
        """The whole ``(n_steps, n_neurons)`` schedule."""
        return self.rows(self.keys)


# A chain passes through jit as its keys; counts and dtypes are static.
jax.tree_util.register_pytree_node(
    NoiseChain,
    lambda c: (c.keys, (c.counts, c.dtype, c.out_dtype)),
    lambda aux, keys: NoiseChain(keys, *aux),
)


CHAIN_BUCKET_STEPS = 1024


def _noise_key_of_step(step_key):
    return jax.random.split(step_key)[1]


def _member_noise_keys(key: jax.Array, n_steps: int, window: "tuple[int, int] | None" = None) -> jax.Array:
    """Noise keys of steps ``[0, n_steps)``, or of ``window = (start, length)`` inside them.

    A window is cut from a chain generated to the next multiple of ``CHAIN_BUCKET_STEPS`` steps: step
    ``i`` depends only on steps before it, so the keys equal those of the exact-length chain, and
    successive continuation segments (a longer prefix each time) reuse one compiled chain.
    """
    from ._pipeline import _advance_prng_key  # lazy: _pipeline owns the chain

    n = _validate_strict_nonneg_int(n_steps, "n_steps")
    if window is not None:
        if not isinstance(window, (tuple, list)) or len(window) != 2:
            raise ValueError(f"window must be a (start, length) pair; got {window!r}")
        start, length = _validate_window(window[0], window[1], n)
        n_gen = -(-n // CHAIN_BUCKET_STEPS) * CHAIN_BUCKET_STEPS
    else:
        n_gen = n
    _, step_keys = _advance_prng_key(key, n_gen)
    keys = jax.vmap(_noise_key_of_step)(step_keys)
    if window is None:
        return keys
    return keys[start : start + length]


def chain_noise(
    key, n_steps, n_neurons, dtype, base_seed=None, member_counts=None, window=None
) -> NoiseChain:
    """Chain-consistent unit-noise rows of a run, ensemble-aware (see ``_chain_noise_schedule``).

    ``window = (start, length)`` keeps only the rows of those steps (``start + length <= n_steps``).
    """
    n_s = _validate_strict_nonneg_int(n_steps, "n_steps")
    n_n = _validate_strict_nonneg_int(n_neurons, "n_neurons")
    if not member_counts:
        return NoiseChain([_member_noise_keys(key, n_s, window)], [n_n], dtype)
    from ._construct_connectivity import ensemble_member_seed

    counts = [_validate_strict_nonneg_int(c, "member count") for c in member_counts]
    if sum(counts) != n_n:
        raise ValueError(
            "ensemble model_sizes sum to "
            f"{sum(counts)} but the emitter carries {n_n} neurons"
        )
    n = len(counts)
    keys = [
        _member_noise_keys(
            jax.random.PRNGKey(ensemble_member_seed(int(base_seed), m, n)), n_s, window
        )
        for m in range(n)
    ]
    return NoiseChain(keys, counts, dtype)


def as_noise_input(noise_schedule, dtype):
    """A caller's ``noise_schedule`` as an array of ``dtype``, or a ``NoiseChain`` that yields it."""
    if isinstance(noise_schedule, NoiseChain):
        return noise_schedule.astype(dtype)
    return jnp.asarray(noise_schedule, dtype=dtype)


def validate_scan_unroll(unroll: int) -> int:
    """Validate a ``jax.lax.scan`` unroll factor as a strict positive int (>= 1)."""
    if not isinstance(unroll, int) or isinstance(unroll, bool) or unroll < 1:
        raise ValueError(f"unroll must be a positive integer (>= 1); got {unroll!r}")
    return unroll


def scan_with_noise(step, init, xs: tuple, length: "int | None" = None, *, unroll: int = 1):
    """``jax.lax.scan(step, init, xs=xs)`` where one element of ``xs`` may be a ``NoiseChain``.

    Without a ``NoiseChain`` this is the plain scan. With one, the steps run as a scan over blocks
    whose body draws the block's rows and scans the steps of the block over the same ``xs`` rows,
    so ``step`` sees exactly the row slices of the dense run. Outputs are returned stacked over
    all steps, like the plain scan.
    """
    unroll = validate_scan_unroll(unroll)
    pos = [i for i, x in enumerate(xs) if isinstance(x, NoiseChain)]
    if not pos:
        return jax.lax.scan(step, init, xs=xs, length=length, unroll=unroll)
    (p,) = pos
    chain = xs[p]
    n = chain.n_steps
    plan = noise_block_plan(n)
    if plan is None:
        return jax.lax.scan(
            step, init, xs=xs[:p] + (chain.dense(),) + xs[p + 1 :], length=length, unroll=unroll
        )
    block, n_blocks, rem = plan
    head = n_blocks * block
    others = xs[:p] + xs[p + 1 :]
    # The plain scan refuses inputs of different lengths; the block reshape below would cut a longer
    # one without a word.
    lengths: set[int] = set()
    for a in jax.tree_util.tree_leaves(others):
        if getattr(a, "ndim", 0) < 1:
            raise ValueError(
                f"scan_with_noise inputs must have ndim >= 1; got shape {getattr(a, 'shape', None)}"
            )
        lengths.add(int(a.shape[0]))
    if length is not None:
        lengths.add(int(length))
    if lengths - {n}:
        raise ValueError(
            f"scan got a noise chain of {n} steps which disagrees with the leading axis sizes "
            f"{sorted(lengths)} of its other inputs"
        )

    def assemble(other_rows, rows):
        return other_rows[:p] + (rows,) + other_rows[p:]

    def blocked(a):
        return a[:head].reshape((n_blocks, block) + a.shape[1:])

    def tail_of(a):
        return a[head:]

    def body(carry, blk):
        other_rows, key_rows = blk
        return jax.lax.scan(
            step, carry, xs=assemble(other_rows, chain.rows(key_rows)), unroll=unroll
        )

    carry, ys = jax.lax.scan(
        body,
        init,
        (jax.tree_util.tree_map(blocked, others), tuple(blocked(k) for k in chain.keys)),
    )
    ys = jax.tree_util.tree_map(lambda a: a.reshape((head,) + a.shape[2:]), ys)
    if rem:
        tail = chain.window(head, rem)
        carry, ys_tail = jax.lax.scan(
            step,
            carry,
            xs=assemble(jax.tree_util.tree_map(tail_of, others), tail.dense()),
            unroll=unroll,
        )
        ys = jax.tree_util.tree_map(lambda a, b: jnp.concatenate([a, b], axis=0), ys, ys_tail)
    return carry, ys
