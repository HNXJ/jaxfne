"""Fractal JDNA: a genome of a few numbers that compiles to a very large wired circuit.

Experimental; not exported from ``jaxfne``. Design and pass criteria:
``artifacts/etudes/jdna/fractal/SPEC.md``.

Wiring (stage A). A rule joins ``n_s`` sources to ``n_t`` targets through ``M = n_s K_out = n_t K_in``
numbered synapses ``e``. A keyed bijection ``pi`` on ``[0, M)`` (a Feistel network on ``Z_p x Z_q``,
``p q = M``) gives source ``e mod n_s`` and target ``pi(e) mod n_t``. Outgoing synapses of source ``i``
are ``e = i + n_s a``; incoming synapses of target ``j`` are ``e = pi^-1(j + n_t c)``. Nothing is stored.

Tree. ``b^d`` modules are the leaves of a ``b``-ary tree. Level ``h = 0`` is the module itself (one
rule instance per module). At level ``h >= 1`` a target block of ``b^(h-1)`` modules receives, for each
digit distance ``k = 1 .. b-1``, from the sibling block ``k`` digits below it in the same block of
``b^h`` modules (one rule instance per ``(target block, k)``). The key of an instance is
``mix(rule key, instance number)`` and neither depends on the depth ``d``, so adding a level leaves
every existing synapse, weight and delay as it was (criterion 7).

All index arithmetic is exact ``uint32``: a rule instance has ``M < 2**32`` and each Feistel half
``< 2**31``, so no sum or product wraps; the mixer wraps by design and is identical in NumPy and JAX.
"""

from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import jax.numpy as jnp

__all__: list[str] = []  # experimental: nothing is exported

_U32 = 2**32


# ----------------------------------------------------------------------------------------------
# Genome
# ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class CellType:
    """One cell type of the module: ``adex`` is a key of ``ADEX_CELL_TYPE_DEFAULTS``."""

    name: str
    adex: str
    count: int
    excitatory: bool
    i_ext_pA: float = 0.0
    i_jitter: float = 0.0  # relative half-width of a hashed per-cell spread of ``i_ext_pA``


@dataclass(frozen=True)
class Conn:
    """In-degree ``k0 * rho**h`` per target cell of type ``dst`` from type ``src`` at level ``h``."""

    src: str
    dst: str
    k0: float
    weight_nS: float
    plastic: bool = False
    rho: float | None = None  # None: the genome rho
    w_max_nS: float | None = None  # plastic bound; None: 3 * weight_nS


@dataclass(frozen=True)
class FractalGenome:
    name: str
    seed: int
    b: int
    d: int
    rho: float
    module: tuple[CellType, ...]
    conns: tuple[Conn, ...]
    delay_base_steps: int = 5
    delay_per_level_steps: int = 5
    dt_ms: float = 0.1
    receptor_tau_ms: tuple[float, float] = (5.0, 5.0)  # excitatory, inhibitory
    receptor_reversal_mV: tuple[float, float] = (0.0, -80.0)
    frac_bits: int = 16  # one unit of weight is 2**-frac_bits nS
    w_jitter: float = 0.5  # static and initial weights are uniform in [1-j, 1+j] times the nominal
    rounds: int = 8  # Feistel rounds
    a_plus: float = 0.002  # plasticity: fraction of w_max per unit trace
    a_minus: float = 0.0021
    tau_trace_ms: float = 20.0

    # ---- JSON ----
    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=False)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json() + "\n")

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "FractalGenome":
        raw = dict(raw)
        module = tuple(CellType(**c) for c in raw.pop("module"))
        conns = tuple(Conn(**c) for c in raw.pop("conns"))
        for key in ("receptor_tau_ms", "receptor_reversal_mV"):
            if key in raw:
                raw[key] = tuple(raw[key])
        return cls(module=module, conns=conns, **raw)

    @classmethod
    def from_json(cls, text: str) -> "FractalGenome":
        return cls.from_dict(json.loads(text))

    @classmethod
    def load(cls, path: str | Path) -> "FractalGenome":
        return cls.from_json(Path(path).read_text())

    def with_depth(self, d: int) -> "FractalGenome":
        return dataclasses.replace(self, d=int(d))


# ----------------------------------------------------------------------------------------------
# Integer primitives (generic over numpy / jax.numpy; exact uint32 arithmetic)
# ----------------------------------------------------------------------------------------------
def _u32(xp, x):
    return xp.asarray(x, dtype=xp.uint32)


def _mix(xp, x):
    """lowbias32 finalizer: a bijection of uint32 (wraps by design)."""
    x = x ^ (x >> 16)
    x = x * xp.uint32(0x7FEB352D)
    x = x ^ (x >> 15)
    x = x * xp.uint32(0x846CA68B)
    x = x ^ (x >> 16)
    return x


def _mix_int(x: int) -> int:
    with np.errstate(over="ignore"):
        return int(_mix(np, np.asarray([x % _U32], dtype=np.uint32))[0])


def _feistel(xp, e, ikey, p: int, q: int, rounds: int, inverse: bool):
    """Keyed bijection on ``[0, p q)`` (``e = L + p R``); ``ikey`` is a uint32 array (per element)."""
    L = e % p
    R = e // p
    order = range(rounds - 1, -1, -1) if inverse else range(rounds)
    for r in order:
        rk = _mix(xp, ikey + _u32(xp, (r + 1) * 0x9E3779B9 % _U32))
        if r % 2 == 0:
            f = _mix(xp, R ^ rk) % p
            L = (L + p - f) % p if inverse else (L + f) % p
        else:
            f = _mix(xp, L ^ rk) % q
            R = (R + q - f) % q if inverse else (R + f) % q
    return L + p * R


def _split_factors(M: int) -> tuple[int, int]:
    """Divisors ``p q = M`` with ``p`` the divisor nearest sqrt(M) (both halves must mix)."""
    best = 1
    for p in range(int(math.isqrt(M)), 0, -1):
        if M % p == 0:
            best = p
            break
    return best, M // best


# ----------------------------------------------------------------------------------------------
# Compile: genome -> rules
# ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Rule:
    """One wiring rule (a type pair at one level); hashable and static under jit."""

    rid: int  # level * len(conns) + conn index: independent of the depth
    level: int
    conn: int
    src: int  # cell type indices
    dst: int
    receptor: int  # 0 excitatory, 1 inhibitory
    delay: int  # steps
    plastic: bool
    weight_units: int  # nominal weight, 2**-frac_bits nS
    w_lo: int  # static / initial weight = w_lo + hash % w_span
    w_span: int
    byte_scale: int  # plastic: weight units per byte; w_max = 255 * byte_scale
    nA: int
    nB: int
    offA: int
    offB: int
    n_mod: int
    b: int
    bs: int  # modules per target block (1 at level 0, b**(level-1) above)
    G: int  # sibling groups per target (1 at level 0, b-1 above)
    qo: int  # outgoing synapses of a source per instance
    qi: int  # incoming synapses of a target per instance
    n_s: int
    n_t: int
    M: int
    p: int
    q: int
    rounds: int
    key: int
    wkey: int
    n_inst: int
    total: int  # n_inst * M synapses of this rule in the compiled network

    @property
    def k_out(self) -> int:
        return self.G * self.qo

    @property
    def k_in(self) -> int:
        return self.G * self.qi

    @property
    def w_max_units(self) -> int:
        return 255 * self.byte_scale


@dataclass(frozen=True)
class CompiledNet:
    genome: FractalGenome
    rules: tuple[Rule, ...]
    n_mod: int  # cells per module
    n_modules: int
    n_cells: int
    type_off: tuple[int, ...]
    type_count: tuple[int, ...]
    ring_len: int  # max delay

    @property
    def n_synapses(self) -> int:
        return sum(r.total for r in self.rules)


def _check_genome(g: FractalGenome) -> None:
    if g.b < 2 or g.d < 0:
        raise ValueError(f"fractal genome needs b >= 2 and d >= 0; got b={g.b}, d={g.d}")
    if not 0.0 < g.rho <= 1.0:
        raise ValueError(f"fractal genome needs 0 < rho <= 1; got {g.rho}")
    if not g.module or any(c.count < 1 for c in g.module):
        raise ValueError("fractal genome needs a module with at least one cell of every type")
    names = [c.name for c in g.module]
    if len(set(names)) != len(names):
        raise ValueError(f"cell type names must be unique; got {names}")
    if g.delay_base_steps < 1 or g.delay_per_level_steps < 0:
        raise ValueError("delays must be >= 1 step at level 0 and non-decreasing with level")
    if g.rounds < 1:
        raise ValueError("a Feistel network needs at least 1 round (use >= 6 for random wiring)")
    if not 0.0 <= g.w_jitter < 1.0:
        raise ValueError(f"w_jitter must lie in [0, 1); got {g.w_jitter}")


def compile_genome(g: FractalGenome) -> CompiledNet:
    """Turn a genome into the short list of rules. Raises ``ValueError`` on an unrealizable genome."""
    _check_genome(g)
    names = [c.name for c in g.module]
    counts = tuple(c.count for c in g.module)
    offs = tuple(int(x) for x in np.concatenate([[0], np.cumsum(counts)[:-1]]))
    n_mod = int(sum(counts))
    n_modules = g.b**g.d
    rules: list[Rule] = []
    for level in range(g.d + 1):
        for ci, c in enumerate(g.conns):
            if c.src not in names or c.dst not in names:
                raise ValueError(f"connection {c.src}->{c.dst} names a cell type not in {names}")
            a, bi = names.index(c.src), names.index(c.dst)
            nA, nB = counts[a], counts[bi]
            grp = 1 if level == 0 else g.b - 1
            rho = g.rho if c.rho is None else c.rho
            k_target = c.k0 * rho**level  # total in-degree wanted from this level
            unit = nA // math.gcd(nA, nB)  # q_in must be a multiple so that q_out is an integer
            n_units = int(round(k_target / grp / unit))
            if n_units < 1:
                continue
            qi = n_units * unit
            qo = qi * nB // nA
            bs = 1 if level == 0 else g.b ** (level - 1)
            n_s, n_t = bs * nA, bs * nB
            M = n_s * qo
            assert M == n_t * qi
            if M >= 2**32:
                raise ValueError(f"rule {c.src}->{c.dst} level {level} has M = {M} >= 2**32; split it")
            p, q = _split_factors(M)
            if min(p, q) < 2 or max(p, q) >= 2**31:
                raise ValueError(
                    f"rule {c.src}->{c.dst} level {level}: M = {M} factors as {p} x {q}; "
                    "change a degree so that M has two factors >= 2 (and below 2**31)"
                )
            n_inst = n_modules if level == 0 else g.b ** (g.d - level + 1) * (g.b - 1)
            total = n_inst * M
            if total >= 2**31:
                raise ValueError(
                    f"rule {c.src}->{c.dst} level {level} has {total} synapses, >= 2**31 (int32 index)"
                )
            wu = int(round(c.weight_nS * 2**g.frac_bits))
            if wu < 2:
                raise ValueError("weight below 2 units: raise frac_bits")
            span = max(1, int(round(2 * g.w_jitter * wu)))
            lo = int(round(wu * (1.0 - g.w_jitter)))
            if c.plastic:
                wmax = (3.0 if c.w_max_nS is None else c.w_max_nS) * (
                    c.weight_nS if c.w_max_nS is None else 1.0
                )
                bscale = max(1, int(round(wmax * 2**g.frac_bits / 255.0)))
            else:
                bscale = 0
            rid = level * len(g.conns) + ci
            rules.append(
                Rule(
                    rid=rid, level=level, conn=ci, src=a, dst=bi,
                    receptor=0 if g.module[a].excitatory else 1,
                    delay=g.delay_base_steps + g.delay_per_level_steps * level,
                    plastic=bool(c.plastic), weight_units=wu, w_lo=lo, w_span=span,
                    byte_scale=bscale, nA=nA, nB=nB, offA=offs[a], offB=offs[bi], n_mod=n_mod,
                    b=g.b, bs=bs, G=grp, qo=qo, qi=qi, n_s=n_s, n_t=n_t, M=M, p=p, q=q,
                    rounds=g.rounds,
                    key=_mix_int((g.seed * 0x9E3779B1 + rid * 0x85EBCA6B + 0x51ED27) % _U32),
                    wkey=_mix_int((g.seed * 0xC2B2AE35 + rid * 0x27D4EB2F + 0x165667B1) % _U32),
                    n_inst=n_inst, total=total,
                )
            )
    ring_len = max((r.delay for r in rules), default=1)
    return CompiledNet(
        genome=g, rules=tuple(rules), n_mod=n_mod, n_modules=n_modules, n_cells=n_mod * n_modules,
        type_off=offs, type_count=counts, ring_len=ring_len,
    )


# ----------------------------------------------------------------------------------------------
# Wiring functions (pure; xp = jax.numpy by default, numpy for the CPU reference)
# ----------------------------------------------------------------------------------------------
def _instance_key(xp, rule: Rule, inst):
    return _mix(xp, _u32(xp, rule.key) ^ _mix(xp, inst + _u32(xp, 0x632BE5AB)))


def _pi(xp, rule: Rule, e, inst, inverse: bool):
    return _feistel(xp, e, _instance_key(xp, rule, inst), rule.p, rule.q, rule.rounds, inverse)


def outgoing(rule: Rule, source, xp=jnp):
    """Outgoing synapses of ``source`` (global cell ids, uint32 ``[n]``) under ``rule``.

    Returns ``(synapse, partner, valid)``, each ``[n, k_out]``: ``synapse`` is the number of the
    synapse among all those of the rule (``instance * M + e``, uint32), ``partner`` the global id of
    the target, ``valid`` False where ``source`` is not of the rule's source type.
    """
    source = _u32(xp, source)
    m = source // rule.n_mod
    loc = source % rule.n_mod
    ok = (loc >= rule.offA) & (loc < rule.offA + rule.nA)
    la = xp.where(ok, loc - rule.offA, _u32(xp, 0))
    if rule.level == 0:
        blk = m
        i_loc = la
        k = _u32(xp, [1])
        tblk = blk[:, None]
    else:
        blk = m // rule.bs
        i_loc = (m % rule.bs) * rule.nA + la
        k = _u32(xp, np.arange(1, rule.b))
        tblk = (blk // rule.b)[:, None] * rule.b + (blk[:, None] % rule.b + k[None, :]) % rule.b
    a = _u32(xp, np.arange(rule.qo))
    inst = tblk * rule.G + (k[None, :] - 1 if rule.level else 0)  # [n, G]
    inst = inst[:, :, None]
    e = i_loc[:, None, None] + rule.n_s * a[None, None, :]
    e = xp.broadcast_to(e, (e.shape[0], rule.G, rule.qo))
    inst = xp.broadcast_to(inst, e.shape)
    tpos = _pi(xp, rule, e, inst, False) % rule.n_t
    tmod = tblk[:, :, None] * rule.bs + tpos // rule.nB
    partner = tmod * rule.n_mod + rule.offB + tpos % rule.nB
    syn = inst * rule.M + e
    valid = xp.broadcast_to(ok[:, None, None], e.shape)
    n = e.shape[0]
    return (
        syn.reshape(n, -1),
        xp.where(valid, partner, _u32(xp, 0)).reshape(n, -1),
        valid.reshape(n, -1),
    )


def incoming(rule: Rule, target, xp=jnp):
    """Incoming synapses of ``target`` under ``rule``: ``(synapse, partner, valid)``, ``[n, k_in]``.

    ``partner`` is the global id of the source. The synapse numbers equal those ``outgoing`` gives.
    """
    target = _u32(xp, target)
    m = target // rule.n_mod
    loc = target % rule.n_mod
    ok = (loc >= rule.offB) & (loc < rule.offB + rule.nB)
    lb = xp.where(ok, loc - rule.offB, _u32(xp, 0))
    if rule.level == 0:
        tblk = m
        tj = lb
        k = _u32(xp, [1])
        srcblk = tblk[:, None]
    else:
        tblk = m // rule.bs
        tj = (m % rule.bs) * rule.nB + lb
        k = _u32(xp, np.arange(1, rule.b))
        srcblk = (tblk // rule.b)[:, None] * rule.b + (
            tblk[:, None] % rule.b + rule.b - k[None, :]
        ) % rule.b
    c = _u32(xp, np.arange(rule.qi))
    inst = (tblk[:, None] * rule.G + (k[None, :] - 1 if rule.level else 0))[:, :, None]
    x = tj[:, None, None] + rule.n_t * c[None, None, :]
    x = xp.broadcast_to(x, (x.shape[0], rule.G, rule.qi))
    inst = xp.broadcast_to(inst, x.shape)
    e = _pi(xp, rule, x, inst, True)
    i = e % rule.n_s
    smod = srcblk[:, :, None] * rule.bs + i // rule.nA
    partner = smod * rule.n_mod + rule.offA + i % rule.nA
    syn = inst * rule.M + e
    valid = xp.broadcast_to(ok[:, None, None], x.shape)
    n = x.shape[0]
    return (
        syn.reshape(n, -1),
        xp.where(valid, partner, _u32(xp, 0)).reshape(n, -1),
        valid.reshape(n, -1),
    )


def initial_weight_units(rule: Rule, syn, xp=jnp):
    """Static weight, or initial plastic weight, of synapses ``syn`` in 2**-frac_bits nS (uint32)."""
    h = _mix(xp, _u32(xp, syn) ^ _u32(xp, rule.wkey)) % rule.w_span
    w = h + rule.w_lo
    if rule.plastic:
        s = rule.byte_scale
        byte = xp.minimum((w + s // 2) // s, 255)
        return byte * s
    return w


def type_of_cells(net: CompiledNet, ids):
    """Cell type index of global ids (NumPy)."""
    loc = np.asarray(ids, dtype=np.int64) % net.n_mod
    return np.searchsorted(np.asarray(net.type_off), loc, side="right") - 1


def enumerate_edges(genome: FractalGenome) -> dict[str, np.ndarray]:
    """All synapses of a small network as arrays (NumPy), for tests and the reference simulator.

    Keys: ``pre``, ``post`` (int64 ids), ``weight_units`` (initial, int64), ``weight_nS`` (float64,
    exact), ``receptor``, ``delay_steps``, ``rule``, ``synapse``.
    """
    net = compile_genome(genome)
    cols: dict[str, list[np.ndarray]] = {
        k: [] for k in ("pre", "post", "weight_units", "receptor", "delay_steps", "rule", "synapse")
    }
    ids_all = np.arange(net.n_cells, dtype=np.uint32)
    with np.errstate(over="ignore"):
        for r in net.rules:
            src = ids_all[
                (ids_all % r.n_mod >= r.offA) & (ids_all % r.n_mod < r.offA + r.nA)
            ]
            syn, partner, valid = outgoing(r, src, np)
            assert valid.all()
            k = syn.shape[1]
            cols["pre"].append(np.repeat(src.astype(np.int64), k))
            cols["post"].append(partner.reshape(-1).astype(np.int64))
            cols["synapse"].append(syn.reshape(-1).astype(np.int64))
            cols["weight_units"].append(initial_weight_units(r, syn.reshape(-1), np).astype(np.int64))
            n = syn.size
            cols["receptor"].append(np.full(n, r.receptor, np.int64))
            cols["delay_steps"].append(np.full(n, r.delay, np.int64))
            cols["rule"].append(np.full(n, r.rid, np.int64))
    out = {k: (np.concatenate(v) if v else np.zeros(0, np.int64)) for k, v in cols.items()}
    out["weight_nS"] = out["weight_units"].astype(np.float64) * 2.0 ** -genome.frac_bits
    return out
