"""Fractal JDNA: a genome of a few numbers that compiles to a very large wired circuit.

Experimental; not exported from ``jaxfne``. Design and pass criteria:
``artifacts/etudes/jdna/fractal/SPEC.md`` in the repository, which also holds the genomes.

Usage, from the root of the repository::

    from jaxfne.experimental_hpc.fractal_jdna import FractalGenome, FractalSim, SimConfig

    genome = FractalGenome.load("artifacts/etudes/jdna/fractal/genome_v2.json")
    genome = genome.with_depth(1)  # 4000 cells, 2,822,400 synapses
    sim = FractalSim(genome, SimConfig(plasticity="byte"))
    state, out = sim.run(sim.init(), 20)  # 20 steps; out["n_spikes"] is [steps, cell types]

Wiring (stage A). A rule joins ``n_s`` sources to ``n_t`` targets through ``M = n_s K_out = n_t K_in``
numbered synapses ``e``. A keyed bijection ``pi`` on ``[0, M)`` (a Feistel network on ``Z_p x Z_q``,
``p q = M``) gives source ``e mod n_s`` and target ``pi(e) mod n_t``. Outgoing synapses of source ``i``
are ``e = i + n_s a``; incoming synapses of target ``j`` are ``e = pi^-1(j + n_t c)``. Nothing is stored.

Tree. ``b^d`` modules are the leaves of a ``b``-ary tree. Level ``h = 0`` is the module itself (one
rule instance per module). At level ``h >= 1`` a target block of ``b^(h-1)`` modules receives, for each
digit distance ``k = 1 .. b-1``, from the sibling block ``k`` digits below it in the same block of
``b^h`` modules (one rule instance per ``(target block, k)``). The key of an instance is
``mix(rule key, instance number)`` and neither depends on the depth ``d``, so adding a level leaves
every existing synapse, weight and delay as it was (criterion 7; with regions, those inside a region).

Regions. With ``region_levels = T`` the top ``T`` levels of the tree join ``b^T`` equal regions, and a larger
``d`` makes every region larger. Modules are numbered consecutively, so all regions but the first then move to
other cell ids. External drive, current spread and first voltages, and the wiring keys, weights and byte rounding
of the synapses inside a region, are therefore hashed from a number that depends only on the region and the index
inside it (``_key_index``), and a region that grows keeps its internal synapses, weights and delays. Synapses
between regions are not kept: their level, and with it their delay and in-degree, moves up with the size of the
regions, and their bijection runs over all cells of a region. Join regions at their final size. ``T = 0`` is one
region, the plain tree.

Properties of this wiring (stated, not hidden). The map is a random bijection on synapse numbers, so the
wiring is a multigraph: in genome v2 about 11 % of synapses (sampled, 4000 targets per rule) repeat a
source-target pair already present in their rule, and a cell can connect to itself (level 0 only; about
0.44 such synapses per cell in v2). Each repeat is a separate synapse with its own weight. A rule with
``M >= 2**32`` synapses per instance, or with ``>= 2**31`` synapses in all, is refused with ``ValueError``
rather than split (the spec said split; see "Amendments after the review" in ``SPEC.md``). A connection
whose wanted in-degree at some level rounds to no synapse gets no rule there; ``CompiledNet.in_degrees``
lists wanted and realized in-degree for every connection and level, dropped ones included.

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


def _is_int(x: Any) -> bool:
    return isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))


def _is_real(x: Any) -> bool:
    if not isinstance(x, (int, float, np.integer, np.floating)) or isinstance(x, (bool, np.bool_)):
        return False
    try:
        return math.isfinite(x)
    except OverflowError:
        return False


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
    ext_rate_hz: float = 0.0  # external excitatory events per second per cell (hash-based, binomial per step)
    ext_weight_nS: float = 0.0


@dataclass(frozen=True)
class Conn:
    """In-degree ``k0 * rho**h`` per target cell of type ``dst`` from type ``src`` at level ``h``.

    ``rho = 0`` gives a local connection; ``first_level = 1`` leaves out the module's own circuit;
    ``rho = b`` with ``first_level = 1`` spreads the sources evenly over all other modules.
    """

    src: str
    dst: str
    k0: float
    weight_nS: float
    plastic: bool = False
    rho: float | None = None  # None: the genome rho
    # plastic bound; None: 3 * weight_nS. It is rounded to 255 steps of whole weight units (one step =
    # round(w_max * 2**frac_bits / 255) units): 0.06 nS becomes 255 * 15 units = 0.0584 nS at frac_bits 16.
    w_max_nS: float | None = None
    first_level: int = 0  # levels below this one get no synapses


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
    region_levels: int = 0  # the top levels of the tree join b**region_levels regions (module docstring)
    instar_rate: float = 0.0  # > 0: the gated rule replaces the pair rule (comment block "Simulation"); a_minus is unused
    instar_gate: float = 0.2  # own trace a postsynaptic cell needs before its spike for a gated update
    instar_source: float = 0.0  # below this trace of the source a gated update is only ``instar_slow`` times as large
    instar_slow: float = 1.0

    @property
    def n_regions(self) -> int:
        if not _is_int(self.b) or not _is_int(self.region_levels) or self.region_levels < 0:
            raise ValueError(
                f"n_regions needs integer b and integer region_levels >= 0; "
                f"got b={self.b!r}, region_levels={self.region_levels!r}"
            )
        return self.b**self.region_levels

    # ---- JSON ----
    def to_dict(self) -> dict[str, Any]:
        """All fields; those of the gated rule are left out while they change nothing and hold their defaults, so older texts stay the same."""
        out = dataclasses.asdict(self)
        if not self.instar_rate:
            del out["instar_rate"]
            if self.instar_gate == type(self).instar_gate:
                del out["instar_gate"]
        if (self.instar_source, self.instar_slow) == (type(self).instar_source, type(self).instar_slow):
            del out["instar_source"], out["instar_slow"]
        return out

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


def _key_index(xp, x, count: int, regions: int):
    """The number under which item ``x`` of ``count`` (uint32) is hashed, for ``regions`` equal regions.

    It is the index inside the region plus ``2**32 // regions`` for each region before it: distinct for
    every item, the same whatever the size of the regions, and ``x`` itself in the first region.
    """
    if regions == 1:
        return x
    per = count // regions
    return x % per + x // per * _u32(xp, _U32 // regions)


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
    regions: int  # equal regions whose instances are keyed apart; 1 for a rule that joins regions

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
class InDegree:
    """Wanted (``k0 * rho**level``) and realized in-degree of one connection at one level.

    ``realized`` is 0 where the wanted degree rounds to no synapse or the level lies below the
    connection's ``first_level`` (the rule is then absent; ``reason`` says which).
    """

    level: int
    conn: int
    src: str
    dst: str
    wanted: float
    realized: int
    kept: bool
    reason: str = ""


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
    in_degrees: tuple["InDegree", ...] = ()  # wanted and realized in-degree of every connection and level

    @property
    def n_synapses(self) -> int:
        return sum(r.total for r in self.rules)


def _check_genome(g: FractalGenome) -> None:
    if not _is_int(g.seed):
        raise ValueError(f"seed must be an integer; got {g.seed!r}")
    if not _is_int(g.b) or not _is_int(g.d) or g.b < 2 or g.d < 0:
        raise ValueError(f"fractal genome needs integer b >= 2 and d >= 0; got b={g.b!r}, d={g.d!r}")
    if not _is_int(g.region_levels) or not 0 <= g.region_levels <= g.d:
        raise ValueError(f"region_levels must be an integer in [0, d]; got {g.region_levels!r} at d={g.d}")
    if not _is_real(g.rho) or not 0.0 < g.rho <= 1.0:
        raise ValueError(f"fractal genome needs 0 < rho <= 1; got {g.rho!r}")
    if not g.module or any(not _is_int(c.count) or c.count < 1 for c in g.module):
        raise ValueError("fractal genome needs a module with an integer count >= 1 for every cell type")
    names = [c.name for c in g.module]
    if len(set(names)) != len(names):
        raise ValueError(f"cell type names must be unique; got {names}")
    for c in g.module:
        if not _is_real(c.i_ext_pA):
            raise ValueError(f"cell type {c.name}: i_ext_pA must be finite; got {c.i_ext_pA!r}")
        if not _is_real(c.i_jitter) or c.i_jitter < 0.0:
            raise ValueError(f"cell type {c.name}: i_jitter must be finite and >= 0; got {c.i_jitter!r}")
        if not _is_real(c.ext_rate_hz) or c.ext_rate_hz < 0.0:
            raise ValueError(f"cell type {c.name}: ext_rate_hz must be finite and >= 0; got {c.ext_rate_hz!r}")
        if not _is_real(c.ext_weight_nS) or c.ext_weight_nS < 0.0:
            raise ValueError(f"cell type {c.name}: ext_weight_nS must be finite and >= 0; got {c.ext_weight_nS!r}")
    if (
        not _is_int(g.delay_base_steps)
        or not _is_int(g.delay_per_level_steps)
        or g.delay_base_steps < 1
        or g.delay_per_level_steps < 0
    ):
        raise ValueError(
            "delays (delay_base_steps, delay_per_level_steps) must be integers >= 1 at level 0 "
            "and non-decreasing with level"
        )
    if not _is_real(g.dt_ms) or g.dt_ms <= 0.0:
        raise ValueError(f"dt_ms must be finite and > 0; got {g.dt_ms!r}")
    if not _is_real(g.tau_trace_ms) or g.tau_trace_ms <= 0.0:
        raise ValueError(f"tau_trace_ms must be finite and > 0; got {g.tau_trace_ms!r}")
    if (
        not isinstance(g.receptor_tau_ms, (tuple, list, np.ndarray))
        or len(g.receptor_tau_ms) != 2
        or not all(_is_real(x) and x > 0.0 for x in g.receptor_tau_ms)
    ):
        raise ValueError(f"receptor_tau_ms must have 2 finite values > 0; got {g.receptor_tau_ms!r}")
    if (
        not isinstance(g.receptor_reversal_mV, (tuple, list, np.ndarray))
        or len(g.receptor_reversal_mV) != 2
        or not all(_is_real(x) for x in g.receptor_reversal_mV)
    ):
        raise ValueError(f"receptor_reversal_mV must have 2 finite values; got {g.receptor_reversal_mV!r}")
    if not _is_int(g.frac_bits) or g.frac_bits < 0:
        raise ValueError(f"frac_bits must be an integer >= 0; got {g.frac_bits!r}")
    try:
        scale_ok = math.isfinite(2.0**g.frac_bits)
    except OverflowError:
        scale_ok = False
    if not scale_ok:
        raise ValueError(f"frac_bits={g.frac_bits} overflows float64 scale")
    if not _is_int(g.rounds) or g.rounds < 1:
        raise ValueError(f"a Feistel network needs integer rounds >= 1 (use >= 6 for random wiring); got {g.rounds!r}")
    if not _is_real(g.w_jitter) or not 0.0 <= g.w_jitter < 1.0:
        raise ValueError(f"w_jitter must lie in [0, 1); got {g.w_jitter!r}")
    if not _is_real(g.a_plus) or g.a_plus < 0.0:
        raise ValueError(f"a_plus must be finite and >= 0; got {g.a_plus!r}")
    if not _is_real(g.a_minus) or g.a_minus < 0.0:
        raise ValueError(f"a_minus must be finite and >= 0; got {g.a_minus!r}")
    if not _is_real(g.instar_rate) or not 0.0 <= g.instar_rate <= 1.0 or not _is_real(g.instar_gate) or g.instar_gate < 0.0:
        raise ValueError(
            f"instar_rate must lie in [0, 1] and instar_gate be finite and >= 0; got {g.instar_rate!r}, {g.instar_gate!r}"
        )
    if not _is_real(g.instar_source) or g.instar_source < 0.0 or not _is_real(g.instar_slow) or not 0.0 <= g.instar_slow <= 1.0:
        raise ValueError(
            f"instar_source must be finite and >= 0 and instar_slow lie in [0, 1]; got {g.instar_source!r}, {g.instar_slow!r}"
        )
    for c in g.conns:
        if not _is_real(c.k0) or c.k0 < 0.0:
            raise ValueError(f"connection {c.src}->{c.dst}: k0 must be finite and >= 0; got {c.k0!r}")
        if not _is_real(c.weight_nS) or c.weight_nS < 0.0:
            raise ValueError(f"connection {c.src}->{c.dst}: weight_nS must be finite and >= 0; got {c.weight_nS!r}")
        if c.rho is not None and (not _is_real(c.rho) or c.rho < 0.0):
            raise ValueError(f"connection {c.src}->{c.dst}: rho must be finite and >= 0; got {c.rho!r}")
        if c.w_max_nS is not None and (not _is_real(c.w_max_nS) or c.w_max_nS <= 0.0):
            raise ValueError(f"connection {c.src}->{c.dst}: w_max_nS must be finite and > 0; got {c.w_max_nS!r}")
        if not _is_int(c.first_level) or c.first_level < 0:
            raise ValueError(f"connection {c.src}->{c.dst}: first_level must be an integer >= 0; got {c.first_level!r}")


def compile_genome(g: FractalGenome) -> CompiledNet:
    """Turn a genome into the short list of rules. Raises ``ValueError`` on an unrealizable genome."""
    _check_genome(g)
    names = [c.name for c in g.module]
    counts = tuple(c.count for c in g.module)
    offs = tuple(int(x) for x in np.concatenate([[0], np.cumsum(counts)[:-1]]))
    n_mod = int(sum(counts))
    n_modules = g.b**g.d
    rules: list[Rule] = []
    report: list[InDegree] = []
    for level in range(g.d + 1):
        for ci, c in enumerate(g.conns):
            if c.src not in names or c.dst not in names:
                raise ValueError(f"connection {c.src}->{c.dst} names a cell type not in {names}")
            if level < c.first_level:  # reported, not silent
                rho_c = g.rho if c.rho is None else c.rho
                report.append(
                    InDegree(level, ci, c.src, c.dst, c.k0 * rho_c**level, 0, False, "below first_level")
                )
                continue
            a, bi = names.index(c.src), names.index(c.dst)
            nA, nB = counts[a], counts[bi]
            grp = 1 if level == 0 else g.b - 1
            rho = g.rho if c.rho is None else c.rho
            k_target = c.k0 * rho**level  # total in-degree wanted from this level
            unit = nA // math.gcd(nA, nB)  # q_in must be a multiple so that q_out is an integer
            n_units = int(round(k_target / grp / unit))
            if n_units < 1:
                report.append(InDegree(level, ci, c.src, c.dst, k_target, 0, False, "rounds to no synapse"))
                continue
            qi = n_units * unit
            report.append(InDegree(level, ci, c.src, c.dst, k_target, grp * qi, True, "kept"))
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
            try:
                w_scaled = c.weight_nS * 2**g.frac_bits
            except OverflowError as exc:
                raise ValueError(
                    f"rule {c.src}->{c.dst} level {level}: weight_nS={c.weight_nS} with frac_bits={g.frac_bits} "
                    "overflows uint32"
                ) from exc
            if not math.isfinite(w_scaled):
                raise ValueError(
                    f"rule {c.src}->{c.dst} level {level}: scaled weight is non-finite; lower frac_bits or weight_nS"
                )
            wu = int(round(w_scaled))
            if wu < 2:
                raise ValueError("weight below 2 units: raise frac_bits")
            if wu >= _U32:
                raise ValueError(
                    f"rule {c.src}->{c.dst} level {level}: weight_units={wu} overflows uint32; "
                    "lower frac_bits or weight_nS"
                )
            span = max(1, int(round(2 * g.w_jitter * wu)))
            lo = int(round(wu * (1.0 - g.w_jitter)))
            if lo < 0 or lo + span >= _U32:
                raise ValueError(
                    f"rule {c.src}->{c.dst} level {level}: weight range [{lo}, {lo + span}) overflows uint32; "
                    "lower frac_bits or weight_nS"
                )
            if c.plastic:
                wmax = (3.0 if c.w_max_nS is None else c.w_max_nS) * (
                    c.weight_nS if c.w_max_nS is None else 1.0
                )
                try:
                    wmax_scaled = wmax * 2**g.frac_bits / 255.0
                except OverflowError as exc:
                    raise ValueError(
                        f"rule {c.src}->{c.dst} level {level}: plastic weight scale overflows uint32"
                    ) from exc
                if not math.isfinite(wmax_scaled):
                    raise ValueError(
                        f"rule {c.src}->{c.dst} level {level}: plastic weight scale is non-finite; "
                        "lower frac_bits or w_max_nS"
                    )
                bscale = max(1, int(round(wmax_scaled)))
                if 255 * bscale >= _U32 or lo + span + bscale // 2 >= _U32:
                    raise ValueError(
                        f"rule {c.src}->{c.dst} level {level}: plastic byte_scale={bscale} "
                        "(w_max_units or rounding) overflows uint32; lower frac_bits or w_max_nS"
                    )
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
                    regions=g.n_regions if level <= g.d - g.region_levels else 1,
                )
            )
    ring_len = max((r.delay for r in rules), default=1)
    return CompiledNet(
        genome=g, rules=tuple(rules), in_degrees=tuple(report), n_mod=n_mod, n_modules=n_modules, n_cells=n_mod * n_modules,
        type_off=offs, type_count=counts, ring_len=ring_len,
    )


# ----------------------------------------------------------------------------------------------
# Wiring functions (pure; xp = jax.numpy by default, numpy for the CPU reference)
# ----------------------------------------------------------------------------------------------
def _instance_key(xp, rule: Rule, inst):
    inst = _key_index(xp, inst, rule.n_inst, rule.regions)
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
    num = _key_index(xp, _u32(xp, syn), rule.total, rule.regions)
    h = _mix(xp, num ^ _u32(xp, rule.wkey)) % rule.w_span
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


# ----------------------------------------------------------------------------------------------
# Simulation (stages B and C)
# ----------------------------------------------------------------------------------------------
# One step, in the order of ``simulate_adex`` (``jaxfne/emitters_adex.py``, ``_body_impl``):
#   1. arrivals: the ring slot of step ``t`` holds int32 fixed-point conductance (units of
#      2**-frac_bits nS) summed from spikes ``delay`` steps old; it is read and cleared;
#   2. ``g = g * decay + arrivals * 2**-frac_bits`` (decay = exp(-dt / tau), per receptor);
#   3. ``I = sum_r g[:, r] (E_r - V) + I_ext``; 4. ``adex_step``;
#   5. spikes are delivered: each spiking cell regenerates its outgoing synapses and adds its
#      weight into the slot of step ``t + delay`` (integer sums are order independent);
#   6. plasticity (stage C), then the traces are updated.
# Plasticity per step ``t`` (``plasticity`` = "float" or "byte"), with the trace ``xd = x * exp(-dt /
# tau_trace)`` holding spikes up to step ``t - 1`` (the spikes of step ``t`` are not in it):
#   a. deliveries of step ``t`` use the weights as they stood after step ``t - 1``;
#   b. depression: each spiking presynaptic cell lowers its outgoing plastic weights by
#      ``a_minus * w_max * xd[post]``; then potentiation: each spiking postsynaptic cell raises its
#      incoming plastic weights by ``a_plus * w_max * xd[pre]`` (found with ``incoming``); every
#      change is clipped to ``[0, w_max]``; a synapse whose two cells both spike at ``t`` gets both,
#      depression first;
#   c. ``x = xd + spikes``. Axonal delays do not enter plasticity (spike times are emission times).
# Gated rule (``instar_rate`` h > 0) in place of b, for every plastic connection: only a postsynaptic
#   spike with ``xd[post] >= instar_gate`` changes its incoming weights, by
#   ``a_plus * w_max * min(xd[pre], 1) - h * w``, clipped to ``[0, w_max]``; nothing happens at
#   presynaptic spikes. For ``a_plus <= h`` the weight is drawn to ``w_max * a_plus / h`` times the mean
#   capped trace of its source at such spikes; for a larger ``a_plus`` the clip can hold it lower. It holds
#   its value while the cell fires without close spikes, and falls when the cell is driven without the source.
#   While ``xd[pre] < instar_source`` the change, up or down, is multiplied by ``instar_slow``: with an
#   ``instar_source`` of 1 or more a source needs at least two recent spikes for a full step. The resting weight
#   is then ``w_max * a_plus / h`` times the mean capped trace weighted by the size of the step (1 or
#   ``instar_slow``), so steps at a low source trace count little, and a weight falls slowly when the cell is
#   driven without the source (not at all for ``instar_slow = 0``).
# Bytes (``w_max = 255 * byte_scale`` units) change by ``floor(delta_byte + u)`` with ``u`` uniform in
# [0, 1) from a hash of (synapse, step, direction): stochastic rounding, unbiased, deterministic.
@dataclass(frozen=True)
class SimConfig:
    dtype: str = "float32"
    plasticity: str = "off"  # "off" | "float" | "byte"
    block: int = 128  # spiking cells handled per loop iteration
    max_spikes: int = 4096  # per source type and step; more is reported, never dropped silently
    record_spikes: bool = False
    record_v: bool = False
    v_init: str = "rest"  # "rest": V = EL; "spread": V uniform in [EL, VT) by a cell hash (does NOT remove the onset burst, see REGIME.md row 7)


def _cell_hash_uniform(n: int, seed: int, salt: int, regions: int = 1) -> np.ndarray:
    ids = _key_index(np, np.arange(n, dtype=np.uint32), n, regions)
    with np.errstate(over="ignore"):
        h = _mix(np, ids ^ _mix(np, np.asarray([(seed * 0x9E3779B1 + salt) % _U32], np.uint32)))
    return h.astype(np.float64) * 2.0**-32


def _byte_step(cur, delta, syn, t, direction: int, wkey: int):
    """Stochastic rounding of a byte weight: ``clip(cur + floor(delta + u), 0, 255)``, float32.

    ``u`` is uniform in [0, 1) from a hash of (synapse, step, direction, rule key), so
    ``E[floor(delta + u)] = delta`` for any real ``delta`` while the result stays deterministic.
    """
    salt = _mix(jnp, jnp.asarray(t).astype(jnp.uint32) * 2 + jnp.uint32(direction) + jnp.uint32(wkey))
    h = _mix(jnp, syn ^ salt)
    u = (h >> 8).astype(jnp.float32) * jnp.float32(2.0**-24)
    return jnp.clip(cur.astype(jnp.float32) + jnp.floor(delta + u), 0.0, 255.0)


def _drive_salt(xp, t, seed: int):
    """Stream key of one (seed, step): the step and the seed are hashed separately, then xor-ed."""
    base = _mix_int((int(seed) * 0x9E3779B1 + 0xD1B54A35) % _U32)
    return _mix(
        xp, _mix(xp, xp.asarray(t).astype(xp.uint32) * xp.uint32(0x85EBCA6B)) ^ xp.uint32(base)
    )


def _drive_counts(xp, cell, t, seed: int, thr):
    """External events (0..4) per cell at step ``t``: four hashed Bernoulli trials.

    The step and the seed are each hashed on their own and then combined by xor, so two seeds are not
    one stream shifted by a fixed number of steps. (``4 t + seed`` made seed s + 4 at step t equal seed s
    at step t + 1; ``mix(t C + base(seed))`` still made every pair of seeds one stream shifted by
    ``(base_a - base_b) / C`` steps.) Two salts of different (seed, step) pairs still coincide at
    the chance rate, 2**-32 per pair; by the symmetry of xor, seed a at t = seed b at u implies a at u = b at t.
    """
    salt = _drive_salt(xp, t, seed)
    cnt = xp.zeros(cell.shape, xp.int32)
    for j in range(4):
        h = _mix(xp, cell * xp.uint32(0x9E3779B1) + _mix(xp, salt + xp.uint32(j)))
        cnt = cnt + (h < thr).astype(xp.int32)
    return cnt


class FractalSim:
    """Compiled network plus a jitted chunk runner. ``init()`` -> state; ``run(state, n)`` -> (state, out)."""

    def __init__(self, genome: FractalGenome, config: SimConfig = SimConfig()):
        import jax  # local: the wiring functions above need only jax.numpy

        from ..emitters_adex import make_adex_params

        self.jax = jax
        self.genome = genome
        self.cfg = config
        if config.plasticity not in ("off", "float", "byte"):
            raise ValueError(f"plasticity must be 'off', 'float' or 'byte'; got {config.plasticity!r}")
        if not _is_int(config.block) or config.block < 1:
            raise ValueError(f"SimConfig.block must be an integer >= 1; got {config.block!r}")
        if not _is_int(config.max_spikes) or config.max_spikes < 0:
            raise ValueError(f"SimConfig.max_spikes must be an integer >= 0; got {config.max_spikes!r}")
        try:
            cfg_dtype = np.dtype(config.dtype)
        except TypeError as exc:
            raise ValueError(f"SimConfig.dtype must be float32 or float64; got {config.dtype!r}") from exc
        if cfg_dtype not in (np.dtype("float32"), np.dtype("float64")):
            raise ValueError(f"SimConfig.dtype must be float32 or float64; got {config.dtype!r}")
        net = self.net = compile_genome(genome)
        self.dtype = jnp.dtype(config.dtype)
        self.N, self.R = net.n_cells, 2
        self.L = net.ring_len
        if self.L * self.N * self.R >= 2**31:
            raise ValueError("ring length * cells * receptors must be < 2**31 (int32 index)")
        # bound on one cell's arrival per step: all its inputs at once, at the largest weight
        k_in = np.zeros((len(genome.module), 2))
        for r in net.rules:
            wmax = r.w_max_units if r.plastic else r.w_lo + r.w_span
            k_in[r.dst, r.receptor] += r.k_in * wmax
        for ti, c in enumerate(genome.module):  # up to 4 external events per step, receptor 0
            k_in[ti, 0] += 4 * c.ext_weight_nS * 2.0**genome.frac_bits
        self.arrival_bound = float(k_in.max())
        # deliveries per step are counted in int32: at most ``cap`` processed spikes per source type,
        # each with at most the summed out-degree of that type's rules (spikes beyond the cap are not
        # delivered, so the cap bounds the count)
        cap = -(-config.max_spikes // config.block) * config.block
        self.events_bound = sum(
            cap * sum(r.k_out for r in net.rules if r.src == s) for s in range(len(net.type_count))
        )
        if self.events_bound >= 2**31:
            raise ValueError(
                f"max_spikes={config.max_spikes} could deliver {self.events_bound} synapse events in "
                "one step, >= 2**31 (int32 counter): lower max_spikes"
            )
        if self.arrival_bound >= 2**31:
            raise ValueError(
                f"all inputs of a cell arriving at once could reach {self.arrival_bound:.3g} units "
                ">= 2**31; lower frac_bits or the weights"
            )
        names = [c.name for c in genome.module]
        base = make_adex_params([c.adex for c in genome.module])
        tidx = np.tile(np.repeat(np.arange(len(names)), net.type_count), net.n_modules)
        self.type_index = tidx.astype(np.int32)
        cols = {}
        for f in base._fields:
            if f == "labels":
                continue
            cols[f] = jnp.asarray(np.asarray(getattr(base, f))[tidx], self.dtype)
        self._param_cols = cols
        self._base_labels = base.labels
        i_t = np.array([c.i_ext_pA for c in genome.module])
        i_j = np.array([c.i_jitter for c in genome.module])
        u = _cell_hash_uniform(self.N, genome.seed, 0x1EA7, genome.n_regions)
        self.i_ext = i_t[tidx] * (1.0 + i_j[tidx] * (2.0 * u - 1.0))
        # external events: 4 hashed Bernoulli trials per cell and step (binomial), receptor 0
        rate = np.array([c.ext_rate_hz for c in genome.module])
        p_trial = np.minimum(rate * genome.dt_ms * 1e-3 / 4.0, 1.0)
        self._has_ext = bool((rate > 0).any())
        self.ext_thr = np.minimum(np.floor(p_trial[tidx] * 2.0**32), 2.0**32 - 1).astype(np.uint32)
        wext = np.array([c.ext_weight_nS for c in genome.module])
        self.ext_w = np.round(wext[tidx] * 2.0**genome.frac_bits).astype(np.int32)
        self._run = jax.jit(self._chunk, static_argnums=(1,), donate_argnums=(0,))

    # ---- state ----
    def adex_params(self, state=None):
        from ..emitters_adex import AdExParams

        cols = self._param_cols if state is None else state["params"]
        return AdExParams(labels=self._base_labels, **cols)

    def initial_weights(self, rid: int):
        """Initial plastic weights of one rule as an array ``[total]`` (uint8; self.dtype if mode float)."""
        jax = self.jax
        rule = next(r for r in self.net.rules if r.rid == rid)
        if not rule.plastic:
            raise ValueError(f"rule {rid} is not plastic; initial_weights applies only to plastic rules")
        chunk = 1 << 24

        @jax.jit
        def fill(out, start):
            idx = start + jnp.arange(chunk, dtype=jnp.uint32)
            ok = idx < rule.total
            w = initial_weight_units(rule, jnp.where(ok, idx, 0), jnp) // rule.byte_scale
            cur = jnp.where(ok, w.astype(jnp.uint8), 0)
            return jax.lax.dynamic_update_slice(out, cur, (start.astype(jnp.int32),))

        padded = jnp.zeros((rule.total + chunk,), jnp.uint8)
        for s in range(0, rule.total, chunk):
            padded = fill(padded, jnp.uint32(s))
        out = padded[: rule.total]
        if self.cfg.plasticity == "float":
            out = out.astype(self.dtype) * rule.byte_scale
        return out

    def init(self):
        params = self.adex_params()
        W = {}
        if self.cfg.plasticity != "off":
            for r in self.net.rules:
                if r.plastic:
                    W[r.rid] = self.initial_weights(r.rid)
        n_types = len(self.net.type_count)
        if self.cfg.v_init == "spread":
            el = np.asarray(self._param_cols["EL_mV"], np.float64)
            vt = np.asarray(self._param_cols["VT_mV"], np.float64)
            u = _cell_hash_uniform(self.N, self.genome.seed, 0x5EED, self.genome.n_regions)
            V0 = jnp.asarray(el + (vt - el) * u, self.dtype)
        elif self.cfg.v_init == "rest":
            V0 = jnp.array(params.EL_mV, self.dtype, copy=True)  # not the buffer of params (donation)
        else:
            raise ValueError(f"v_init must be 'rest' or 'spread'; got {self.cfg.v_init!r}")
        return {
            "V": V0,
            "w": jnp.zeros((self.N,), self.dtype),
            "ref": jnp.zeros((self.N,), jnp.int32),
            "g": jnp.zeros((self.N, self.R), self.dtype),
            "ring": jnp.zeros((self.L * self.N * self.R,), jnp.int32),
            "x": jnp.zeros((self.N,), self.dtype),
            "t": jnp.int32(0),
            "W": W,
            "params": {k: jnp.array(v, copy=True) for k, v in self._param_cols.items()},
            "i_ext": jnp.asarray(self.i_ext, self.dtype),
            "ext_thr": jnp.asarray(self.ext_thr),
            "ext_w": jnp.asarray(self.ext_w),
            "mod_counts": jnp.zeros((self.net.n_modules, n_types), jnp.int32),
            "cell_counts": jnp.zeros((self.N,), jnp.int32),
        }

    def run(self, state, n_steps: int):
        """Run ``n_steps``; the input state is donated. Returns ``(state, out)``.

        ``out``: ``n_spikes`` ``[n_steps, n_types]``, ``events`` ``[n_steps]`` (synapse deliveries),
        ``overflow_spikes`` ``[n_steps]`` (spikes beyond ``max_spikes``: not delivered), ``overflow_range``
        ``[n_steps]`` (negative fixed-point sums), plus ``spikes``/``V`` if recorded.
        """
        return self._run(state, int(n_steps))

    # ---- one chunk ----
    def _chunk(self, state, n_steps):
        jax = self.jax
        state, out = jax.lax.scan(lambda c, _: self._step(c), state, None, length=n_steps)
        return state, out

    def _weight_units(self, rule: Rule, syn, W, mode):
        if rule.plastic and mode != "off":
            cur = W[rule.rid][syn.astype(jnp.int32)]
            if mode == "byte":
                return cur.astype(jnp.int32) * rule.byte_scale
            return jnp.rint(cur).astype(jnp.int32)
        return initial_weight_units(rule, syn, jnp).astype(jnp.int32)

    def _step(self, st):
        jax = self.jax
        from ..emitters_adex import adex_step

        g_ = self.genome
        cfg, net, N, R, L = self.cfg, self.net, self.N, self.R, self.L
        dt = self.dtype
        mode = cfg.plasticity
        NR = N * R
        t = st["t"]
        params = self.adex_params(st)
        tau = np.asarray(g_.receptor_tau_ms, np.float64)
        decay = jnp.asarray(np.exp(-g_.dt_ms / tau), dt)
        rev = jnp.asarray(np.asarray(g_.receptor_reversal_mV, np.float64), dt)
        scale = 2.0**-g_.frac_bits
        # 1-2 arrivals
        base = (t % L) * NR
        arr = jax.lax.dynamic_slice(st["ring"], (base,), (NR,))
        ovf_range = jnp.any(arr < 0).astype(jnp.int32)
        ring = jax.lax.dynamic_update_slice(st["ring"], jnp.zeros((NR,), jnp.int32), (base,))
        arr2 = arr.reshape(N, R)
        if self._has_ext:
            cell = _key_index(jnp, jnp.arange(N, dtype=jnp.uint32), N, g_.n_regions)
            cnt = _drive_counts(jnp, cell, t, g_.seed, st["ext_thr"])
            arr2 = arr2.at[:, 0].add(cnt * st["ext_w"])
        gcond = st["g"] * decay[None, :] + (arr2.astype(dt) * scale)
        # 3-4 current and cells
        V0 = st["V"]
        I_tot = jnp.sum(gcond * (rev[None, :] - V0[:, None]), axis=1) + st["i_ext"]
        (V, w, ref), spk = adex_step((V0, st["w"], st["ref"]), I_tot, params, g_.dt_ms, "default")
        # 5 delivery (and depression)
        B = cfg.block
        cap = -(-cfg.max_spikes // B) * B
        n_types = len(net.type_count)
        loc = jnp.asarray(self.type_index)
        W = dict(st["W"])
        xd = st["x"] * jnp.asarray(np.exp(-g_.dt_ms / g_.tau_trace_ms), dt)
        events = jnp.int32(0)
        ovf_spk = jnp.int32(0)
        n_spk = []
        pending_ltp = []
        for s in range(n_types):
            mask = spk & (loc == s)
            n = jnp.sum(mask).astype(jnp.int32)
            n_spk.append(n)
            n_eff = jnp.minimum(n, cap)
            ovf_spk = ovf_spk + (n - n_eff)
            ids = jnp.nonzero(mask, size=cap, fill_value=0)[0].astype(jnp.uint32)
            nb = (n_eff + B - 1) // B
            rules_s = [r for r in net.rules if r.src == s]
            if rules_s and cap > 0:
                ring, W, ev = self._pass1(rules_s, ids, n_eff, nb, ring, W, xd, t, mode)
                events = events + ev
            pending_ltp.append((s, ids, n_eff, nb))
        # potentiation after every delivery and depression
        if mode != "off" and cap > 0:
            for s, ids, n_eff, nb in pending_ltp:
                rules_d = [r for r in net.rules if r.dst == s and r.plastic]
                if rules_d:
                    W = self._pass2(rules_d, ids, n_eff, nb, W, xd, t, mode)
        x = xd + spk.astype(dt)
        counts = jnp.stack(
            [
                spk.reshape(net.n_modules, net.n_mod)[:, o : o + c].sum(axis=1, dtype=jnp.int32)
                for o, c in zip(net.type_off, net.type_count)
            ],
            axis=1,
        )
        new = {
            "V": V, "w": w, "ref": ref, "g": gcond, "ring": ring, "x": x, "t": t + 1, "W": W,
            "params": st["params"], "i_ext": st["i_ext"], "ext_thr": st["ext_thr"],
            "ext_w": st["ext_w"], "mod_counts": st["mod_counts"] + counts,
            "cell_counts": st["cell_counts"] + spk.astype(jnp.int32),
        }
        out = {
            "n_spikes": jnp.stack(n_spk), "events": events, "overflow_spikes": ovf_spk,
            "overflow_range": ovf_range,
        }
        if cfg.record_spikes:
            out["spikes"] = spk
        if cfg.record_v:
            out["V"] = V
        return new, out

    def _block_ids(self, ids, n_eff, i):
        B = self.cfg.block
        blk = self.jax.lax.dynamic_slice(ids, (i * B,), (B,))
        valid = (jnp.arange(B, dtype=jnp.int32) + i * B) < n_eff
        return blk, valid

    def _pass1(self, rules, ids, n_eff, nb, ring, W, xd, t, mode):
        jax = self.jax
        R, L, N = self.R, self.L, self.N
        g_ = self.genome

        def body(c):
            i, ring, W, ev = c
            blk, valid = self._block_ids(ids, n_eff, i)
            W = dict(W)
            for r in rules:
                syn, partner, ok = outgoing(r, blk, jnp)
                ok = ok & valid[:, None]
                wu = self._weight_units(r, syn, W, mode)
                slot = (t + r.delay) % L
                flat = slot * (N * R) + partner.astype(jnp.int32) * R + r.receptor
                ring = ring.at[flat.reshape(-1)].add(
                    jnp.where(ok, wu, 0).reshape(-1), mode="drop"
                )
                ev = ev + jnp.sum(ok, dtype=jnp.int32)
                if r.plastic and mode != "off" and not g_.instar_rate:
                    post_tr = xd[partner.astype(jnp.int32)]
                    W[r.rid] = self._update(
                        r, W[r.rid], syn, ok, -g_.a_minus, post_tr, t, 0, mode
                    )
            return i + 1, ring, W, ev

        _, ring, W, ev = jax.lax.while_loop(
            lambda c: c[0] < nb, body, (jnp.int32(0), ring, dict(W), jnp.int32(0))
        )
        return ring, W, ev

    def _pass2(self, rules, ids, n_eff, nb, W, xd, t, mode):
        jax = self.jax
        g_ = self.genome

        def body(c):
            i, W = c
            blk, valid = self._block_ids(ids, n_eff, i)
            W = dict(W)
            for r in rules:
                syn, partner, ok = incoming(r, blk, jnp)
                ok = ok & valid[:, None]
                pre_tr, part = xd[partner.astype(jnp.int32)], None
                if g_.instar_rate:
                    if g_.instar_source > 0:
                        part = jnp.where(pre_tr >= g_.instar_source, 1.0, g_.instar_slow).astype(pre_tr.dtype)
                    ok = ok & (xd[blk.astype(jnp.int32)] >= g_.instar_gate)[:, None]
                    pre_tr = jnp.minimum(pre_tr, 1.0)
                W[r.rid] = self._update(r, W[r.rid], syn, ok, g_.a_plus, pre_tr, t, 1, mode, g_.instar_rate, part)
            return i + 1, W

        _, W = jax.lax.while_loop(lambda c: c[0] < nb, body, (jnp.int32(0), dict(W)))
        return W

    def _update(self, r, Wr, syn, ok, a, trace, t, direction, mode, rate=0.0, part=None):
        """Add ``a * w_max * trace - rate * w`` (signed ``a``), times ``part`` if given, to the weights of synapses ``syn`` where ``ok``."""
        idx = jnp.where(ok, syn.astype(jnp.int32), Wr.shape[0]).reshape(-1)
        sidx = jnp.where(ok, syn.astype(jnp.int32), 0)
        cur = Wr[sidx]
        if mode == "float":
            wmax = float(r.w_max_units)
            new = cur + (a * wmax) * trace
            if rate:
                new = new - rate * cur
            if part is not None:
                new = jnp.where(part < 1, cur + part * (new - cur), new)
            new = jnp.clip(new, 0.0, wmax).astype(cur.dtype)
        else:
            delta = (a * 255.0) * trace.astype(jnp.float32)
            if rate:
                delta = delta - rate * cur.astype(jnp.float32)
            if part is not None:
                delta = delta * part.astype(jnp.float32)
            num = _key_index(jnp, syn, r.total, r.regions)
            new = _byte_step(cur, delta, num, t, direction, r.wkey).astype(jnp.uint8)
        return Wr.at[idx].set(new.reshape(-1), mode="drop")
