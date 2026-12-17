"""Lee, Pennartz & Mejias (2025) Stage-0 motif search and rate microcircuit spec.

Evaluates the Fig. 7 exhaustive combinatorial search over 512 microcircuit
connectivity matrices x 64 input patterns = 32,768 configurations using Eq. 1
(tau = 20 ms, ReLU) across BU = TD, BU > TD, and BU < TD.

Also provides ``build_microcircuit_spec`` and ``run_stage0_pilot`` on the
jaxfne public API (``NeuronalTensor + RuntimeConfiguration(emitter="rate")
-> construct -> Model -> simulate``) under the declared ``threshold_linear``
stand-in S1 (``PORT_SPEC.md`` gap G1).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_repo_root = Path(__file__).resolve().parents[4]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

import numpy as np

import jaxfne as J
assert "site-packages" not in J.__file__, (
    "P-025: expected the repo jaxfne on sys.path, not site-packages"
)
from jaxfne import neuronal_tensor as nt
from scripts import lane_kit

CELL_TYPES = ("E", "PV", "SST", "VIP")
TAU_MS = 20.0

# 9 variable inhibitory entries in the 4x4 matrix W[tgt, src] (src -> tgt).
_VAR_EDGES: tuple[tuple[int, int], ...] = (
    (1, 1), (2, 1), (3, 1),  # PV -> PV, SST, VIP
    (1, 2), (2, 2), (3, 2),  # SST -> PV, SST, VIP
    (0, 3), (1, 3), (3, 3),  # VIP -> E, PV, VIP
)

# 6 variable input entries in (BU -> tgt, TD -> tgt).
_VAR_INPUTS: tuple[tuple[int, int], ...] = (
    (0, 1), (0, 2), (0, 3),  # BU -> PV, SST, VIP
    (1, 0), (1, 1), (1, 2),  # TD -> E, PV, SST
)


def enumerate_connectivity_matrices() -> np.ndarray:
    """Return all 512 ``[512, 4, 4]`` matrices ``W[tgt, src]`` satisfying constraints 3-5."""
    bits = ((np.arange(512)[:, None] >> np.arange(9)) & 1).astype(np.float64)
    W = np.zeros((512, 4, 4), dtype=np.float64)
    # Fixed E -> {E, PV, SST, VIP} = +1 (constraint 5)
    W[:, :, 0] = 1.0
    # Fixed PV -> E = -1, SST -> E = -1 (constraint 3), VIP -> SST = -1 (constraint 4)
    W[:, 0, 1] = -1.0
    W[:, 0, 2] = -1.0
    W[:, 2, 3] = -1.0
    for k, (tgt, src) in enumerate(_VAR_EDGES):
        W[:, tgt, src] = -bits[:, k]
    return W


def enumerate_input_patterns() -> np.ndarray:
    """Return all 64 ``[64, 2, 4]`` input masks ``M[stream, tgt]`` (stream 0=BU, 1=TD)."""
    bits = ((np.arange(64)[:, None] >> np.arange(6)) & 1).astype(np.float64)
    M = np.zeros((64, 2, 4), dtype=np.float64)
    # Fixed BU -> E = +1 (constraint 1), TD -> VIP = +1 (constraint 2)
    M[:, 0, 0] = 1.0
    M[:, 1, 3] = 1.0
    for k, (stream, tgt) in enumerate(_VAR_INPUTS):
        M[:, stream, tgt] = bits[:, k]
    return M


def simulate_motif_euler_batch(
    W: np.ndarray,
    ext: np.ndarray,
    *,
    dt_ms: float = 1.0,
    n_steps: int = 1000,
    tau_ms: float = TAU_MS,
) -> np.ndarray:
    """Vectorized forward-Euler integration of ``tau dr/dt = -r + ReLU(W r + ext)``."""
    r = np.zeros((W.shape[0], ext.shape[1], 4), dtype=np.float64)
    alpha = float(dt_ms) / float(tau_ms)
    for _ in range(int(n_steps)):
        # W: [C, 4, 4], r: [C, P, 4], ext: [C?, P, 4]
        rec = np.einsum("cij,cpj->cpi", W, r) + ext
        r = r + alpha * (-r + np.maximum(0.0, rec))
    return r


def simulate_motif_scalar_ref(
    w_mat: np.ndarray,
    ext_vec: np.ndarray,
    *,
    dt_ms: float = 1.0,
    n_steps: int = 1000,
    tau_ms: float = TAU_MS,
) -> np.ndarray:
    """Scalar single-motif reference Euler integrator for differential testing."""
    r = np.zeros(4, dtype=np.float64)
    alpha = float(dt_ms) / float(tau_ms)
    for _ in range(int(n_steps)):
        inp = w_mat @ r + ext_vec
        r = r + alpha * (-r + np.maximum(0.0, inp))
    return r


def run_exhaustive_motif_search(
    *,
    eq_pair: tuple[float, float] = (1.0, 1.0),
    bu_gt_pair: tuple[float, float] = (2.0, 1.0),
    td_gt_pair: tuple[float, float] = (1.0, 2.0),
    zero_tol: float = 1e-4,
    active_tol: float = 1e-3,
    dt_ms: float = 1.0,
    n_steps: int = 1000,
) -> dict:
    """Run the 512 x 64 = 32,768 combinatorial motif search (Fig. 7)."""
    W = enumerate_connectivity_matrices()  # [512, 4, 4]
    M = enumerate_input_patterns()         # [64, 2, 4]

    def _ext(bu: float, td: float) -> np.ndarray:
        return (bu * M[:, 0, :] + td * M[:, 1, :])[None, :, :]  # [1, 64, 4]

    r_eq = simulate_motif_euler_batch(W, _ext(*eq_pair), dt_ms=dt_ms, n_steps=n_steps)[:, :, 0]
    r_bu = simulate_motif_euler_batch(W, _ext(*bu_gt_pair), dt_ms=dt_ms, n_steps=n_steps)[:, :, 0]
    r_td = simulate_motif_euler_batch(W, _ext(*td_gt_pair), dt_ms=dt_ms, n_steps=n_steps)[:, :, 0]

    no_err_eq = np.isfinite(r_eq) & (r_eq <= zero_tol)
    is_pe_minus = no_err_eq & np.isfinite(r_bu) & np.isfinite(r_td) & (r_bu >= active_tol) & (r_td <= zero_tol)
    is_pe_plus = no_err_eq & np.isfinite(r_bu) & np.isfinite(r_td) & (r_td >= active_tol) & (r_bu <= zero_tol)

    n_pe_minus = int(is_pe_minus.sum())
    n_pe_plus = int(is_pe_plus.sum())
    has_both_mask = is_pe_minus.any(axis=1) & is_pe_plus.any(axis=1)
    n_conn_with_both = int(has_both_mask.sum())
    n_ordered_pairs = int((is_pe_minus.sum(axis=1) * is_pe_plus.sum(axis=1)).sum())

    return {
        "n_connectivity": int(W.shape[0]),
        "n_inputs": int(M.shape[0]),
        "n_combinations": int(W.shape[0] * M.shape[0]),
        "n_pe_minus": n_pe_minus,
        "n_pe_plus": n_pe_plus,
        "n_single_circuit_passing": n_pe_minus + n_pe_plus,
        "n_connectivity_with_both_pe": n_conn_with_both,
        "n_paired_combinations": n_ordered_pairs,
        "scenarios": {
            "eq": list(eq_pair),
            "bu_gt": list(bu_gt_pair),
            "td_gt": list(td_gt_pair),
        },
    }


def build_microcircuit_spec(
    w_mat: np.ndarray | None = None,
    *,
    transfer: str = "threshold_linear",
    drives: dict[str, float] | None = None,
):
    """Build a 4-cell-type (E, PV, SST, VIP) rate microcircuit via ``NeuronalTensor``."""
    if w_mat is None:
        w_mat = enumerate_connectivity_matrices()[0]
    rules = []
    for j, src in enumerate(CELL_TYPES):
        for i, tgt in enumerate(CELL_TYPES):
            val = float(w_mat[i, j])
            if val == 0.0:
                continue
            rules.append(nt.AreaConnection(
                source_area="A1", source_layer="L23", source_neuron_type=src,
                target_area="A1", target_layer="L23", target_neuron_type=tgt,
                mechanism=("AMPA" if val > 0 else "GABA_A"),
                static=nt.StaticParams(dT_ms=2.0),
                plastic=nt.PlasticParams(w_mech=abs(val)),
                delay_ms=0.5,
                probability=1.0,
            ))
    rate_p = {"tau_ms": TAU_MS, "transfer": str(transfer), "gain": 1.0, "sigma": 0.0, "r0": 0.0}
    drive_map = drives or {}
    return nt.NeuronalTensor(
        name="lee2025-microcircuit",
        areas=[nt.Area(name="A1", layers=[nt.Layer(
            name="L23",
            n_neurons=4,
            neuron_types=[
                nt.NeuronType.make(ct, fraction=0.25, emitter="rate",
                                   emitter_params=dict(rate_p), drive=float(drive_map.get(ct, 0.0)))
                for ct in CELL_TYPES
            ],
        )])],
        area_connections=rules,
    )


def run_stage0_pilot(
    seed: int = 0,
    tag: str = "stage0_b8",
    out_dir: str | Path | None = None,
    *,
    signed: bool = False,
) -> dict:
    """Run the Stage-0 motif search + ``emitter="rate"`` wiring smoke and write ``manifest.json``."""
    import tempfile
    import time

    import jax

    if out_dir is None:
        out_dir = Path(tempfile.gettempdir()) / "jaxfne_lee2025_pilot"
    lane_kit.refuse_scored_dir(out_dir, signed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fname = f"lee2025_seed{int(seed)}_{tag}.json"
    sha = lane_kit.git_sha(_repo_root)
    prior = lane_kit.refuse_existing(out, fname, sha, signed=signed)
    entries = {e["file"]: e for e in prior["runs"]} if prior else {}

    t0 = time.perf_counter()
    search_default = run_exhaustive_motif_search()
    search_binary = run_exhaustive_motif_search(
        eq_pair=(0.5, 0.5), bu_gt_pair=(1.0, 0.0), td_gt_pair=(0.0, 1.0),
    )
    t_search = time.perf_counter() - t0

    t1 = time.perf_counter()
    model = J.construct(
        build_microcircuit_spec(),
        nt.RuntimeConfiguration(seed=int(seed), duration_ms=100.0, dt_ms=0.5, emitter="rate"),
    )
    sim = J.Simulation(
        duration_ms=100.0,
        dt_ms=0.5,
        seed=int(seed),
        runtime=J.RuntimeConfig(recurrent_backend="edge_list"),
    )
    signals = model.simulate(sim)
    t_wire = time.perf_counter() - t1
    rates = np.asarray(signals.V_m, dtype=np.float64)
    assert bool(np.isfinite(rates).all()), "rate microcircuit must stay finite"

    import json
    (out / fname).write_text(json.dumps({
        "search_default": search_default,
        "search_binary": search_binary,
        "rate_smoke_shape": list(rates.shape),
    }, indent=2) + "\n", encoding="utf-8")

    backend = jax.default_backend()
    entry = {
        "seed": int(seed),
        "tag": tag,
        "file": fname,
        "dtype": "float32",
        "backend": backend,
        "wall_s": {"search": t_search, "rate_wire": t_wire},
        "regime": {"label": "stage0_motif_search", "finite": True, "n_combinations": 32768},
        "search_default": search_default,
        "search_binary": search_binary,
    }
    entries[fname] = entry
    manifest = {
        "git_sha": sha,
        "dtype": "float32",
        "backend": backend,
        "runs": list(entries.values()),
    }
    lane_kit.write_manifest(out, "manifest.json", manifest, sha=sha)
    return entry


def solve_active_set_steady_state(w_mat: np.ndarray, ext_vec: np.ndarray) -> tuple[bool, np.ndarray]:
    """Solve ``r = ReLU(W r + ext)`` analytically via active-set KKT check over ``2^4`` subsets.

    Returns ``(found_stable_kkt, r_star)``. Checks every active subset ``A subset {0..3}``
    for ``(I - W_AA) r_A = ext_A`` with ``r_A > 0`` and ``(W r + ext)_{A^c} <= 0``,
    requiring spectral radius / max real eigenvalue of ``(W_AA - I)`` < 0 for stability.
    """
    W = np.asarray(w_mat, dtype=np.float64)
    u = np.asarray(ext_vec, dtype=np.float64)
    for mask in range(16):
        act = [i for i in range(4) if (mask >> i) & 1]
        inact = [i for i in range(4) if not ((mask >> i) & 1)]
        r = np.zeros(4, dtype=np.float64)
        if act:
            sub = np.eye(len(act), dtype=np.float64) - W[np.ix_(act, act)]
            if abs(float(np.linalg.det(sub))) < 1e-12:
                continue
            r_act = np.linalg.solve(sub, u[act])
            if not bool(np.all(r_act > 1e-9)):
                continue
            evals = np.linalg.eigvals(W[np.ix_(act, act)] - np.eye(len(act)))
            if not bool(np.all(evals.real < -1e-9)):
                continue
            r[act] = r_act
        net = W @ r + u
        if inact and not bool(np.all(net[inact] <= 1e-9)):
            continue
        return True, r
    return False, np.zeros(4, dtype=np.float64)


def analyze_feasible_input_cones(
    *,
    ratios_gt: tuple[float, ...] = (1.2, 1.5, 2.0, 4.0, 100.0),
    zero_tol: float = 1e-4,
    active_tol: float = 1e-3,
    dt_ms: float = 1.0,
    n_steps: int = 1000,
) -> dict:
    """Characterize feasible input cones ``rho = TD / BU`` via positive 1-homogeneity.

    Because ``ReLU(c z) = c ReLU(z)`` for ``c > 0``, steady-state selectivity depends
    only on the ratio ``rho = TD / BU`` (ray angle ``theta = arctan(rho)``).
    Classifies ``(W, M)`` pairs across mild-to-extreme contrast ratios into:
    - ``cone_complete``: ``r_E == 0`` at ``rho=1``, active across all tested ``rho > 1`` (or ``< 1``), silent on opposite side;
    - ``contrast_dependent``: passes at extreme contrast (``rho=100`` / ``0.01``) but fails at mild contrast (``rho=1.2`` / ``1/1.2``);
    - ``divergent_at_eq``: ``r_E`` fails to converge / blows up at ``BU == TD``.
    """
    W = enumerate_connectivity_matrices()
    M = enumerate_input_patterns()

    def _run_pair(bu: float, td: float) -> np.ndarray:
        ext = (bu * M[:, 0, :] + td * M[:, 1, :])[None, :, :]
        return simulate_motif_euler_batch(W, ext, dt_ms=dt_ms, n_steps=n_steps)[:, :, 0]

    r_eq = _run_pair(1.0, 1.0)
    finite_eq = np.isfinite(r_eq) & (r_eq < 1e4)
    zero_eq = finite_eq & (r_eq <= zero_tol)

    # Sweep TD/BU > 1 (PE+ candidates) and BU/TD > 1 (PE- candidates)
    r_td_list = [_run_pair(1.0, float(rho)) for rho in ratios_gt]
    r_bu_list = [_run_pair(float(rho), 1.0) for rho in ratios_gt]

    # Mildest contrast (first ratio) vs extreme contrast (last ratio)
    mild_pe_plus = (
        zero_eq
        & np.isfinite(r_td_list[0]) & (r_td_list[0] >= active_tol) & (r_td_list[0] < 1e4)
        & np.isfinite(r_bu_list[0]) & (r_bu_list[0] <= zero_tol)
    )
    mild_pe_minus = (
        zero_eq
        & np.isfinite(r_bu_list[0]) & (r_bu_list[0] >= active_tol) & (r_bu_list[0] < 1e4)
        & np.isfinite(r_td_list[0]) & (r_td_list[0] <= zero_tol)
    )
    ext_pe_plus = (
        zero_eq
        & np.isfinite(r_td_list[-1]) & (r_td_list[-1] >= active_tol) & (r_td_list[-1] < 1e4)
        & np.isfinite(r_bu_list[-1]) & (r_bu_list[-1] <= zero_tol)
    )
    ext_pe_minus = (
        zero_eq
        & np.isfinite(r_bu_list[-1]) & (r_bu_list[-1] >= active_tol) & (r_bu_list[-1] < 1e4)
        & np.isfinite(r_td_list[-1]) & (r_td_list[-1] <= zero_tol)
    )

    cone_pe_plus = zero_eq.copy()
    cone_pe_minus = zero_eq.copy()
    for rt, rb in zip(r_td_list, r_bu_list):
        cone_pe_plus &= np.isfinite(rt) & (rt >= active_tol) & (rt < 1e4) & np.isfinite(rb) & (rb <= zero_tol)
        cone_pe_minus &= np.isfinite(rb) & (rb >= active_tol) & (rb < 1e4) & np.isfinite(rt) & (rt <= zero_tol)

    return {
        "n_divergent_at_eq": int((~finite_eq).sum()),
        "cone_complete": {
            "n_pe_plus": int(cone_pe_plus.sum()),
            "n_pe_minus": int(cone_pe_minus.sum()),
            "n_connectivity_with_both": int((cone_pe_plus.any(axis=1) & cone_pe_minus.any(axis=1)).sum()),
        },
        "mild_contrast": {
            "ratio": float(ratios_gt[0]),
            "n_pe_plus": int(mild_pe_plus.sum()),
            "n_pe_minus": int(mild_pe_minus.sum()),
            "n_connectivity_with_both": int((mild_pe_plus.any(axis=1) & mild_pe_minus.any(axis=1)).sum()),
        },
        "extreme_contrast": {
            "ratio": float(ratios_gt[-1]),
            "n_pe_plus": int(ext_pe_plus.sum()),
            "n_pe_minus": int(ext_pe_minus.sum()),
            "n_connectivity_with_both": int((ext_pe_plus.any(axis=1) & ext_pe_minus.any(axis=1)).sum()),
        },
        "cone_pe_plus_mask": cone_pe_plus,
        "cone_pe_minus_mask": cone_pe_minus,
    }


_VAR_EDGE_NAMES: tuple[str, ...] = (
    "PV->PV", "PV->SST", "PV->VIP",
    "SST->PV", "SST->SST", "SST->VIP",
    "VIP->E", "VIP->PV", "VIP->VIP",
)


def characterize_feasible_contrast_sets(
    *,
    ratios: tuple[float, ...] = (1.05, 1.1, 1.2, 1.5, 2.0, 3.0, 5.0, 10.0, 100.0),
    zero_tol: float = 1e-4,
    active_tol: float = 1e-3,
    dt_ms: float = 1.0,
    n_steps: int = 1000,
) -> dict:
    """Partition all 512 connectivity matrices by ``C_W = {rho : PE+(W,rho) and PE-(W,rho)}``.

    Classes (pairwise disjoint, sum == 512):
    - ``universal``: passes at every tested ratio ``rho in ratios``;
    - ``threshold_gated``: fails at ``ratios[0]``, passes monotonically above some ``rho_min``;
    - ``band_limited``: non-empty ``C_W`` that fails at ``ratios[-1]`` (or non-monotone);
    - ``infeasible``: ``C_W`` is empty across all tested ratios.
    """
    W = enumerate_connectivity_matrices()
    M = enumerate_input_patterns()

    def _run_pair(bu: float, td: float) -> np.ndarray:
        ext = (bu * M[:, 0, :] + td * M[:, 1, :])[None, :, :]
        return simulate_motif_euler_batch(W, ext, dt_ms=dt_ms, n_steps=n_steps)[:, :, 0]

    r_eq = _run_pair(1.0, 1.0)
    zero_eq = np.isfinite(r_eq) & (r_eq <= zero_tol)

    both_by_rho = np.zeros((W.shape[0], len(ratios)), dtype=bool)
    for k, rho in enumerate(ratios):
        r_td = _run_pair(1.0, float(rho))
        r_bu = _run_pair(float(rho), 1.0)
        pe_p = zero_eq & np.isfinite(r_td) & (r_td >= active_tol) & (r_td < 1e4) & np.isfinite(r_bu) & (r_bu <= zero_tol)
        pe_m = zero_eq & np.isfinite(r_bu) & (r_bu >= active_tol) & (r_bu < 1e4) & np.isfinite(r_td) & (r_td <= zero_tol)
        both_by_rho[:, k] = pe_p.any(axis=1) & pe_m.any(axis=1)

    is_universal = both_by_rho.all(axis=1)
    is_infeasible = ~both_by_rho.any(axis=1)
    is_threshold_gated = np.zeros(W.shape[0], dtype=bool)
    is_band_limited = np.zeros(W.shape[0], dtype=bool)
    for c in range(W.shape[0]):
        if is_universal[c] or is_infeasible[c]:
            continue
        row = both_by_rho[c]
        first_true = int(np.argmax(row))
        if (not row[0]) and bool(row[first_true:].all()):
            is_threshold_gated[c] = True
        else:
            is_band_limited[c] = True

    # Structural graph invariants over the 9 variable inhibitory edges
    bits = ((np.arange(512)[:, None] >> np.arange(9)) & 1).astype(bool)
    edge_rates = {}
    for k, ename in enumerate(_VAR_EDGE_NAMES):
        u_rate = float(bits[is_universal, k].mean()) if is_universal.any() else 0.0
        i_rate = float(bits[is_infeasible, k].mean()) if is_infeasible.any() else 0.0
        edge_rates[ename] = {"universal_frac": u_rate, "infeasible_frac": i_rate}

    return {
        "ratios": [float(r) for r in ratios],
        "counts": {
            "universal": int(is_universal.sum()),
            "threshold_gated": int(is_threshold_gated.sum()),
            "band_limited": int(is_band_limited.sum()),
            "infeasible": int(is_infeasible.sum()),
            "total": int(W.shape[0]),
        },
        "counts_by_rho": {str(float(r)): int(both_by_rho[:, k].sum()) for k, r in enumerate(ratios)},
        "edge_rates": edge_rates,
        "universal_mask": is_universal,
        "feasible_mask": ~is_infeasible,
        "infeasible_mask": is_infeasible,
    }


def matched_edge_transitions(cw_result: dict) -> dict[str, dict]:
    """Quantify causal single-edge transitions across all 256 matched pairs per edge.

    For each of the 9 variable inhibitory edges ``e``, pairs every matrix ``c0``
    lacking edge ``e`` with ``c1 = c0 ^ (1 << e)`` (identical on the other 8 edges).
    """
    is_univ = np.asarray(cw_result["universal_mask"], dtype=bool)
    is_feas = np.asarray(cw_result["feasible_mask"], dtype=bool)
    indices = np.arange(512)
    out = {}
    for k, ename in enumerate(_VAR_EDGE_NAMES):
        m0 = (indices & (1 << k)) == 0
        c0 = indices[m0]
        c1 = c0 ^ (1 << k)
        u0, u1 = is_univ[c0], is_univ[c1]
        f0, f1 = is_feas[c0], is_feas[c1]
        gain_u = int((~u0 & u1).sum())
        lose_u = int((u0 & ~u1).sum())
        keep_u = int((u0 & u1).sum())
        neither_u = int((~u0 & ~u1).sum())
        gain_f = int((~f0 & f1).sum())
        lose_f = int((f0 & ~f1).sum())
        out[ename] = {
            "n_pairs": 256,
            "gain_universal": gain_u,
            "lose_universal": lose_u,
            "keep_universal": keep_u,
            "neither_universal": neither_u,
            "net_universal_delta": gain_u - lose_u,
            "gain_feasible": gain_f,
            "lose_feasible": lose_f,
            "net_feasible_delta": gain_f - lose_f,
        }
    return out


def run_cocopc_exact_stage0_search(
    *,
    input_str: float = 1.0,
    offset_str: float = 0.5,
    low_thresh: float = 0.1,
    high_thresh: float = 0.4,
    t_s: float = 1.0,
    dt_ms: float = 1.0,
) -> dict[str, object]:
    """Run CoCoPC ``combinatorial_search.py`` Stage-0 protocol across all 512 circuits x 64 inputs.

    Uses ``E->E = +1``, ``tau = 20 ms``, ReLU, and vectorized Euler integration
    over ``(BU, TD)`` contrasts ``(offset, offset)``, ``(input, offset)`` (BU>TD),
    and ``(offset, input)`` (BU<TD) with thresholds ``[(0.0, low_thresh), high_thresh]``.
    """
    W_all = enumerate_connectivity_matrices()  # [512, 4, 4]
    inp_bits = ((np.arange(64)[:, None] >> np.arange(6)) & 1).astype(np.float64)
    # Build (BU, TD) masks [64, 2, 4]: BU->E=1, TD->VIP=1 fixed + 6 variable bits
    bu_mask = np.zeros((64, 4), dtype=np.float64)
    td_mask = np.zeros((64, 4), dtype=np.float64)
    bu_mask[:, 0] = 1.0
    td_mask[:, 3] = 1.0
    for k, (src_idx, tgt_idx) in enumerate(_VAR_INPUTS):
        if src_idx == 0:
            bu_mask[:, tgt_idx] = inp_bits[:, k]
        else:
            td_mask[:, tgt_idx] = inp_bits[:, k]

    n_steps = max(100, int(round(float(t_s) * 1000.0 / float(dt_ms))))
    alpha = float(dt_ms) / TAU_MS

    def _run_batch(bu_amp: float, td_amp: float) -> np.ndarray:
        u = bu_amp * bu_mask + td_amp * td_mask  # [64, 4]
        r = np.zeros((512, 64, 4), dtype=np.float64)
        for _ in range(n_steps):
            rec = np.einsum("mij,mpj->mpi", W_all, r)
            r = r + alpha * (-r + np.maximum(rec + u[None, :, :], 0.0))
            r = np.clip(r, 0.0, 1e4)
        return r[:, :, 0]  # E rate [512, 64]

    r_eq = _run_batch(float(offset_str), float(offset_str))
    r_bu = _run_batch(float(input_str), float(offset_str))
    r_td = _run_batch(float(offset_str), float(input_str))

    base_ok = (r_eq >= 0.0) & (r_eq <= float(low_thresh))
    ppe_ok = base_ok & (r_bu >= float(high_thresh)) & (r_td <= float(low_thresh))
    npe_ok = base_ok & (r_td >= float(high_thresh)) & (r_bu <= float(low_thresh))

    ppe_circuits = np.any(ppe_ok, axis=1)
    npe_circuits = np.any(npe_ok, axis=1)
    univ_circuits = ppe_circuits & npe_circuits
    return {
        "n_total_circuits": 512,
        "n_input_patterns": 64,
        "n_ppe_feasible": int(np.sum(ppe_circuits)),
        "n_npe_feasible": int(np.sum(npe_circuits)),
        "n_universal": int(np.sum(univ_circuits)),
        "published_claim": 173,
        "sensitivity_range": [135, 215],
        "input_str": float(input_str),
        "offset_str": float(offset_str),
        "thresholds": [[0.0, float(low_thresh)], float(high_thresh)],
    }


def _run_cocopc_infer_block(
    W: np.ndarray,
    X: np.ndarray,
    *,
    n_steps: int = 120,
    dt_ms: float = 1.0,
    tau_ms: float = 10.0,
    silence: str | None = None,
) -> dict[str, np.ndarray | float]:
    """Simulate 2-layer CoCoPC predictive-coding inference with optional silencing."""
    n_in, batch = X.shape
    n_hid = W.shape[0]
    alpha = float(dt_ms) / float(tau_ms)

    rep_e0 = np.zeros((n_in, batch), dtype=np.float64)
    ppe_pyr = np.zeros((n_in, batch), dtype=np.float64)
    ppe_pv = np.zeros((n_in, batch), dtype=np.float64)
    ppe_sst = np.zeros((n_in, batch), dtype=np.float64)
    ppe_vip = np.zeros((n_in, batch), dtype=np.float64)
    npe_pyr = np.zeros((n_in, batch), dtype=np.float64)
    npe_pv = np.zeros((n_in, batch), dtype=np.float64)
    npe_sst = np.zeros((n_in, batch), dtype=np.float64)
    npe_vip = np.zeros((n_in, batch), dtype=np.float64)
    rep_e1 = np.zeros((n_hid, batch), dtype=np.float64)
    rep_i1 = np.zeros((n_hid, batch), dtype=np.float64)
    rep_r1 = np.zeros((n_hid, batch), dtype=np.float64)

    def _step(r: np.ndarray, inp: np.ndarray, is_silenced: bool = False) -> np.ndarray:
        if is_silenced:
            return np.zeros_like(r)
        return np.clip(r + alpha * (-r + np.maximum(inp, 0.0)), 0.0, 1e3)

    s_pv = silence == "PV"
    s_sst = silence == "SST"
    s_vip = silence == "VIP"

    for _ in range(n_steps):
        pred = W.T @ rep_r1
        rep_e0 = _step(rep_e0, X)
        ppe_pyr = _step(ppe_pyr, rep_e0 - ppe_pv - ppe_sst + ppe_pyr)
        ppe_pv = _step(ppe_pv, ppe_pyr + pred, s_pv)
        ppe_sst = _step(ppe_sst, ppe_pyr - ppe_vip + pred, s_sst)
        ppe_vip = _step(ppe_vip, ppe_pyr + pred, s_vip)

        npe_pyr = _step(npe_pyr, rep_e0 + pred + npe_pyr - npe_pv - npe_sst)
        npe_pv = _step(npe_pv, rep_e0 + npe_pyr, s_pv)
        npe_sst = _step(npe_sst, rep_e0 + pred + npe_pyr - npe_vip, s_sst)
        npe_vip = _step(npe_vip, pred + npe_pyr, s_vip)

        rep_e1 = _step(rep_e1, W @ ppe_pyr)
        rep_i1 = _step(rep_i1, W @ npe_pyr)
        rep_r1 = _step(rep_r1, rep_e1 - rep_i1 + rep_r1)

    pred_final = W.T @ rep_r1
    recon_mse = float(np.mean((X - pred_final) ** 2))
    return {
        "ppe_pyr": ppe_pyr,
        "npe_pyr": npe_pyr,
        "rep_r1": rep_r1,
        "pred": pred_final,
        "recon_mse": recon_mse,
        "mean_ppe": float(np.mean(ppe_pyr)),
        "mean_npe": float(np.mean(npe_pyr)),
    }


def verify_relu_stability_and_trajectory(
    W: np.ndarray,
    u: np.ndarray,
    r_fp: np.ndarray,
    *,
    tau_ms: float = TAU_MS,
    dt_ms: float = 0.5,
    delay_steps: int = 1,
    eps: float = 1e-3,
    n_steps: int = 1000,
) -> dict[str, object]:
    """Verify Layer-1 KKT consistency, Layer-2 linear/delayed stability, and Layer-3 perturbed trajectory."""
    from jaxfne.emitters_rate import (
        check_relu_fixed_point_and_stability,
        make_rate_params,
        simulate_rate_edge,
    )

    w_arr = np.asarray(W, dtype=np.float64)
    u_arr = np.asarray(u, dtype=np.float64).ravel()
    r_arr = np.asarray(r_fp, dtype=np.float64).ravel()
    n = r_arr.shape[0]
    layer12 = check_relu_fixed_point_and_stability(
        w_arr, u_arr, r_arr, tau_ms=tau_ms, dt_ms=dt_ms, delay_steps=delay_steps
    )

    r0 = np.maximum(r_arr + float(eps), 0.0)
    params = make_rate_params([f"U{i}" for i in range(n)])
    params = params.__class__(
        tau_ms=np.full((n,), float(tau_ms), dtype=np.float64),
        transfer=tuple("relu" for _ in range(n)),
        gain=np.ones((n,), dtype=np.float64),
        sigma=np.zeros((n,), dtype=np.float64),
        r0=r0,
        drive=u_arr,
        sign=np.ones((n,), dtype=np.float64),
        W=np.zeros((0, 0), dtype=np.float64),
        labels=params.labels,
    )
    pre, post = np.meshgrid(np.arange(n, dtype=np.int64), np.arange(n, dtype=np.int64))
    pre_f = pre.ravel()
    post_f = post.ravel()
    w_f = w_arr[post_f, pre_f]
    sim = simulate_rate_edge(
        params,
        n_steps=int(n_steps),
        dt_ms=float(dt_ms),
        edge_pre=pre_f,
        edge_post=post_f,
        edge_weight=w_f,
        edge_delay_steps=np.full(pre_f.shape, int(delay_steps), dtype=np.int64),
        drive=u_arr,
    )
    traj = np.asarray(sim["rates"], dtype=np.float64)
    diffs = np.max(np.abs(traj - r_arr[None, :]), axis=1)
    init_pert = float(np.max(np.abs(r0 - r_arr)))
    final_dev = float(diffs[-1])
    max_dev = float(np.max(diffs))
    traj_conv = bool(final_dev < 1e-4)
    traj_div = bool(final_dev > 5.0 * init_pert or max_dev > 10.0 * init_pert)
    return {
        **layer12,
        "delay_steps": int(delay_steps),
        "initial_perturbation": init_pert,
        "final_deviation": final_dev,
        "max_deviation": max_dev,
        "trajectory_converged": traj_conv,
        "trajectory_diverged_or_oscillated": traj_div,
    }


def run_stage1_hebbian_pc_experiment(
    *,
    seed: int = 0,
    n_epochs: int = 80,
    lr: float = 2e-2,
    alpha: float = 1e-4,
    n_in: int = 16,
    n_hid: int = 8,
    n_train: int = 12,
    n_test: int = 8,
    latent_rank: int = 4,
) -> dict[str, object]:
    """Run Stage-1 CoCoPC Hebbian PC with frozen unseen X_test, lr=0 null, shuffled control, and 4 ablations."""
    import hashlib
    from jaxfne.emitters_rate import rate_hebbian_weight_update

    rng = np.random.default_rng(int(seed))
    basis = np.zeros((n_in, latent_rank), dtype=np.float64)
    block = max(1, n_in // latent_rank)
    for k in range(latent_rank):
        basis[k * block : min(n_in, (k + 1) * block), k] = 1.0
    basis /= np.maximum(np.linalg.norm(basis, axis=0, keepdims=True), 1e-12)

    def _draw_patterns(m: int) -> tuple[np.ndarray, np.ndarray]:
        codes = np.zeros((latent_rank, m), dtype=np.float64)
        labels = np.zeros((m,), dtype=int)
        for j in range(m):
            cls = j % latent_rank
            labels[j] = cls
            codes[cls, j] = rng.uniform(0.7, 1.2)
        return basis @ codes, labels

    X_train, train_labels = _draw_patterns(n_train)
    X_test, _test_labels = _draw_patterns(n_test)
    unseen_test_sha256 = hashlib.sha256(np.ascontiguousarray(X_test, dtype=np.float64).tobytes()).hexdigest()

    def _strict_cross_class_derangement(labels_arr: np.ndarray) -> np.ndarray:
        m = len(labels_arr)
        shift = 1
        while labels_arr[(np.arange(m) + shift) % m].tolist() == labels_arr.tolist() or np.any(
            labels_arr[(np.arange(m) + shift) % m] == labels_arr
        ):
            shift += 1
            if shift >= m:
                raise ValueError("Cannot form cross-class derangement on single-class labels")
        base_perm = (np.arange(m) + shift) % m
        # Randomize within valid non-colliding pairs while keeping zero collisions & zero fixed points.
        for _ in range(2 * m):
            a, b = int(rng.integers(0, m)), int(rng.integers(0, m))
            if a != b and labels_arr[base_perm[a]] != labels_arr[b] and labels_arr[base_perm[b]] != labels_arr[a]:
                if base_perm[a] != b and base_perm[b] != a:
                    base_perm[a], base_perm[b] = base_perm[b], base_perm[a]
        return base_perm

    perm = _strict_cross_class_derangement(train_labels)
    shuffled_same_class_collisions = int(np.sum(train_labels[perm] == train_labels))
    shuffled_fixed_points = int(np.sum(perm == np.arange(n_train)))
    norms_tr = np.maximum(np.linalg.norm(X_train, axis=0), 1e-12)
    shuffled_pair_mean_cosine = float(
        np.mean(np.sum(X_train * X_train[:, perm], axis=0) / (norms_tr * norms_tr[perm]))
    )

    W_init = rng.uniform(0.0, 1.0, size=(n_hid, n_in)) / np.sqrt(float(n_in))

    # 1. lr=0 null on frozen unseen X_test
    null_unseen = _run_cocopc_infer_block(W_init, X_test)
    unseen_mse_null = float(null_unseen["recon_mse"])

    # 2. Shuffled-learning control (strict cross-class derangement breaking stimulus-specific Hebbian pairing)
    W_shuf = W_init.copy()
    for _ in range(int(n_epochs)):
        inf_s = _run_cocopc_infer_block(W_shuf, X_train)
        W_shuf = rate_hebbian_weight_update(
            W_shuf,
            inf_s["ppe_pyr"],
            inf_s["rep_r1"][:, perm],
            lr=float(lr),
            r_pre_neg=inf_s["npe_pyr"],
            decay=float(alpha),
            nonneg=True,
        )
    shuf_unseen = _run_cocopc_infer_block(W_shuf, X_test)
    unseen_mse_shuffled = float(shuf_unseen["recon_mse"])

    # 3. Matched Hebbian learning on X_train -> evaluated on frozen unseen X_test
    W = W_init.copy()
    mse_history: list[float] = []
    for _ in range(int(n_epochs)):
        inf = _run_cocopc_infer_block(W, X_train)
        mse_history.append(float(inf["recon_mse"]))
        W = rate_hebbian_weight_update(
            W,
            inf["ppe_pyr"],
            inf["rep_r1"],
            lr=float(lr),
            r_pre_neg=inf["npe_pyr"],
            decay=float(alpha),
            nonneg=True,
        )

    final_ctrl_unseen = _run_cocopc_infer_block(W, X_test, silence=None)
    unseen_mse_hebbian = float(final_ctrl_unseen["recon_mse"])

    ablations_unseen: dict[str, dict[str, float]] = {}
    for cond, sil in [("Control", None), ("PV_off", "PV"), ("SST_off", "SST"), ("VIP_off", "VIP")]:
        res = _run_cocopc_infer_block(W, X_test, silence=sil)
        ablations_unseen[cond] = {
            "recon_mse": float(res["recon_mse"]),
            "mean_ppe": float(res["mean_ppe"]),
            "mean_npe": float(res["mean_npe"]),
            "delta_mse_vs_control": float(res["recon_mse"]) - unseen_mse_hebbian,
        }

    mse_initial = float(mse_history[0])
    return {
        "seed": int(seed),
        "n_epochs": int(n_epochs),
        "lr": float(lr),
        "alpha": float(alpha),
        "n_train": int(n_train),
        "n_test": int(n_test),
        "unseen_test_sha256": unseen_test_sha256,
        "mse_initial": mse_initial,
        "mse_final": unseen_mse_hebbian,
        "mse_reduction_ratio": float(unseen_mse_null / max(unseen_mse_hebbian, 1e-12)),
        "null_lr0_mse_final": unseen_mse_null,
        "unseen_mse_hebbian": unseen_mse_hebbian,
        "unseen_mse_null_lr0": unseen_mse_null,
        "unseen_mse_shuffled": unseen_mse_shuffled,
        "beats_null_lr0": bool(unseen_mse_hebbian < unseen_mse_null),
        "beats_null_lr0_unseen": bool(unseen_mse_hebbian < unseen_mse_null),
        "beats_shuffled_unseen": bool(unseen_mse_hebbian < unseen_mse_shuffled),
        "shuffled_same_class_collisions": shuffled_same_class_collisions,
        "shuffled_fixed_points": shuffled_fixed_points,
        "shuffled_pair_mean_cosine": shuffled_pair_mean_cosine,
        "ablations": ablations_unseen,
        "ablations_unseen": ablations_unseen,
    }
