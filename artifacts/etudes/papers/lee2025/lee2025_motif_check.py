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
