"""The same two-area network on jaxfne's rate simulator, as one weighted edge list.

The authors update the cell groups one after another, each from the newest values. jaxfne updates all units at once from
the previous step. The two agree as the time step goes to zero (``test_dynamics.py``).
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import jaxfne  # noqa: E402
from cocopc_port import DT_MS, ISI_STEPS, STIM_STEPS, TAU_MS  # noqa: E402
from jaxfne.emitters_rate import make_rate_params, simulate_rate_edge  # noqa: E402

assert "site-packages" not in jaxfne.__file__, jaxfne.__file__

INPUT_GROUPS = ("e0", "p_pyr", "p_pv", "p_sst", "p_vip", "n_pyr", "n_pv", "n_sst", "n_vip")
HIDDEN_GROUPS = ("e1", "i1", "rep")
# (source, target, weight), one to one; the authors' fixed weights are all 1.
WITHIN = (
    ("e0", "p_pyr", 1), ("p_pyr", "p_pyr", 1), ("p_pv", "p_pyr", -1), ("p_sst", "p_pyr", -1),
    ("p_pyr", "p_pv", 1), ("p_pyr", "p_sst", 1), ("p_vip", "p_sst", -1), ("p_pyr", "p_vip", 1),
    ("e0", "n_pyr", 1), ("n_pyr", "n_pyr", 1), ("n_pv", "n_pyr", -1), ("n_sst", "n_pyr", -1),
    ("e0", "n_pv", 1), ("n_pyr", "n_pv", 1),
    ("e0", "n_sst", 1), ("n_pyr", "n_sst", 1), ("n_vip", "n_sst", -1), ("n_pyr", "n_vip", 1),
    ("e1", "rep", 1), ("i1", "rep", -1), ("rep", "rep", 1),
)
FORWARD = (("p_pyr", "e1"), ("n_pyr", "i1"))
PREDICTED = ("p_pv", "p_sst", "p_vip", "n_pyr", "n_sst", "n_vip")


def build_edges(W: np.ndarray, *, silence: str | None = None, loop: bool = True):
    """Return ``(offsets, n_units, pre, post, weight)``. A silenced cell type loses its input and stays at 0."""
    n_hid, n_in = W.shape
    sizes = {**dict.fromkeys(INPUT_GROUPS, n_in), **dict.fromkeys(HIDDEN_GROUPS, n_hid)}
    starts = np.cumsum([0, *sizes.values()])
    at = dict(zip(sizes, starts[:-1], strict=True))
    off = {f"p_{silence}", f"n_{silence}"} if silence else set()
    pre, post, weight = [], [], []

    def add(src, tgt, i, j, w):
        if tgt not in off:
            pre.append(at[src] + i)
            post.append(at[tgt] + j)
            weight.append(np.broadcast_to(np.asarray(w, dtype=np.float64), np.shape(i)))

    for src, tgt, w in WITHIN:
        idx = np.arange(sizes[src])
        add(src, tgt, idx, idx, w)
    hid, inp = np.nonzero(W)
    w = W[hid, inp]
    for src, tgt in FORWARD:
        add(src, tgt, inp, hid, w)
    if loop:
        for tgt in PREDICTED:
            add("rep", tgt, hid, inp, w)
    return at, int(starts[-1]), np.concatenate(pre), np.concatenate(post), np.concatenate(weight)


def simulate(
    W: np.ndarray,
    sequence: list[np.ndarray],
    *,
    silence: str | None = None,
    held: np.ndarray | None = None,
    state: np.ndarray | None = None,
    dt_ms: float = DT_MS,
    tau_ms: float = TAU_MS,
    isi_steps: int = ISI_STEPS,
    stim_steps: int = STIM_STEPS,
) -> dict:
    """Same arguments and results as ``cocopc_port.simulate``; the images of a batch run one by one."""
    n_hid, n_in = W.shape
    at, n, pre, post, weight = build_edges(W, silence=silence, loop=held is None)
    params = dataclasses.replace(
        make_rate_params([f"U{i}" for i in range(n)]),
        tau_ms=np.full(n, float(tau_ms)), transfer=("relu",) * n, gain=np.ones(n), sigma=np.zeros(n),
        r0=np.zeros(n), drive=np.zeros(n), sign=np.ones(n), W=np.zeros((0, 0)),
    )
    delay = np.ones(pre.shape, dtype=np.int64)
    span = isi_steps + stim_steps
    out = {"rep": [], "ppe": [], "npe": [], "pred": [], "state": []}
    for b in range(sequence[0].shape[0]):
        ext = np.zeros((span * len(sequence), n))
        for k, image in enumerate(sequence):
            ext[k * span + isi_steps:(k + 1) * span, at["e0"]:at["e0"] + n_in] = image[b]
        if held is not None:
            for tgt in PREDICTED:
                if tgt[2:] != silence:
                    ext[:, at[tgt]:at[tgt] + n_in] += held[b]
        start = params if state is None else dataclasses.replace(params, r0=state[b])
        rates = simulate_rate_edge(
            start, n_steps=ext.shape[0], dt_ms=dt_ms, edge_pre=pre, edge_post=post, edge_weight=weight,
            edge_delay_steps=delay, drive=np.zeros(n), poisson=ext,
        )["rates"]
        for key, group, size in (("rep", "rep", n_hid), ("ppe", "p_pyr", n_in), ("npe", "n_pyr", n_in)):
            out[key].append(rates[:, at[group]:at[group] + size].mean(1))
        out["state"].append(rates[-1])
        out["pred"].append(rates[-1, at["rep"]:at["rep"] + n_hid] @ W)
    return {k: np.array(v) if k in ("pred", "state") else np.array(v).T for k, v in out.items()}
