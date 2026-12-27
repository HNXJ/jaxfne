"""Full-size network of Lee, Pennartz & Mejias (2025), transcribed from the authors' code.

Source: github.com/Kwangjun-uva/CoCoPC, commit 18a2391e (``script/pc_network.py``, ``network.compute``), MIT licence.
The trained weights and images are the authors' Git LFS files. They are not stored here: ``load_authors_data`` reads
them from a folder, checks their SHA-256 and unpickles NumPy arrays only.

NumPy only: this route shares no code with jaxfne.
"""

from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

import numpy as np

DATA_URL = "https://media.githubusercontent.com/media/Kwangjun-uva/CoCoPC/master/results/"
DATA_SHA256 = {
    "weights.pkl": "3f7d6876ee679f4dbcbdcbee0f0d5d4fbd38ee8ec491b6b6ff729ec215717d68",
    "dataset.pkl": "a01908bb6bfe552f56f782aa6591847830b1fb89f842ebdcde80639034c7f82c",
}
DT_MS = 1.0
TAU_MS = 20.0
ISI_STEPS = 10
STIM_STEPS = 2000
PE_CELLS = ("pyr", "pv", "sst", "vip")
SILENCE = (None, "pv", "sst", "vip")

_SAFE = {
    (f"numpy.{core}.{mod}", name)
    for core in ("core", "_core")
    for mod, name in (("numeric", "_frombuffer"), ("multiarray", "_reconstruct"), ("multiarray", "scalar"))
} | {("numpy", "ndarray"), ("numpy", "dtype")}


class _ArraysOnly(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in _SAFE:
            raise pickle.UnpicklingError(f"refused {module}.{name}")
        return super().find_class(module, name)


def load_authors_data(folder: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(W, test_x, test_y)``: weights (784, 1024), images (2560, 1024) in [0, 1], classes."""
    out = {}
    for name, want in DATA_SHA256.items():
        path = Path(folder) / name
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        if got != want:
            raise ValueError(f"{path} has SHA-256 {got}, not {want}; fetch it from {DATA_URL}{name}")
        with path.open("rb") as f:
            out[name] = _ArraysOnly(f).load()
    data = out["dataset.pkl"]
    return out["weights.pkl"]["01"], data["test_x"], data["test_y"]


def simulate(
    W: np.ndarray,
    sequence: list[np.ndarray],
    *,
    silence: str | None = None,
    held: np.ndarray | None = None,
    state: dict | None = None,
    dt_ms: float = DT_MS,
    tau_ms: float = TAU_MS,
    isi_steps: int = ISI_STEPS,
    stim_steps: int = STIM_STEPS,
) -> dict:
    """Present each ``(batch, n_in)`` array of ``sequence`` for ``stim_steps``, after ``isi_steps`` of blank input.

    ``silence`` sets one interneuron type to zero in both error circuits. ``held``, shape ``(batch, n_in)``, replaces the
    prediction by a constant and so opens the loop between the areas. Units update in the authors' order, each from the newest values. Returns population means
    ``rep``, ``ppe`` and ``npe``, shape ``(steps, batch)``, the last prediction, shape ``(batch, n_in)``, and ``state``.
    ``state`` (from an earlier result) continues that run; without it all rates start at 0.
    """
    n_hid, n_in = W.shape
    batch = sequence[0].shape[0]
    k = dt_ms / tau_ms
    r = {f"{pe}_{c}": np.zeros((n_in, batch)) for pe in ("p", "n") for c in PE_CELLS}
    e0 = np.zeros((n_in, batch))
    e1, i1, rep = (np.zeros((n_hid, batch)) for _ in range(3))
    if state is not None:
        r = dict(state["r"])
        e0, e1, i1, rep = state["rest"]
    traces = {name: [] for name in ("rep", "ppe", "npe")}

    def step(old, inp):
        return old + k * (np.maximum(inp, 0.0) - old)

    def cell(name, inp):
        r[name] = np.zeros((n_in, batch)) if silence == name[2:] else step(r[name], inp)

    pred = np.zeros((n_in, batch))
    for image in sequence:
        for t in range(isi_steps + stim_steps):
            x = image.T if t >= isi_steps else np.zeros((n_in, batch))
            e0 = step(e0, x)
            pred = W.T @ rep
            p = pred if held is None else held.T
            cell("p_pyr", e0 - r["p_pv"] - r["p_sst"] + r["p_pyr"])
            cell("p_pv", r["p_pyr"] + p)
            cell("p_sst", r["p_pyr"] - r["p_vip"] + p)
            cell("p_vip", r["p_pyr"] + p)
            cell("n_pyr", e0 + p + r["n_pyr"] - r["n_pv"] - r["n_sst"])
            cell("n_pv", e0 + r["n_pyr"])
            cell("n_sst", e0 + p + r["n_pyr"] - r["n_vip"])
            cell("n_vip", p + r["n_pyr"])
            e1 = step(e1, W @ r["p_pyr"])
            i1 = step(i1, W @ r["n_pyr"])
            rep = step(rep, e1 - i1 + rep)
            traces["rep"].append(rep.mean(0))
            traces["ppe"].append(r["p_pyr"].mean(0))
            traces["npe"].append(r["n_pyr"].mean(0))
    return {**{name: np.array(v) for name, v in traces.items()}, "pred": (W.T @ rep).T,
            "state": {"r": r, "rest": (e0, e1, i1, rep)}}
