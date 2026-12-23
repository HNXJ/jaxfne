"""Which noise sources does the linear theory need to give the measured count variances? Exploratory, on runs that were already scored.

With the slopes measured in the network (``insitu_slope.py``) the theory gives, for every level and counting window, the variance of the E and of the
inhibitory rate and their correlation. The two variances are linear in the source Fano factors ``f_E`` and ``f_I``, which are fitted here to the
levels with a determinant of at least 3; the correlation is left out and serves as a check. ``f0`` is the Fano factor of an unconnected cell.
``f0 less recurrent`` removes the part of ``f0`` that comes from recurrent spikes, which the network equations add a second time.
``--private``: the same theory with the sources that ``private_noise.py`` measured in single cells of the network (windows of 500 ms), nothing fitted.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import ladder

SPREAD = 1 + 0.5**2 / 3  # E[w^2] / E[w]^2 of the genome's weights
COUNT = np.array([ladder.N_E, ladder.N_I])


def moments(runs: list[Path], b: int, d: int, window_ms: float):
    """Per level ``(F_E, F_I, correlation)``, averaged over runs, and the mean rates (Hz)."""
    out, rates = [], []
    for path in runs:
        z = np.load(path)
        w = int(round(window_ms / json.loads(str(z["meta"]))["bin_ms"]))
        c = z["counts"]
        n = c.shape[2] // w
        x = c[:, :, : n * w].reshape(c.shape[0], 2, n, w).sum(3).astype(float)
        m = x.mean((0, 2))
        rows = []
        for lev in range(d + 1):
            y = np.stack([ladder.contrasts(x[:, k], b, d, lev) for k in range(2)])
            C = np.mean([np.cov(y[:, j]) for j in range(y.shape[1])], 0)
            rows.append((C[0, 0] / m[0], C[1, 1] / m[1], C[0, 1] / np.sqrt(C[0, 0] * C[1, 1])))
        out.append(rows)
        rates.append(m / (COUNT * window_ms * 1e-3))
    return np.mean(out, 0), np.mean(rates, 0)


def theory(design: dict, ratio: float, shuffled: bool, window_ms: float) -> np.ndarray:
    """The same three numbers from the linear theory; ``design``: ``ladder.at_point``. ``F_E`` is ``ladder.predicted``."""
    a, r = design["args"], np.array(design["rates"])
    f = np.linspace(0, 0.25, 20001)  # 1/ms
    s = 2j * np.pi * f
    tau = ladder.C_M / (ladder.G_L + np.array([design["Ge_E"] + a["gi_e"], design["Ge_I"] + a["gi_i"]]))
    H = 1 / ((1 + s[:, None] * ladder.TAU_SYN) * (1 + s[:, None] * tau))
    w = 2 * window_ms * np.sinc(f * window_ms) ** 2
    source = np.array(design["f0"]) * r / COUNT
    out = []
    for lev in range(a["d"] + 1):
        M = np.linalg.inv(np.eye(2) - H[:, :, None] * ladder.level_lambda(design, ratio, lev, s, shuffled))
        C = np.einsum("fik,k,fjk->fij", M, source, M.conj()).real
        V = np.trapezoid(C * w[:, None, None], f, axis=0) + np.diag(source) * (1 - np.trapezoid(w, f))
        out.append((*(np.diag(V) * COUNT / r), V[0, 1] / np.sqrt(V[0, 0] * V[1, 1])))
    return np.array(out)


def less_recurrent(design: dict, cells: dict, row: dict, k) -> tuple[float, float]:
    """``f0`` without the variance that Poisson recurrent spikes add: ``(slope * share)^2 * spread * r_i / (K r_j)`` per input."""
    ratio = design["args"]["re"] / design["args"]["ri"]
    e, i = cells["E"], cells["I"]
    sub_e = ((k[0] * e["inhibition"]) ** 2 * ratio / row["k_IE"] + (k[0] * e["recurrent"] * row["recurrent_share_E"]) ** 2 / sum(row["k_EE"])) * SPREAD
    sub_i = ((k[1] * i["inhibition"]) ** 2 / row["k_II"] + (k[1] * i["recurrent"] * row["recurrent_share_I"]) ** 2 / ratio / sum(row["k_EI_from_E"])) * SPREAD
    return e["f0"] - sub_e, i["f0"] - sub_i


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("design", type=Path)
    ap.add_argument("cells", type=Path)
    ap.add_argument("in_network", type=Path)
    ap.add_argument("runs", type=Path)
    ap.add_argument("--windows-ms", type=float, nargs="+", default=[100.0, 200.0, 500.0])
    ap.add_argument("--private", nargs=2, metavar=("FILE", "DESIGN"), help="output of private_noise.py, and A or B")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    private = {v["genome"]: (v["f_E"], v["f_I"]) for v in json.loads(Path(a.private[0]).read_text())[a.private[1]]} if a.private else {}
    design, cells = json.loads(a.design.read_text()), json.loads(a.cells.read_text())
    out = {"f0": [cells["E"]["f0"], cells["I"]["f0"]], "genomes": {}}
    for path in sorted(a.in_network.glob("*.json")):
        name, k = path.stem, json.loads(path.read_text())["ratio"]
        ratio, shuffled = float(name.split("_")[1][1:]), "shuffled" in name
        row = next(r for r in design["rows"] if r["ratio_over_r_star"] == ratio)
        use = ladder.dets(ladder.at_point(design, cells, None, k), ratio, shuffled) >= 3
        res = {"f0_less_recurrent": less_recurrent(design, cells, row, k), "windows": {}}
        for T in a.windows_ms:
            S, rates = moments(sorted(a.runs.glob(f"{name}_s?.npz")), design["args"]["b"], design["args"]["d"], T)
            pt = ladder.at_point(design, cells, rates, k)
            parts = [theory({**pt, "f0": f}, ratio, shuffled, T) for f in ((1.0, 1e-12), (1e-12, 1.0))]
            A = np.concatenate([np.stack([p[use, c] / S[use, c] for p in parts], 1) for c in (0, 1)])
            f = np.linalg.lstsq(A, np.ones(len(A)), rcond=None)[0]
            P0, P = theory(pt, ratio, shuffled, T), theory({**pt, "f0": tuple(np.maximum(f, 1e-12))}, ratio, shuffled, T)
            res["windows"][f"{T:g}"] = {
                "measured": S.tolist(), "with_f0": P0.tolist(), "f_E": float(f[0]), "f_I": float(f[1]),
                "with_f0_over_measured": np.exp(np.log(P0[use, :2] / S[use, :2]).mean(0)).tolist(),
                "with_f0_largest_corr_error": float(abs(P0[use, 2] - S[use, 2]).max()),
                "fit_rms_ln": float(np.sqrt((np.log(P[use, :2] / S[use, :2]) ** 2).mean()))}
            v = res["windows"][f"{T:g}"]
            print(f"{name:22s} {T:5g} ms: with f0, predicted over measured F_E {v['with_f0_over_measured'][0]:.2f}, F_I {v['with_f0_over_measured'][1]:.2f}, "
                  f"largest error of the correlation {v['with_f0_largest_corr_error']:.2f}; needs f_E {f[0]:.2f}, f_I {f[1]:.2f}", flush=True)
            if T == 500 and name in private:
                f_new, f_old = private[name], pt["f0"]
                v["with_private_noise_over_measured"] = {}
                for label, f in (("f_E and f_I", f_new), ("f_E alone", (f_new[0], f_old[1])), ("f_I alone", (f_old[0], f_new[1]))):
                    Q = theory({**pt, "f0": f}, ratio, shuffled, T)
                    v["with_private_noise_over_measured"][label] = q = np.exp(np.log(Q[use, :2] / S[use, :2]).mean(0)).tolist()
                    print(f"{'':22s} {label} from single cells in the network: predicted over measured F_E {q[0]:.2f}, F_I {q[1]:.2f}")
        print(f"{'':22s} f0 {np.round(out['f0'], 2)}, less recurrent spikes {np.round(res['f0_less_recurrent'], 2)}")
        out["genomes"][name] = res
    a.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
