"""Generate deterministic Izhikevich E/I benchmark inputs (seed 0) for JAX & CUDA."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

NS_DEFAULT = (100, 500, 1000, 3000, 10000)


def generate_inputs(n: int, out_dir: Path) -> Path:
    """Generate W, (a, b, c, d), I_ext, (v0, u0) for circuit size ``n``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"inputs_N{n}_seed0.npz"
    bin_dir = out_dir / f"N{n}"
    bin_dir.mkdir(parents=True, exist_ok=True)

    ne = int(0.8 * n)
    ni = n - ne
    rng = np.random.default_rng(0)

    # Izhikevich 2003 parameter heterogeneity (seed 0)
    re = rng.random(ne)
    a_e = np.full(ne, 0.02, dtype=np.float64)
    b_e = np.full(ne, 0.20, dtype=np.float64)
    c_e = -65.0 + 15.0 * (re ** 2)
    d_e = 8.0 - 6.0 * (re ** 2)

    ri = rng.random(ni)
    a_i = 0.02 + 0.08 * ri
    b_i = 0.25 - 0.05 * ri
    c_i = np.full(ni, -65.0, dtype=np.float64)
    d_i = np.full(ni, 2.0, dtype=np.float64)

    a = np.concatenate([a_e, a_i]).astype(np.float64)
    b = np.concatenate([b_e, b_i]).astype(np.float64)
    c = np.concatenate([c_e, c_i]).astype(np.float64)
    d = np.concatenate([d_e, d_i]).astype(np.float64)

    i_ext = np.empty(n, dtype=np.float64)
    i_ext[:ne] = 10.0
    i_ext[ne:] = 4.0

    v0 = np.full(n, -65.0, dtype=np.float64)
    u0 = b * v0

    # Bernoulli p = 0.1 dense connectivity, chunked to bound peak host RAM
    p = 0.1
    w_e = 0.5 / np.sqrt(p * n)
    w_i = -1.0 / np.sqrt(p * n)
    w = np.zeros((n, n), dtype=np.float64)
    chunk = min(1000, n)
    for row0 in range(0, n, chunk):
        row1 = min(n, row0 + chunk)
        mask = rng.random((row1 - row0, n)) < p
        w[row0:row1, :ne] = np.where(mask[:, :ne], w_e, 0.0)
        w[row0:row1, ne:] = np.where(mask[:, ne:], w_i, 0.0)

    np.savez(
        npz_path,
        W=w,
        a=a,
        b=b,
        c=c,
        d=d,
        I_ext=i_ext,
        v0=v0,
        u0=u0,
    )

    # Raw binary files for zero-overhead C++/CUDA loading:
    # W_T[j, i] = W[i, j] so postsynaptic thread i reads coalesced W_T[j * N + i].
    w_t_f64 = np.ascontiguousarray(w.T, dtype=np.float64)
    w_t_f32 = np.ascontiguousarray(w.T, dtype=np.float32)
    w_t_f64.tofile(bin_dir / "W_T_f64.bin")
    w_t_f32.tofile(bin_dir / "W_T_f32.bin")

    # Pack 7 vector arrays (a, b, c, d, I_ext, v0, u0) contiguously
    vecs_f64 = np.ascontiguousarray(np.stack([a, b, c, d, i_ext, v0, u0], axis=0), dtype=np.float64)
    vecs_f32 = np.ascontiguousarray(vecs_f64, dtype=np.float32)
    vecs_f64.tofile(bin_dir / "params_f64.bin")
    vecs_f32.tofile(bin_dir / "params_f32.bin")
    return npz_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/tmp/_temp_cudabench/scratch/inputs"),
        help="Directory for generated .npz and .bin inputs",
    )
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=list(NS_DEFAULT),
        help="Circuit sizes N to generate",
    )
    args = parser.parse_args()
    for n in args.sizes:
        p = generate_inputs(n, args.out_dir)
        print(f"Generated {p} ({p.stat().st_size / (1024 * 1024):.2f} MiB)")


if __name__ == "__main__":
    main()
