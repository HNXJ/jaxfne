"""Generate deterministic shared inputs for the CUDA vs JAX 1000 ms benchmark.

Writes uncompressed ``inputs_N{N}_seed0.npz`` files containing float64 arrays:
``W`` (N, N), ``a``, ``b``, ``c``, ``d``, ``I_ext``, ``v0``, ``u0`` (each (N,)).
Uncompressed ``np.savez`` is used so both ``bench_jax.py`` and ``bench_cuda.cu``
load identical arrays directly without external compression libraries.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

DEFAULT_SIZES = (100, 500, 1000, 3000, 10000)
DEFAULT_DIR = Path(__file__).resolve().parent


def build_inputs(n: int, seed: int = 0) -> dict[str, np.ndarray]:
    """Build deterministic Izhikevich E/I circuit arrays for size ``n``."""
    ne = int(round(0.8 * n))
    ni = n - ne
    if ne <= 0 or ni <= 0:
        raise ValueError(f"Expected both E and I populations to be non-empty, got N={n}")

    rng = np.random.default_rng(seed)

    # Dense Bernoulli connectivity (p = 0.1); columns are presynaptic, rows postsynaptic.
    p = 0.1
    scale = math.sqrt(p * n)
    w_e = 0.5 / scale
    w_i = -1.0 / scale

    mask = rng.random((n, n)) < p
    W = np.zeros((n, n), dtype=np.float64)
    W[:, :ne] = np.where(mask[:, :ne], w_e, 0.0)
    W[:, ne:] = np.where(mask[:, ne:], w_i, 0.0)

    # Parameter heterogeneity (Izhikevich 2003), using seed 0.
    r_e = rng.random(ne)
    r_i = rng.random(ni)

    a = np.empty(n, dtype=np.float64)
    b = np.empty(n, dtype=np.float64)
    c = np.empty(n, dtype=np.float64)
    d = np.empty(n, dtype=np.float64)
    I_ext = np.empty(n, dtype=np.float64)

    # RS (E)
    a[:ne] = 0.02
    b[:ne] = 0.20
    c[:ne] = -65.0 + 15.0 * (r_e * r_e)
    d[:ne] = 8.0 - 6.0 * (r_e * r_e)
    I_ext[:ne] = 10.0

    # FS (I / PV)
    a[ne:] = 0.02 + 0.08 * r_i
    b[ne:] = 0.25 - 0.05 * r_i
    c[ne:] = -65.0
    d[ne:] = 2.0
    I_ext[ne:] = 4.0

    v0 = np.full(n, -65.0, dtype=np.float64)
    u0 = b * v0

    return {
        "W": np.ascontiguousarray(W, dtype=np.float64),
        "a": np.ascontiguousarray(a, dtype=np.float64),
        "b": np.ascontiguousarray(b, dtype=np.float64),
        "c": np.ascontiguousarray(c, dtype=np.float64),
        "d": np.ascontiguousarray(d, dtype=np.float64),
        "I_ext": np.ascontiguousarray(I_ext, dtype=np.float64),
        "v0": np.ascontiguousarray(v0, dtype=np.float64),
        "u0": np.ascontiguousarray(u0, dtype=np.float64),
    }


def input_path(n: int, out_dir: Path = DEFAULT_DIR, seed: int = 0) -> Path:
    return out_dir / f"inputs_N{n}_seed{seed}.npz"


def generate_inputs(sizes: tuple[int, ...] = DEFAULT_SIZES, out_dir: Path = DEFAULT_DIR, seed: int = 0) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for n in sizes:
        path = input_path(n, out_dir=out_dir, seed=seed)
        if not path.exists():
            arrays = build_inputs(n, seed=seed)
            np.savez(path, **arrays)
            print(f"[make_inputs] wrote {path.name} ({path.stat().st_size / 1e6:.2f} MB)")
        else:
            print(f"[make_inputs] exists {path.name} ({path.stat().st_size / 1e6:.2f} MB)")
        paths.append(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate shared benchmark inputs.")
    parser.add_argument("--sizes", type=int, nargs="+", default=list(DEFAULT_SIZES))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args()
    generate_inputs(tuple(args.sizes), out_dir=args.out_dir, seed=args.seed)


if __name__ == "__main__":
    main()
