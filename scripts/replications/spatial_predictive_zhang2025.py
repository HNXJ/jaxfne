"""Minimal model of the spatial-vs-temporal mismatch test (Zhang et al., bioRxiv 2025, doi:10.1101/2025.09.17.676794).

The paper reports experiments only; it publishes no computational model or parameters.
This is a minimal model built to the paper's paradigm, not a copy of a published model:

- 2D LIF sheet (20 x 20), input = fixed sparse patterns A, B, C, D (trained) and N (novel).
- Ephaptic coupling: jaxfne.hdp_rules_ephaptic.ephaptic_kernel / ephaptic_field.
- H state: slow spike-driven adaptation (tau_H = 2 s) subtracted from drive; it accumulates
  for trained patterns, so trained input is suppressed and novel input is not.

Training: ABCD x 40 trials. Test (interleaved, 15 reps each):
  std  ABCD  (trained C in slot 3)
  nov  ABND  (novel N in slot 3)      -> spatial prediction: mismatch
  ctl  ABDD  (trained D in slot 3)    -> temporal/trained control: no mismatch
Metric: population rate in the second half of slot 3, mismatch = rate(nov or ctl) / rate(std) - 1.

Ablations: alpha = 0 (no ephaptic), gH = 0 (no H state).
Run:  python scripts/replications/spatial_predictive_zhang2025.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
import jaxfne  # noqa: E402

assert "site-packages" not in jaxfne.__file__, "jaxfne must import from repo root"
from jaxfne.hdp_rules_ephaptic import (  # noqa: E402
    ephaptic_field,
    ephaptic_kernel,
    ephaptic_rule_params,
)

SIDE = 20
N = SIDE * SIDE
DT = 0.5  # ms
TAU_M = 20.0  # ms
V_REST = -65.0  # mV
V_TH = -50.0  # mV
V_RESET = -65.0  # mV
TAU_H = 2000.0  # ms, slow H state
DECAY_H = float(np.exp(-DT / TAU_H))
H_INC = 0.001  # H jump per spike
SLOT = 200  # steps per stimulus (100 ms)
ACTIVE_FRAC = 0.25
GAIN = 1.6  # mV/ms drive on active pattern neurons
NOISE = 0.25  # mV/ms, per-step Gaussian std
ALPHA = 0.02  # 1/ms, ephaptic strength (full model)
GH = 5.0  # H-to-drive coupling (full model)
N_TRAIN = 40
N_REPS = 15
TEST_TYPES = ("ABCD", "ABND", "ABDD")  # std, nov, ctl
TEST_NAMES = ("std", "nov", "ctl")
OUT = REPO / "artifacts" / "runs" / "replications" / "zhang2025_spatial_predictive"


def build_positions() -> np.ndarray:
    xx, yy = np.meshgrid(np.arange(SIDE, dtype=np.float64), np.arange(SIDE, dtype=np.float64))
    return np.stack([xx.ravel(), yy.ravel()], axis=1)


def build_patterns(seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {k: (rng.random(N) < ACTIVE_FRAC).astype(np.float32) for k in "ABCDN"}


def trial_drive(pats: dict[str, np.ndarray], types: str) -> np.ndarray:
    return np.concatenate([np.repeat(pats[c][None, :], SLOT, axis=0) for c in types], axis=0) * GAIN


@jax.jit
def _simulate(drive, noise, alpha, gh, src, dst, weight):
    def step(carry, x):
        v, h = carry
        d, n = x
        phi = ephaptic_field(v, src=src, dst=dst, weight=weight, alpha=alpha, v_rest=V_REST)
        v = v + DT * (-(v - V_REST) / TAU_M + d + n + phi - gh * h)
        s = (v >= V_TH).astype(jnp.float32)
        v = jnp.where(s > 0, V_RESET, v)
        h = h * DECAY_H + H_INC * s
        return (v, h), s

    init = (jnp.full((N,), V_REST, jnp.float32), jnp.zeros((N,), jnp.float32))
    _, spikes = jax.lax.scan(step, init, (drive, noise))
    return spikes


def run_condition(alpha: float, gh: float, kernel, pats, seed: int = 1) -> dict:
    types = ["ABCD"] * N_TRAIN + [t for _ in range(N_REPS) for t in TEST_TYPES]
    drive = np.concatenate([trial_drive(pats, t) for t in types], axis=0)
    noise = jax.random.normal(jax.random.PRNGKey(seed), drive.shape, jnp.float32) * NOISE
    p = ephaptic_rule_params(kernel, alpha=alpha, v_rest=V_REST)
    spikes = _simulate(
        jnp.asarray(drive, jnp.float32),
        noise,
        p["alpha"],
        jnp.float32(gh),
        p["src"],
        p["dst"],
        p["weight"],
    )
    spk = np.asarray(spikes).reshape(len(types), 4, SLOT, N)
    rate = spk[:, :, SLOT // 2 :, :].sum(axis=(2, 3)) / (N * (SLOT // 2) * DT / 1000.0)
    test = rate[N_TRAIN:].reshape(N_REPS, len(TEST_TYPES), 4)
    slot3 = {name: test[:, i, 2] for i, name in enumerate(TEST_NAMES)}
    std_mean = float(slot3["std"].mean())
    out = {
        "alpha": alpha,
        "gH": gh,
        "slot3_hz": {k: {"mean": float(v.mean()), "sem": float(v.std(ddof=1) / np.sqrt(len(v)))} for k, v in slot3.items()},
        "mismatch_nov_vs_std": float(slot3["nov"].mean() / std_mean - 1.0),
        "mismatch_ctl_vs_std": float(slot3["ctl"].mean() / std_mean - 1.0),
        "train_last5_hz_per_slot": rate[N_TRAIN - 5 : N_TRAIN].mean(axis=0).round(3).tolist(),
        "mean_rate_hz_all": float(spk.sum() / (N * spk.shape[0] * 4 * SLOT * DT / 1000.0)),
    }
    return out


def main() -> None:
    pos = build_positions()
    kernel = ephaptic_kernel(pos, sigma=1.5, cutoff=3.5)
    pats = build_patterns()
    conditions = {
        "full": (ALPHA, GH),
        "no_ephaptic": (0.0, GH),
        "no_H": (ALPHA, 0.0),
        "neither": (0.0, 0.0),
    }
    results = {}
    timings = {}
    for name, (a, g) in conditions.items():
        t0 = time.perf_counter()
        results[name] = run_condition(a, g, kernel, pats)
        timings[name] = round(time.perf_counter() - t0, 2)
        r = results[name]
        print(
            f"{name:12s} nov-vs-std {r['mismatch_nov_vs_std']:+.3f}  "
            f"ctl-vs-std {r['mismatch_ctl_vs_std']:+.3f}  "
            f"std {r['slot3_hz']['std']['mean']:.2f} Hz  time {timings[name]}s"
        )
    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": "minimal LIF sheet, jaxfne ephaptic_field + H state; paper has no published model",
        "n_neurons": N,
        "dt_ms": DT,
        "params": {k: globals()[k] for k in ("TAU_M", "V_TH", "V_RESET", "TAU_H", "H_INC", "SLOT", "ACTIVE_FRAC", "GAIN", "NOISE", "N_TRAIN", "N_REPS")},
        "results": results,
        "wall_s": timings,
    }
    (OUT / "results.json").write_text(json.dumps(payload, indent=2))
    print(f"wrote {OUT / 'results.json'}")


if __name__ == "__main__":
    main()
