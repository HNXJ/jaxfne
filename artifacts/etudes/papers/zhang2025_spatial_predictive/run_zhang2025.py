"""Zhang et al. 2025 lane model: AdEx sheet, mechanisms M0-M4, calcium proxy, PREREG_P3_v2 scoring.

Usage:
  python run_zhang2025.py smoke            # small N, 1 mouse, timing and rate check
  python run_zhang2025.py calibrate        # seeds 0-2, rate-range targets only
  python run_zhang2025.py score            # seeds 100-107, writes RESULT_P3 json

Model (lane-local AdEx; the jaxfne ephaptic kernel is used for M3/M4):
  C dv/dt = -gL(v-EL) + gL*DT*exp((v-VT)/DT) - w + Isyn + Iext + Ieph - gH*H
  tau_w dw/dt = a(v-EL) - w ; spike at Vpeak: v<-Vr, w+=b
  Isyn: exponential synapses (tau_s), M1 adds short-term depression on E presynaptics.
  Ieph = C * alpha * M(v - EL)   [pA]  (jaxfne.hdp_rules_ephaptic.ephaptic_field)
  H: dH/dt = -H/tau_H + Hinc*spike  (M2, M4)
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy import stats

REPO = Path(__file__).resolve().parents[4]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
import jaxfne  # noqa: E402

assert "site-packages" not in jaxfne.__file__, "jaxfne must import from repo root"
from jaxfne.hdp_rules_ephaptic import ephaptic_field, ephaptic_kernel, ephaptic_rule_params  # noqa: E402

LANE = Path(__file__).resolve().parent
BLOCK_MS = 10.0
STEPS_PER_BLOCK = 40  # DT = 0.25 ms
DT = 0.25
MICRO_BLOCKS = 84  # 840 ms micro-slot (VR landmark = 2 micro-slots)


@dataclass(frozen=True)
class Params:
    n_e: int = 320
    n_i: int = 80
    k_in: int = 30
    w_e: float = 40.0  # pA jump per E spike
    w_i: float = 80.0  # pA jump per I spike
    tau_s: float = 5.0  # ms
    g_ff: float = 900.0  # pA on pattern neurons (rheobase ~600 pA)
    ff_frac: float = 0.25
    sigma_n: float = 40.0  # pA OU noise
    tau_n: float = 10.0
    u_dep: float = 0.2  # M1 depression fraction per spike
    tau_rec: float = 800.0  # ms
    alpha: float = 0.0  # 1/ms, M3
    sigma_eph: float = 0.05  # kernel sigma (sheet units)
    cutoff_eph: float = 0.15
    g_h: float = 0.0  # pA per unit H, M2
    h_inc: float = 0.002
    tau_h: float = 2000.0  # ms
    gain_scale: float = 1.0  # anesthesia uses 0.5


MECH = {
    "M0": dict(dep=False, h=False, eph=False),
    "M1": dict(dep=True, h=False, eph=False),
    "M2": dict(dep=False, h=True, eph=False),
    "M3": dict(dep=False, h=False, eph=True),
    "M4": dict(dep=False, h=True, eph=True),
}

# AdEx constants (regular-spiking E; fast-spiking-like I), declared not fitted
E_C, E_GL, E_EL, E_VT, E_DT, E_TW, E_A, E_B, E_VR, E_VPEAK = 281.0, 30.0, -70.6, -50.4, 2.0, 144.0, 4.0, 80.5, -70.6, 20.0
I_C, I_GL, I_EL, I_VT, I_DT, I_TW, I_A, I_B, I_VR, I_VPEAK = 281.0, 30.0, -70.6, -50.4, 2.0, 50.0, 0.0, 0.0, -70.6, 20.0


def build_network(p: Params, seed: int, n_override: tuple[int, int] | None = None):
    rng = np.random.default_rng(seed)
    n_e, n_i = n_override if n_override else (p.n_e, p.n_i)
    n = n_e + n_i
    is_e = np.arange(n) < n_e
    pre = rng.integers(0, n, size=(n, p.k_in)).astype(np.int32)
    w = np.where(is_e[pre], p.w_e, -p.w_i).astype(np.float32)
    pos = rng.random((n, 2))
    kern = ephaptic_kernel(pos, sigma=p.sigma_eph, cutoff=p.cutoff_eph, normalize="row")
    eph_params = ephaptic_rule_params(kern, alpha=max(p.alpha, 1e-12), v_rest=E_EL)
    cols = {
        "C": np.where(is_e, E_C, I_C), "gL": np.where(is_e, E_GL, I_GL), "EL": np.where(is_e, E_EL, I_EL),
        "VT": np.where(is_e, E_VT, I_VT), "DT": np.where(is_e, E_DT, I_DT), "tw": np.where(is_e, E_TW, I_TW),
        "a": np.where(is_e, E_A, I_A), "b": np.where(is_e, E_B, I_B), "Vr": np.where(is_e, E_VR, I_VR),
        "Vpk": np.where(is_e, E_VPEAK, I_VPEAK),
    }
    cols = {k: jnp.asarray(v, jnp.float32) for k, v in cols.items()}
    return dict(n=n, n_e=n_e, is_e=jnp.asarray(is_e), pre=jnp.asarray(pre), w=jnp.asarray(w),
                cols=cols, eph=eph_params, rng=rng)


def make_pattern_bank(net, p: Params, names: list[str], seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed + 991)
    n = net["n"]
    bank = {}
    for nm in names:
        if nm == "g":
            bank[nm] = np.zeros(n, np.float32)
        else:
            bank[nm] = (rng.random(n) < p.ff_frac).astype(np.float32) * p.g_ff * p.gain_scale
    return bank


def _make_sim(mech: dict):
    @jax.jit
    def run(state, blocks_pat, block_pat_idx, bank, net_arrays, p_arr, key):
        pre, w, is_e, cols, eph = net_arrays
        alpha, g_h, dep_u, tau_rec, tau_s, tau_n, sigma_n, h_inc, tau_h = p_arr

        def step(carry, _):
            v, wad, isyn, x, H, nz, key, cnt, drive = carry
            key, sub = jax.random.split(key)
            # synaptic current from presynaptic spikes already in state
            ieph = jnp.where(mech["eph"], cols["C"] * ephaptic_field(v, src=eph["src"], dst=eph["dst"],
                                                                    weight=eph["weight"], alpha=alpha, v_rest=E_EL), 0.0)
            ih = jnp.where(mech["h"], -g_h * H, 0.0)
            nz = nz + DT * (-nz / tau_n) + sigma_n * jnp.sqrt(2.0 * DT / tau_n) * jax.random.normal(sub, nz.shape)
            I = isyn + drive + nz + ieph + ih
            dv = (-cols["gL"] * (v - cols["EL"]) + cols["gL"] * cols["DT"] * jnp.exp((v - cols["VT"]) / cols["DT"]) - wad + I) / cols["C"]
            v2 = v + DT * dv
            dw = (cols["a"] * (v - cols["EL"]) - wad) / cols["tw"]
            wad2 = wad + DT * dw
            spk = v2 >= cols["Vpk"]
            v2 = jnp.where(spk, cols["Vr"], v2)
            wad2 = jnp.where(spk, wad2 + cols["b"], wad2)
            s = spk.astype(jnp.float32)
            # synaptic input from spikes (delivered to targets, decays with tau_s)
            eff = w * jnp.where(mech["dep"] & is_e[pre], x[pre], 1.0)
            jump = jnp.sum(eff * s[pre], axis=1)
            isyn2 = isyn * jnp.exp(-DT / tau_s) + jump
            x2 = jnp.where(mech["dep"], x + DT * (1.0 - x) / tau_rec - dep_u * s * x, x)
            x2 = jnp.clip(x2, 0.0, 1.0)
            H2 = H * jnp.exp(-DT / tau_h) + h_inc * s
            return (v2, wad2, isyn2, x2, H2, nz, key, cnt + s, drive), None

        def block(carry, idx):
            drive = bank[idx]
            carry = carry[:8] + (drive,)
            carry, _ = jax.lax.scan(step, carry, None, length=STEPS_PER_BLOCK)
            v, wad, isyn, x, H, nz, key, cnt, _ = carry
            out = cnt
            carry = (v, wad, isyn, x, H, nz, key, jnp.zeros_like(cnt), drive)
            return carry, out

        init = (state["v"], state["w"], state["isyn"], state["x"], state["H"], state["nz"], key,
                jnp.zeros_like(state["v"]), jnp.zeros_like(state["v"]))
        carry, counts = jax.lax.scan(block, init, block_pat_idx)
        v, wad, isyn, x, H, nz, key, _, _ = carry
        new_state = dict(v=v, w=wad, isyn=isyn, x=x, H=H, nz=nz)
        return new_state, counts, key

    return run


def init_state(net, p: Params):
    n = net["n"]
    return dict(v=jnp.full((n,), E_EL, jnp.float32), w=jnp.zeros((n,), jnp.float32),
                isyn=jnp.zeros((n,), jnp.float32), x=jnp.ones((n,), jnp.float32),
                H=jnp.zeros((n,), jnp.float32), nz=jnp.zeros((n,), jnp.float32))


def expand_trial(bank_names: list[str], slots: list[tuple[str, int]]):
    """slots: list of (pattern name, n_blocks). Returns (bank index array over blocks, names)."""
    idx = []
    for nm, nb in slots:
        idx.extend([bank_names.index(nm)] * nb)
    return np.asarray(idx, np.int32)


def vr_trial(seq: str) -> list[tuple[str, int]]:
    """seq: string of micro-slot pattern letters; C='cc' etc expressed directly by letters.
    Letters: a,b,c,d,n (patterns), x (gray). Each letter = one micro-slot."""
    return [(ch, MICRO_BLOCKS) for ch in seq]


def run_session(sim, state, net, p: Params, mech: dict, bank: dict, names: list[str], trials: list[list[tuple[str, int]]], key):
    idx = np.concatenate([expand_trial(names, t) for t in trials])
    bank_arr = jnp.asarray(np.stack([bank[nm] for nm in names]), jnp.float32)
    net_arrays = (net["pre"], net["w"], net["is_e"], net["cols"], net["eph"])
    p_arr = (jnp.float32(p.alpha), jnp.float32(p.g_h), jnp.float32(p.u_dep), jnp.float32(p.tau_rec),
             jnp.float32(p.tau_s), jnp.float32(p.tau_n), jnp.float32(p.sigma_n), jnp.float32(p.h_inc), jnp.float32(p.tau_h))
    new_state, counts, key = sim(state, bank_arr, jnp.asarray(idx), bank_arr, net_arrays, p_arr, key)
    counts = np.asarray(counts)  # (n_blocks, N) spike counts per 10 ms block
    return new_state, counts, key


def rates_hz(counts: np.ndarray) -> np.ndarray:
    return counts / (BLOCK_MS / 1000.0)


if __name__ == "__main__":
    print("module import ok; use smoke/calibrate/score (implemented in run_scoring.py)")
