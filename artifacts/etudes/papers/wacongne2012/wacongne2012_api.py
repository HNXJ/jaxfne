"""Pure-JAX implementation of Wacongne, Changeux & Dehaene (2012).

Reference:
    Wacongne, C., Changeux, J.-P., & Dehaene, S. (2012). A Neuronal Model of
    Predictive Coding Accounting for the Mismatch Negativity.
    The Journal of Neuroscience, 32(11), 3665-3678. (PMC6703454)
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


# Population slice offsets (total = 1320 neurons)
N_SUB = 40
N_MEM_E = 400
N_MEM_I = 100

SLICE_I_A = slice(0, 40)
SLICE_I_B = slice(40, 80)
SLICE_D_A = slice(80, 120)
SLICE_D_B = slice(120, 160)
SLICE_INH_A = slice(160, 200)
SLICE_INH_B = slice(200, 240)
SLICE_P_A = slice(240, 280)
SLICE_P_B = slice(280, 320)
SLICE_P_ALL = slice(240, 320)
SLICE_M_A_E = slice(320, 720)
SLICE_M_A_I = slice(720, 820)
SLICE_M_B_E = slice(820, 1220)
SLICE_M_B_I = slice(1220, 1320)
N_TOTAL = 1320

MEM_E_INDICES = np.concatenate([np.arange(320, 720), np.arange(820, 1220)])
P_INDICES = np.arange(240, 320)


@dataclass(frozen=True)
class WacongneConfig:
    """Published Wacongne et al. (2012) parameters plus explicit reconstruction controls."""

    dt_ms: float = 0.5
    # Synaptic reversal potentials & conductances (Brunel & Wang 2001 convention)
    V_E: float = 40.0
    V_I: float = -80.0
    g_AMPA: float = 7.5e-3
    g_NMDA: float = 2.0e-3
    g_GABA: float = 7.5e-3
    mg_conc: float = 1e-3  # A-W0-3: published literal [Mg2+] = 10^-3
    # Receptor time constants (ms) & NMDA alpha (ms^-1)
    tau_AMPA_ms: float = 2.0
    tau_GABA_ms: float = 10.0
    tau_NMDA_rise_ms: float = 2.0
    tau_NMDA_decay_ms: float = 100.0
    alpha_NMDA: float = 0.5
    # Mean synaptic weights & connection probabilities
    w_EE: float = 1.4
    w_EI: float = 4.5
    w_IE: float = 22.0
    nmda_ampa_ratio: float = 0.2
    weight_cv: float = 0.20  # 20% Gaussian variance -> SD = 0.20 * mean (or sqrt(0.2)*mean)
    p_I_to_delta: float = 0.90
    p_P_to_Inh: float = 0.55
    p_Inh_to_delta: float = 0.55
    p_delta_to_P: float = 0.55
    p_P_to_M: float = 0.50
    w_M_to_P_init: float = 0.40
    p_M_to_P: float = 0.50
    # External Gaussian noise & tone pulse (A-W0-5: sigma=[2.5, 2.0, 2.0, 3.8] / sqrt(dt_ms))
    noise_var_I: float = 2.5
    noise_var_P: float = 2.0
    noise_var_delta: float = 2.0
    noise_var_Inh: float = 3.8
    noise_var_M: float = 0.45
    tone_amp: float = 5.0
    tone_dur_ms: float = 10.0
    # STDP & LTD parameters (M -> P)
    c_p: float = 60.0
    tau_p_ms: float = 30.0
    c_d: float = 100.0
    Th_Ca: float = 2.5
    ca_scale: float = 20.0  # A-W0-7: maps single-neuron I_NMDA (~1.1 peak) above Th_Ca=2.5
    lr_scale: float = 2.5e-4  # A-W0-4: keeps learned causal W_MP in ~[0, 1.0], non-causal ~0
    w_max: float = 1.0
    # A-W0-2: 100-group (4 E + 1 I) synfire delay-line calibration (~350-400 ms)
    w_P_to_M: float = 2.5
    w_M_chain: float = 6.5
    w_M_inh_E: float = 5.0
    w_M_inh_I: float = 22.0


def single_receptor_step(
    s_ampa: jax.Array,
    s_gaba: jax.Array,
    x_nmda: jax.Array,
    s_nmda: jax.Array,
    spk_e: jax.Array,
    spk_i: jax.Array,
    cfg: WacongneConfig,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Advance AMPA, GABA, and 2-state saturating NMDA gating variables by ``cfg.dt_ms``."""
    dt = cfg.dt_ms
    s_ampa_next = s_ampa * jnp.exp(-dt / cfg.tau_AMPA_ms) + spk_e
    s_gaba_next = s_gaba * jnp.exp(-dt / cfg.tau_GABA_ms) + spk_i
    x_nmda_next = x_nmda * jnp.exp(-dt / cfg.tau_NMDA_rise_ms) + spk_e
    # Midpoint/RK2-like update for saturating NMDA decay + rise
    x_mid = 0.5 * (x_nmda + x_nmda_next)
    k1 = -s_nmda / cfg.tau_NMDA_decay_ms + cfg.alpha_NMDA * x_nmda * (1.0 - s_nmda)
    s_mid = jnp.clip(s_nmda + 0.5 * dt * k1, 0.0, 1.0)
    k2 = -s_mid / cfg.tau_NMDA_decay_ms + cfg.alpha_NMDA * x_mid * (1.0 - s_mid)
    s_nmda_next = jnp.clip(s_nmda + dt * k2, 0.0, 1.0)
    return s_ampa_next, s_gaba_next, x_nmda_next, s_nmda_next


def izhikevich_step(
    v: jax.Array,
    u: jax.Array,
    I_syn: jax.Array,
    a: jax.Array,
    b: jax.Array,
    c: jax.Array,
    d: jax.Array,
    dt_ms: float,
    G_syn: jax.Array | float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Advance Izhikevich (2003) neuron state with semi-implicit conductance stabilization."""
    h = 0.5 * dt_ms
    denom = 1.0 + h * G_syn
    for _ in range(2):
        # Update only the non-conductance part + linearized conductance at current v
        dv_num = 0.04 * v * v + 5.0 * v + 140.0 - u + I_syn
        v = v + (h * dv_num) / denom
        # Re-evaluate I_syn? I_syn already includes G_syn*(V_rev - v0); dividing by (1 + h*G_syn)
        # is exact backward-Euler on the -G_syn*v term for the first substep.
    u = u + dt_ms * a * (b * v - u)
    spk = v >= 30.0
    v = jnp.where(spk, c, v)
    u = jnp.where(spk, u + d, u)
    return v, u, spk.astype(v.dtype)


def simulate_single_neuron(
    n_steps: int,
    I_ext: jax.Array,
    a: float = 0.02,
    b: float = 0.2,
    c: float = -65.0,
    d: float = 8.0,
    dt_ms: float = 0.5,
) -> tuple[jax.Array, jax.Array]:
    """Simulate a single Izhikevich neuron for analytical/firing-class checks."""
    def step(carry, i_t):
        v, u = carry
        v_n, u_n, spk = izhikevich_step(
            v, u, i_t, jnp.asarray(a), jnp.asarray(b), jnp.asarray(c), jnp.asarray(d), dt_ms
        )
        return (v_n, u_n), (v_n, spk)

    _, (v_tr, spk_tr) = jax.lax.scan(step, (jnp.asarray(-65.0), jnp.asarray(b * -65.0)), I_ext)
    return v_tr, spk_tr


def _sample_weights(rng: np.random.Generator, shape: tuple[int, ...], mean: float, prob: float) -> np.ndarray:
    mask = rng.random(shape) < prob
    # Gaussian with 20% variance -> std = sqrt(0.2) * mean? Paper says "variance of 20% of the mean"
    # Using std = 0.20 * mean (clamped >= 0) keeps all weights well-behaved.
    w = rng.normal(loc=mean, scale=0.20 * mean, size=shape)
    return np.where(mask, np.maximum(w, 0.0), 0.0).astype(np.float32)


def build_network(cfg: WacongneConfig, seed: int = 0) -> dict[str, Any]:
    """Construct the 1,320-neuron Wacongne (2012) network with fixed seed."""
    rng = np.random.default_rng(seed)

    # Neuron parameters (RS for E, FS for I)
    is_inh = np.zeros(N_TOTAL, dtype=bool)
    is_inh[SLICE_INH_A] = True
    is_inh[SLICE_INH_B] = True
    is_inh[SLICE_M_A_I] = True
    is_inh[SLICE_M_B_I] = True

    r2 = rng.random(N_TOTAL) ** 2
    a = np.where(is_inh, 0.06 + 0.04 * r2, 0.02).astype(np.float32)
    b = np.where(is_inh, 0.2, 0.2 + 0.04 * r2).astype(np.float32)
    c = np.where(is_inh, -65.0, -65.0 + 10.0 * r2).astype(np.float32)
    d = np.where(is_inh, 2.0, 8.0 - 2.0 * r2).astype(np.float32)

    noise_std = np.zeros(N_TOTAL, dtype=np.float32)
    noise_std[SLICE_I_A] = cfg.noise_var_I
    noise_std[SLICE_I_B] = cfg.noise_var_I
    noise_std[SLICE_D_A] = cfg.noise_var_delta
    noise_std[SLICE_D_B] = cfg.noise_var_delta
    noise_std[SLICE_P_A] = cfg.noise_var_P
    noise_std[SLICE_P_B] = cfg.noise_var_P
    noise_std[SLICE_INH_A] = cfg.noise_var_Inh
    noise_std[SLICE_INH_B] = cfg.noise_var_Inh
    noise_std[SLICE_M_A_E] = cfg.noise_var_M
    noise_std[SLICE_M_B_E] = cfg.noise_var_M
    noise_std[SLICE_M_A_I] = cfg.noise_var_M
    noise_std[SLICE_M_B_I] = cfg.noise_var_M

    W_AMPA = np.zeros((N_TOTAL, N_TOTAL), dtype=np.float32)
    W_GABA = np.zeros((N_TOTAL, N_TOTAL), dtype=np.float32)

    for s_I, s_D, s_Inh, s_P, s_ME, s_MI in (
        (SLICE_I_A, SLICE_D_A, SLICE_INH_A, SLICE_P_A, SLICE_M_A_E, SLICE_M_A_I),
        (SLICE_I_B, SLICE_D_B, SLICE_INH_B, SLICE_P_B, SLICE_M_B_E, SLICE_M_B_I),
    ):
        W_AMPA[s_I, s_D] = _sample_weights(rng, (N_SUB, N_SUB), cfg.w_EE, cfg.p_I_to_delta)
        W_AMPA[s_P, s_Inh] = _sample_weights(rng, (N_SUB, N_SUB), cfg.w_EI, cfg.p_P_to_Inh)
        W_GABA[s_Inh, s_D] = _sample_weights(rng, (N_SUB, N_SUB), cfg.w_IE, cfg.p_Inh_to_delta)
        W_AMPA[s_D, s_P] = _sample_weights(rng, (N_SUB, N_SUB), cfg.w_EE, cfg.p_delta_to_P)
        # P -> early delay-line groups 0..2 (neurons 0..11)
        W_AMPA[s_P, s_ME.start : s_ME.start + 12] = _sample_weights(
            rng, (N_SUB, 12), cfg.w_P_to_M, cfg.p_P_to_M
        )
        # 100-group (4 E + 1 I) synfire delay line (~3.5-4 ms/group -> ~350-400 ms span)
        # plus local E->I->E feedback to enforce 1-2 spike pulse and Weber-law jitter
        for g in range(N_MEM_I):
            e_lo = s_ME.start + 4 * g
            e_hi = e_lo + 4
            if g + 1 < N_MEM_I:
                n_lo = s_ME.start + 4 * (g + 1)
                n_hi = n_lo + 4
                W_AMPA[e_lo:e_hi, n_lo:n_hi] = cfg.w_M_chain * (0.85 + 0.30 * rng.random((4, 4)))
            g_inh = s_MI.start + g
            W_AMPA[e_lo:e_hi, g_inh] = cfg.w_M_inh_E
            inh_lo = s_ME.start + max(0, 4 * g - 4)
            W_GABA[g_inh, inh_lo:e_hi] = cfg.w_M_inh_I

    # Plastic M_E -> P synapses (all-to-all across A and B, p=0.5, w=0.4)
    M_P_mask = np.zeros((N_TOTAL, N_TOTAL), dtype=bool)
    w_mp = _sample_weights(rng, (2 * N_MEM_E, 2 * N_SUB), cfg.w_M_to_P_init, cfg.p_M_to_P)
    W_AMPA[np.ix_(MEM_E_INDICES, P_INDICES)] = w_mp
    M_P_mask[np.ix_(MEM_E_INDICES, P_INDICES)] = w_mp > 0.0

    W_NMDA = (cfg.nmda_ampa_ratio * W_AMPA).astype(np.float32)
    # Keep internal delay-line chain and P->M trigger AMPA-only so waves fire 1 spike/neuron without reverberation
    for s_P, s_ME in ((SLICE_P_A, SLICE_M_A_E), (SLICE_P_B, SLICE_M_B_E)):
        W_NMDA[s_ME, s_ME] = 0.0
        W_NMDA[s_P, s_ME] = 0.0

    return {
        "a": jnp.asarray(a),
        "b": jnp.asarray(b),
        "c": jnp.asarray(c),
        "d": jnp.asarray(d),
        "is_inh": jnp.asarray(is_inh),
        "noise_std": jnp.asarray(noise_std),
        "W_AMPA": jnp.asarray(W_AMPA),
        "W_NMDA": jnp.asarray(W_NMDA),
        "W_GABA": jnp.asarray(W_GABA),
        "M_P_mask": jnp.asarray(M_P_mask[np.ix_(MEM_E_INDICES, P_INDICES)]),
    }


def make_tone_schedule(
    n_steps: int,
    dt_ms: float,
    events: list[tuple[float, str]],
    tone_amp: float = 1.9,
    tone_dur_ms: float = 10.0,
) -> jnp.ndarray:
    """Create ``(n_steps, 2)`` input drive array for columns ``(A, B)``."""
    sched = np.zeros((n_steps, 2), dtype=np.float32)
    dur_steps = max(1, int(round(tone_dur_ms / dt_ms)))
    for onset_ms, tone in events:
        k0 = int(round(onset_ms / dt_ms))
        k1 = min(n_steps, k0 + dur_steps)
        col = 0 if tone == "A" else 1
        if 0 <= k0 < n_steps:
            sched[k0:k1, col] = tone_amp
    return jnp.asarray(sched)


_MEM_IDX_JNP = jnp.asarray(MEM_E_INDICES)
_P_IDX_JNP = jnp.asarray(P_INDICES)


@functools.partial(jax.jit, static_argnames=("cfg", "plasticity_on", "record_delay_line"))
def _simulate_scan(
    tone_schedule: jax.Array,
    keys: jax.Array,
    a: jax.Array,
    b: jax.Array,
    c: jax.Array,
    d: jax.Array,
    is_inh: jax.Array,
    noise_scale: jax.Array,
    W_AMPA_fixed: jax.Array,
    W_NMDA_fixed: jax.Array,
    W_GABA: jax.Array,
    W_MP0: jax.Array,
    M_P_mask: jax.Array,
    nmda_sc: jax.Array,
    cfg: WacongneConfig,
    plasticity_on: bool,
    record_delay_line: bool,
) -> tuple[jax.Array, tuple[jax.Array, ...]]:
    dt = cfg.dt_ms
    prec = jax.lax.Precision.HIGHEST
    decay_stdp = jnp.exp(-dt / cfg.tau_p_ms)

    v0 = jnp.full((N_TOTAL,), -65.0, dtype=jnp.float32)
    u0 = b * v0
    z0 = jnp.zeros((N_TOTAL,), dtype=jnp.float32)
    pre_tr0 = jnp.zeros((2 * N_MEM_E,), dtype=jnp.float32)
    post_tr0 = jnp.zeros((2 * N_SUB,), dtype=jnp.float32)

    def step(carry, inp):
        v, u, s_ampa, s_gaba, x_nmda, s_nmda, W_MP, pre_tr, post_tr = carry
        tone_t, k_t = inp

        g_ampa = jnp.matmul(s_ampa, W_AMPA_fixed, precision=prec).at[SLICE_P_ALL].add(
            jnp.matmul(s_ampa[_MEM_IDX_JNP], W_MP, precision=prec)
        )
        g_nmda = jnp.matmul(s_nmda, W_NMDA_fixed, precision=prec).at[SLICE_P_ALL].add(
            jnp.matmul(cfg.nmda_ampa_ratio * s_nmda[_MEM_IDX_JNP], W_MP, precision=prec)
        )
        g_gaba = jnp.matmul(s_gaba, W_GABA, precision=prec)

        g_ampa_eff = cfg.g_AMPA * g_ampa
        mg_block = 1.0 / (1.0 + cfg.mg_conc * jnp.exp(-0.062 * v / 3.57))
        g_nmda_eff = nmda_sc * cfg.g_NMDA * mg_block * g_nmda
        g_gaba_eff = cfg.g_GABA * g_gaba

        I_AMPA = g_ampa_eff * (cfg.V_E - v)
        I_NMDA = g_nmda_eff * (cfg.V_E - v)
        I_GABA = g_gaba_eff * (cfg.V_I - v)
        G_syn = g_ampa_eff + g_nmda_eff + g_gaba_eff

        noise = jax.random.normal(k_t, (N_TOTAL,), dtype=jnp.float32) * noise_scale
        I_tone = jnp.zeros((N_TOTAL,), dtype=jnp.float32)
        I_tone = I_tone.at[SLICE_I_A].set(tone_t[0])
        I_tone = I_tone.at[SLICE_I_B].set(tone_t[1])

        I_syn = I_AMPA + I_NMDA + I_GABA + noise + I_tone
        v_n, u_n, spk = izhikevich_step(v, u, I_syn, a, b, c, d, dt, G_syn=G_syn)

        spk_e = jnp.where(is_inh, 0.0, spk)
        spk_i = jnp.where(is_inh, spk, 0.0)
        s_ampa_n, s_gaba_n, x_nmda_n, s_nmda_n = single_receptor_step(
            s_ampa, s_gaba, x_nmda, s_nmda, spk_e, spk_i, cfg
        )

        if plasticity_on:
            spk_m = spk[_MEM_IDX_JNP]
            spk_p = spk[_P_IDX_JNP]
            pre_tr_n = jnp.where(spk_m > 0.0, 1.0, pre_tr * decay_stdp)
            post_tr_n = jnp.where(spk_p > 0.0, 1.0, post_tr * decay_stdp)
            I_ca = cfg.ca_scale * I_NMDA[_P_IDX_JNP]
            drive_ca = cfg.c_p * (I_ca - cfg.Th_Ca)
            dw_post = jnp.outer(pre_tr_n, drive_ca * spk_p)
            dw_pre = jnp.outer(spk_m, -jnp.maximum(drive_ca, 0.0) * post_tr_n - cfg.c_d)
            dw = cfg.lr_scale * (dw_post + dw_pre) * M_P_mask
            W_MP_n = jnp.clip(W_MP + dw, 0.0, cfg.w_max)
        else:
            W_MP_n, pre_tr_n, post_tr_n = W_MP, pre_tr, post_tr

        rec = (
            jnp.mean(spk[SLICE_I_A]),
            jnp.mean(spk[SLICE_I_B]),
            jnp.mean(spk[SLICE_D_A]),
            jnp.mean(spk[SLICE_D_B]),
            jnp.mean(spk[SLICE_P_A]),
            jnp.mean(spk[SLICE_P_B]),
            jnp.mean(jnp.abs(I_AMPA[SLICE_P_A])),
            jnp.mean(jnp.abs(I_NMDA[SLICE_P_A])),
            jnp.mean(jnp.abs(I_AMPA[SLICE_P_B])),
            jnp.mean(jnp.abs(I_NMDA[SLICE_P_B])),
            jnp.mean(jnp.abs(I_AMPA[SLICE_D_A])),
            jnp.mean(jnp.abs(I_NMDA[SLICE_D_A])),
            jnp.mean(jnp.abs(I_GABA[SLICE_D_A])),
            jnp.mean(jnp.abs(I_AMPA[SLICE_D_B])),
            jnp.mean(jnp.abs(I_NMDA[SLICE_D_B])),
            jnp.mean(jnp.abs(I_GABA[SLICE_D_B])),
            jnp.mean(v[SLICE_M_A_E]),
            spk[SLICE_M_A_E] if record_delay_line else jnp.zeros((1,), dtype=jnp.float32),
        )
        return (v_n, u_n, s_ampa_n, s_gaba_n, x_nmda_n, s_nmda_n, W_MP_n, pre_tr_n, post_tr_n), rec

    carry0 = (v0, u0, z0, z0, z0, z0, W_MP0, pre_tr0, post_tr0)
    carry_end, recs = jax.lax.scan(step, carry0, (tone_schedule, keys))
    return carry_end[6], recs


def simulate_protocol(
    cfg: WacongneConfig,
    net: dict[str, Any],
    tone_schedule: jax.Array,
    *,
    plasticity_on: bool = True,
    nmda_scale: float = 1.0,
    seed: int = 0,
    record_delay_line: bool = False,
) -> dict[str, Any]:
    """Run the 1,320-neuron Wacongne (2012) network on ``tone_schedule``."""
    n_steps = int(tone_schedule.shape[0])
    dt = cfg.dt_ms
    key0 = jax.random.PRNGKey(seed)
    keys = jax.random.split(key0, n_steps)

    noise_scale = net["noise_std"] / jnp.sqrt(jnp.asarray(dt, dtype=jnp.float32))
    W_AMPA0 = net["W_AMPA"]
    W_NMDA0 = net["W_NMDA"]
    W_MP0 = W_AMPA0[jnp.ix_(_MEM_IDX_JNP, _P_IDX_JNP)]
    W_AMPA_fixed = W_AMPA0.at[jnp.ix_(_MEM_IDX_JNP, _P_IDX_JNP)].set(0.0)
    W_NMDA_fixed = W_NMDA0.at[jnp.ix_(_MEM_IDX_JNP, _P_IDX_JNP)].set(0.0)
    nmda_sc = jnp.asarray(nmda_scale, dtype=jnp.float32)

    W_MP_final, recs = _simulate_scan(
        tone_schedule,
        keys,
        net["a"],
        net["b"],
        net["c"],
        net["d"],
        net["is_inh"],
        noise_scale,
        W_AMPA_fixed,
        W_NMDA_fixed,
        net["W_GABA"],
        W_MP0,
        net["M_P_mask"],
        nmda_sc,
        cfg,
        bool(plasticity_on),
        bool(record_delay_line),
    )
    (
        r_IA, r_IB, r_DA, r_DB, r_PA, r_PB,
        i_ampa_PA, i_nmda_PA, i_ampa_PB, i_nmda_PB,
        i_ampa_DA, i_nmda_DA, i_gaba_DA, i_ampa_DB, i_nmda_DB, i_gaba_DB,
        v_MA_mean, spk_MA,
    ) = recs

    out = {
        "rate_I_A": np.asarray(r_IA) * (1000.0 / dt),
        "rate_I_B": np.asarray(r_IB) * (1000.0 / dt),
        "rate_D_A": np.asarray(r_DA) * (1000.0 / dt),
        "rate_D_B": np.asarray(r_DB) * (1000.0 / dt),
        "rate_P_A": np.asarray(r_PA) * (1000.0 / dt),
        "rate_P_B": np.asarray(r_PB) * (1000.0 / dt),
        "I_AMPA_P_A": np.asarray(i_ampa_PA),
        "I_NMDA_P_A": np.asarray(i_nmda_PA),
        "I_AMPA_P_B": np.asarray(i_ampa_PB),
        "I_NMDA_P_B": np.asarray(i_nmda_PB),
        "I_AMPA_D_A": np.asarray(i_ampa_DA),
        "I_NMDA_D_A": np.asarray(i_nmda_DA),
        "I_GABA_D_A": np.asarray(i_gaba_DA),
        "I_AMPA_D_B": np.asarray(i_ampa_DB),
        "I_NMDA_D_B": np.asarray(i_nmda_DB),
        "I_GABA_D_B": np.asarray(i_gaba_DB),
        "v_M_A_E_mean": np.asarray(v_MA_mean),
        "W_MP_final": np.asarray(W_MP_final),
    }
    if record_delay_line:
        out["spk_M_A_E"] = np.asarray(spk_MA)
    return out


def with_learned_weights(
    net: dict[str, Any], W_MP: np.ndarray, nmda_ampa_ratio: float = 0.2
) -> dict[str, Any]:
    """Return a copy of ``net`` with ``M_E -> P`` weights set to ``W_MP``."""
    out = dict(net)
    W_AMPA = np.array(net["W_AMPA"], copy=True)
    W_NMDA = np.array(net["W_NMDA"], copy=True)
    W_AMPA[np.ix_(MEM_E_INDICES, P_INDICES)] = W_MP
    W_NMDA[np.ix_(MEM_E_INDICES, P_INDICES)] = nmda_ampa_ratio * W_MP
    out["W_AMPA"] = jnp.asarray(W_AMPA)
    out["W_NMDA"] = jnp.asarray(W_NMDA)
    return out


def _paired_stats(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> dict[str, float]:
    """Return paired mean/SD of a, b and (a - b) Cohen's d & two-sided paired t-test p."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    diff = xa - xb
    n = diff.size
    sd_diff = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    d_val = float(np.mean(diff) / sd_diff) if sd_diff > 1e-12 else float("inf" if np.mean(diff) > 0 else 0.0)
    if n > 1:
        try:
            from scipy import stats

            _, p_val = stats.ttest_rel(xa, xb)
            p_f = float(p_val)
        except Exception:
            p_f = float("nan")
    else:
        p_f = float("nan")
    return {
        "n": int(n),
        "mean_a": float(np.mean(xa)),
        "sd_a": float(np.std(xa, ddof=1)) if n > 1 else 0.0,
        "mean_b": float(np.mean(xb)),
        "sd_b": float(np.std(xb, ddof=1)) if n > 1 else 0.0,
        "mean_diff": float(np.mean(diff)),
        "cohens_d": d_val,
        "p_value": p_f,
    }


def _epoch_slice(t0_ms: float, lo_ms: float, hi_ms: float, dt_ms: float) -> slice:
    k0 = max(0, int(round((t0_ms + lo_ms) / dt_ms)))
    k1 = max(k0 + 1, int(round((t0_ms + hi_ms) / dt_ms)))
    return slice(k0, k1)


def _mean_epoch_trace(
    arr: np.ndarray, onsets_ms: list[float], win_ms: tuple[float, float], dt_ms: float
) -> np.ndarray:
    n_win = int(round((win_ms[1] - win_ms[0]) / dt_ms))
    acc = np.zeros((n_win,), dtype=np.float64)
    cnt = 0
    for t0 in onsets_ms:
        k0 = int(round((t0 + win_ms[0]) / dt_ms))
        k1 = k0 + n_win
        if 0 <= k0 and k1 <= arr.shape[0]:
            acc += arr[k0:k1]
            cnt += 1
    return acc / max(1, cnt)


def run_fig7_omission_study(
    cfg: WacongneConfig,
    n_seeds: int = 5,
    n_train_pairs: int = 60,
    n_test_pairs: int = 80,
    isi_ms: float = 150.0,
    pair_soa_ms: float = 550.0,
) -> dict[str, Any]:
    """Reproduce Fig. 7 (AB omission vs A-only control) + NMDA learning/expression blockade."""
    dt = cfg.dt_ms
    rng_seq = np.random.default_rng(700)
    # Test block: 10% omitted B (non-consecutive)
    omit_idx = set()
    candidates = list(range(10, n_test_pairs))
    rng_seq.shuffle(candidates)
    for idx in candidates:
        if len(omit_idx) >= max(5, int(round(0.10 * n_test_pairs))):
            break
        if (idx - 1) not in omit_idx and (idx + 1) not in omit_idx:
            omit_idx.add(idx)

    train_events: list[tuple[float, str]] = []
    for k in range(n_train_pairs):
        t0 = 50.0 + k * pair_soa_ms
        train_events.append((t0, "A"))
        train_events.append((t0 + isi_ms, "B"))
    n_train_steps = int(round((50.0 + n_train_pairs * pair_soa_ms + 250.0) / dt))
    sched_train = make_tone_schedule(n_train_steps, dt, train_events, cfg.tone_amp, cfg.tone_dur_ms)

    test_events_ab: list[tuple[float, str]] = []
    test_events_aonly: list[tuple[float, str]] = []
    omit_a_onsets: list[float] = []
    std_a_onsets: list[float] = []
    for k in range(n_test_pairs):
        t0 = 50.0 + k * pair_soa_ms
        test_events_ab.append((t0, "A"))
        test_events_aonly.append((t0, "A"))
        if k in omit_idx:
            omit_a_onsets.append(t0)
        else:
            test_events_ab.append((t0 + isi_ms, "B"))
            if k >= 10 and (k - 1) not in omit_idx:
                std_a_onsets.append(t0)
    n_test_steps = int(round((50.0 + n_test_pairs * pair_soa_ms + 250.0) / dt))
    sched_test_ab = make_tone_schedule(n_test_steps, dt, test_events_ab, cfg.tone_amp, cfg.tone_dur_ms)
    sched_test_aonly = make_tone_schedule(n_test_steps, dt, test_events_aonly, cfg.tone_amp, cfg.tone_dur_ms)

    # Metrics in [150, 250] ms post-A
    metrics: dict[str, list[float]] = {
        "omit_PB_rate": [], "aonly_PB_rate": [],
        "omit_PB_ampa": [], "aonly_PB_ampa": [],
        "omit_PB_nmda": [], "aonly_PB_nmda": [],
        "omit_DB_gaba": [], "aonly_DB_gaba": [],
        "omit_DB_rate": [], "std_DB_rate": [],
        "expr_nmda_omit_PB_ampa": [], "expr_nmda_omit_PB_rate": [],
        "learn_nmda_omit_PB_ampa": [], "learn_nmda_omit_PB_rate": [],
        "learn_nmda_w_ma_pb": [], "ctrl_w_ma_pb": [],
    }
    traces_accum = {
        "ab_PB_rate": [], "omit_PB_rate": [], "aonly_PB_rate": [],
        "omit_PB_ampa": [], "aonly_PB_ampa": [],
        "omit_DB_gaba": [], "aonly_DB_gaba": [],
        "omit_DB_rate": [], "ab_DB_rate": [],
    }

    for s in range(n_seeds):
        net0 = build_network(cfg, seed=100 + s)
        # 1. Control AB training
        res_tr = simulate_protocol(cfg, net0, sched_train, plasticity_on=True, nmda_scale=1.0, seed=200 + s)
        net_ab = with_learned_weights(net0, res_tr["W_MP_final"], cfg.nmda_ampa_ratio)
        metrics["ctrl_w_ma_pb"].append(float(np.mean(res_tr["W_MP_final"][:400, 40:])))

        # 2. AB test (10% omission)
        res_ab = simulate_protocol(cfg, net_ab, sched_test_ab, plasticity_on=False, nmda_scale=1.0, seed=300 + s)
        # 3. Physically identical A-only control (plasticity on A-only block, or fresh net trained on A-only)
        res_tr_a = simulate_protocol(
            cfg, net0, sched_test_aonly, plasticity_on=True, nmda_scale=1.0, seed=400 + s
        )
        net_a = with_learned_weights(net0, res_tr_a["W_MP_final"], cfg.nmda_ampa_ratio)
        res_a = simulate_protocol(cfg, net_a, sched_test_aonly, plasticity_on=False, nmda_scale=1.0, seed=500 + s)

        # 4. Expression-phase NMDA blockade (nmda_scale=0.1 after AB training)
        res_expr = simulate_protocol(
            cfg, net_ab, sched_test_ab, plasticity_on=False, nmda_scale=0.1, seed=300 + s
        )
        # 5. Learning-phase NMDA blockade (nmda_scale=0.1 during AB training, then test at 1.0)
        res_tr_nmda = simulate_protocol(
            cfg, net0, sched_train, plasticity_on=True, nmda_scale=0.1, seed=200 + s
        )
        metrics["learn_nmda_w_ma_pb"].append(float(np.mean(res_tr_nmda["W_MP_final"][:400, 40:])))
        net_learn_blk = with_learned_weights(net0, res_tr_nmda["W_MP_final"], cfg.nmda_ampa_ratio)
        res_learn_blk = simulate_protocol(
            cfg, net_learn_blk, sched_test_ab, plasticity_on=False, nmda_scale=1.0, seed=300 + s
        )

        # Measure [150, 250] ms post-A
        def win_mean(arr: np.ndarray, onsets: list[float], lo: float = 150.0, hi: float = 250.0) -> float:
            vals = [float(np.mean(arr[_epoch_slice(t0, lo, hi, dt)])) for t0 in onsets]
            return float(np.mean(vals))

        metrics["omit_PB_rate"].append(win_mean(res_ab["rate_P_B"], omit_a_onsets))
        metrics["aonly_PB_rate"].append(win_mean(res_a["rate_P_B"], omit_a_onsets))
        metrics["omit_PB_ampa"].append(win_mean(res_ab["I_AMPA_P_B"], omit_a_onsets))
        metrics["aonly_PB_ampa"].append(win_mean(res_a["I_AMPA_P_B"], omit_a_onsets))
        metrics["omit_PB_nmda"].append(win_mean(res_ab["I_NMDA_P_B"], omit_a_onsets))
        metrics["aonly_PB_nmda"].append(win_mean(res_a["I_NMDA_P_B"], omit_a_onsets))
        metrics["omit_DB_gaba"].append(win_mean(res_ab["I_GABA_D_B"], omit_a_onsets))
        metrics["aonly_DB_gaba"].append(win_mean(res_a["I_GABA_D_B"], omit_a_onsets))
        metrics["omit_DB_rate"].append(win_mean(res_ab["rate_D_B"], omit_a_onsets, 150.0, 220.0))
        metrics["std_DB_rate"].append(win_mean(res_ab["rate_D_B"], std_a_onsets[:len(omit_a_onsets)], 150.0, 220.0))
        metrics["expr_nmda_omit_PB_ampa"].append(win_mean(res_expr["I_AMPA_P_B"], omit_a_onsets))
        metrics["expr_nmda_omit_PB_rate"].append(win_mean(res_expr["rate_P_B"], omit_a_onsets))
        metrics["learn_nmda_omit_PB_ampa"].append(win_mean(res_learn_blk["I_AMPA_P_B"], omit_a_onsets))
        metrics["learn_nmda_omit_PB_rate"].append(win_mean(res_learn_blk["rate_P_B"], omit_a_onsets))

        win = (-50.0, 350.0)
        traces_accum["ab_PB_rate"].append(_mean_epoch_trace(res_ab["rate_P_B"], std_a_onsets, win, dt))
        traces_accum["omit_PB_rate"].append(_mean_epoch_trace(res_ab["rate_P_B"], omit_a_onsets, win, dt))
        traces_accum["aonly_PB_rate"].append(_mean_epoch_trace(res_a["rate_P_B"], omit_a_onsets, win, dt))
        traces_accum["omit_PB_ampa"].append(_mean_epoch_trace(res_ab["I_AMPA_P_B"], omit_a_onsets, win, dt))
        traces_accum["aonly_PB_ampa"].append(_mean_epoch_trace(res_a["I_AMPA_P_B"], omit_a_onsets, win, dt))
        traces_accum["omit_DB_gaba"].append(_mean_epoch_trace(res_ab["I_GABA_D_B"], omit_a_onsets, win, dt))
        traces_accum["aonly_DB_gaba"].append(_mean_epoch_trace(res_a["I_GABA_D_B"], omit_a_onsets, win, dt))
        traces_accum["omit_DB_rate"].append(_mean_epoch_trace(res_ab["rate_D_B"], omit_a_onsets, win, dt))
        traces_accum["ab_DB_rate"].append(_mean_epoch_trace(res_ab["rate_D_B"], std_a_onsets, win, dt))

    return {
        "n_seeds": n_seeds,
        "stats_PB_rate": _paired_stats(metrics["omit_PB_rate"], metrics["aonly_PB_rate"]),
        "stats_PB_ampa": _paired_stats(metrics["omit_PB_ampa"], metrics["aonly_PB_ampa"]),
        "stats_PB_nmda": _paired_stats(metrics["omit_PB_nmda"], metrics["aonly_PB_nmda"]),
        "stats_DB_gaba": _paired_stats(metrics["omit_DB_gaba"], metrics["aonly_DB_gaba"]),
        "stats_DB_rate_omit_vs_present": _paired_stats(metrics["omit_DB_rate"], metrics["std_DB_rate"]),
        "expr_nmda_PB_ampa_retained_frac": float(
            np.mean(metrics["expr_nmda_omit_PB_ampa"]) / max(1e-9, np.mean(metrics["omit_PB_ampa"]))
        ),
        "expr_nmda_PB_rate_retained_frac": float(
            np.mean(metrics["expr_nmda_omit_PB_rate"]) / max(1e-9, np.mean(metrics["omit_PB_rate"]))
        ),
        "learn_nmda_PB_ampa_reduction_frac": float(
            1.0 - np.mean(metrics["learn_nmda_omit_PB_ampa"]) / max(1e-9, np.mean(metrics["omit_PB_ampa"]))
        ),
        "learn_nmda_PB_rate_reduction_frac": float(
            1.0 - np.mean(metrics["learn_nmda_omit_PB_rate"]) / max(1e-9, np.mean(metrics["omit_PB_rate"]))
        ),
        "metrics": {k: [float(v) for v in vals] for k, vals in metrics.items()},
        "mean_traces": {k: np.mean(np.stack(v, axis=0), axis=0).tolist() for k, v in traces_accum.items()},
    }


def _generate_oddball_sequence(
    n_tones: int, dev_prob: float, seed: int
) -> tuple[list[str], list[int], list[int]]:
    """Generate non-consecutive deviant oddball sequence; exclude post-deviant standards."""
    rng = np.random.default_rng(seed)
    n_dev = int(round(n_tones * dev_prob))
    seq = ["A"] * n_tones
    chosen: set[int] = set()
    cands = list(range(20, n_tones - 1))
    rng.shuffle(cands)
    for idx in cands:
        if len(chosen) >= n_dev:
            break
        if (idx - 1) not in chosen and (idx + 1) not in chosen:
            chosen.add(idx)
            seq[idx] = "B"
    dev_idx = sorted(chosen)
    std_idx = [i for i in range(20, n_tones) if seq[i] == "A" and seq[i - 1] == "A"]
    return seq, std_idx, dev_idx


def run_fig2_fig4_oddball_study(
    cfg: WacongneConfig,
    n_seeds: int = 3,
    n_tones: int = 200,
    soa_ms: float = 200.0,
) -> dict[str, Any]:
    """Reproduce Figs. 2 & 4 (oddball 10/20/30%, learned W_MP, and expression NMDA blockade)."""
    dt = cfg.dt_ms
    probs = (0.10, 0.20, 0.30)
    out_probs: dict[str, Any] = {}
    w_mp_10_list: list[np.ndarray] = []
    nmda_blk_ratio: list[float] = []

    for p in probs:
        dev_DB_rates: list[float] = []
        std_DA_rates: list[float] = []
        dev_PB_nmda: list[float] = []
        std_PA_nmda: list[float] = []
        smmn_nmda: list[float] = []
        smmn_layer_nmda: list[float] = []
        dev_traces_PB_nmda: list[np.ndarray] = []
        std_traces_PA_nmda: list[np.ndarray] = []

        for s in range(n_seeds):
            seq, std_idx, dev_idx = _generate_oddball_sequence(n_tones, p, seed=800 + s + int(p * 100))
            events = [(50.0 + i * soa_ms, tok) for i, tok in enumerate(seq)]
            n_steps = int(round((50.0 + n_tones * soa_ms + 200.0) / dt))
            sched = make_tone_schedule(n_steps, dt, events, cfg.tone_amp, cfg.tone_dur_ms)
            net0 = build_network(cfg, seed=200 + s)
            res = simulate_protocol(cfg, net0, sched, plasticity_on=True, nmda_scale=1.0, seed=300 + s)

            dev_onsets = [50.0 + i * soa_ms for i in dev_idx]
            std_onsets = [50.0 + i * soa_ms for i in std_idx[: len(dev_idx) * 2]]

            dev_r = float(np.mean([np.mean(res["rate_D_B"][_epoch_slice(t0, 0.0, 60.0, dt)]) for t0 in dev_onsets]))
            std_r = float(np.mean([np.mean(res["rate_D_A"][_epoch_slice(t0, 0.0, 60.0, dt)]) for t0 in std_onsets]))
            dev_n = float(np.mean([np.mean(res["I_NMDA_P_B"][_epoch_slice(t0, 10.0, 120.0, dt)]) for t0 in dev_onsets]))
            std_n = float(np.mean([np.mean(res["I_NMDA_P_A"][_epoch_slice(t0, 10.0, 120.0, dt)]) for t0 in std_onsets]))
            p_layer_nmda = res["I_NMDA_P_A"] + res["I_NMDA_P_B"]
            dev_layer_n = float(np.mean([np.mean(p_layer_nmda[_epoch_slice(t0, 10.0, 120.0, dt)]) for t0 in dev_onsets]))
            std_layer_n = float(np.mean([np.mean(p_layer_nmda[_epoch_slice(t0, 10.0, 120.0, dt)]) for t0 in std_onsets]))

            dev_DB_rates.append(dev_r)
            std_DA_rates.append(std_r)
            dev_PB_nmda.append(dev_n)
            std_PA_nmda.append(std_n)
            smmn_nmda.append(dev_n - std_n)
            smmn_layer_nmda.append(dev_layer_n - std_layer_n)

            win = (-20.0, 180.0)
            dev_traces_PB_nmda.append(_mean_epoch_trace(res["I_NMDA_P_B"], dev_onsets, win, dt))
            std_traces_PA_nmda.append(_mean_epoch_trace(res["I_NMDA_P_A"], std_onsets, win, dt))

            if abs(p - 0.10) < 1e-6:
                w_mp_10_list.append(res["W_MP_final"])
                # Expression-phase NMDA blockade on 10% oddball
                net_learned = with_learned_weights(net0, res["W_MP_final"], cfg.nmda_ampa_ratio)
                res_blk = simulate_protocol(
                    cfg, net_learned, sched, plasticity_on=False, nmda_scale=0.1, seed=300 + s
                )
                dev_n_blk = float(
                    np.mean([np.mean(res_blk["I_NMDA_P_B"][_epoch_slice(t0, 10.0, 120.0, dt)]) for t0 in dev_onsets])
                )
                nmda_blk_ratio.append(1.0 - dev_n_blk / max(1e-9, dev_n))

        out_probs[f"{int(round(p * 100))}pct"] = {
            "stats_D_rate": _paired_stats(dev_DB_rates, std_DA_rates),
            "stats_P_nmda": _paired_stats(dev_PB_nmda, std_PA_nmda),
            "smmn_nmda_mean": float(np.mean(smmn_nmda)),
            "smmn_nmda_sd": float(np.std(smmn_nmda, ddof=1)) if n_seeds > 1 else 0.0,
            "smmn_layer_nmda_mean": float(np.mean(smmn_layer_nmda)),
            "smmn_layer_nmda_sd": float(np.std(smmn_layer_nmda, ddof=1)) if n_seeds > 1 else 0.0,
            "dev_trace_PB_nmda": np.mean(np.stack(dev_traces_PB_nmda, axis=0), axis=0).tolist(),
            "std_trace_PA_nmda": np.mean(np.stack(std_traces_PA_nmda, axis=0), axis=0).tolist(),
        }

    w_mp_mean = np.mean(np.stack(w_mp_10_list, axis=0), axis=0)
    return {
        "n_seeds": n_seeds,
        "by_prob": out_probs,
        "expr_nmda_oddball_reduction_frac": float(np.mean(nmda_blk_ratio)),
        "w_mp_10pct_MA_to_PA": np.mean(w_mp_mean[:400, :40], axis=1).tolist(),
        "w_mp_10pct_MA_to_PB": np.mean(w_mp_mean[:400, 40:], axis=1).tolist(),
    }


def run_fig5_alternating_study(
    cfg: WacongneConfig,
    n_seeds: int = 3,
    n_tones: int = 240,
    isi_ms: float = 150.0,
) -> dict[str, Any]:
    """Reproduce Fig. 5 (alternating ABAB... with rare AAA repetition)."""
    dt = cfg.dt_ms
    rep_DA_rates: list[float] = []
    alt_DA_rates: list[float] = []
    rep_PA_nmda: list[float] = []
    alt_PA_nmda: list[float] = []

    for s in range(n_seeds):
        seq = ["A" if i % 2 == 0 else "B" for i in range(n_tones)]
        # Inject rare AAA repetitions (replacing B at odd indices >= 40, spaced >= 10 apart)
        rep_idx = list(range(41, n_tones - 4, 24))
        for idx in rep_idx:
            seq[idx] = "A"  # creates ... A (idx-1), A (idx), A (idx+1) ...
        alt_idx = [i for i in range(40, n_tones - 2, 2) if i not in rep_idx and (i - 1) not in rep_idx and (i + 1) not in rep_idx]

        events = [(50.0 + i * isi_ms, tok) for i, tok in enumerate(seq)]
        n_steps = int(round((50.0 + n_tones * isi_ms + 200.0) / dt))
        sched = make_tone_schedule(n_steps, dt, events, cfg.tone_amp, cfg.tone_dur_ms)
        net0 = build_network(cfg, seed=300 + s)
        res = simulate_protocol(cfg, net0, sched, plasticity_on=True, nmda_scale=1.0, seed=400 + s)

        rep_onsets = [50.0 + i * isi_ms for i in rep_idx]
        alt_onsets = [50.0 + i * isi_ms for i in alt_idx[: len(rep_idx) * 2]]
        rep_DA_rates.append(float(np.mean([np.mean(res["rate_D_A"][_epoch_slice(t0, 0.0, 60.0, dt)]) for t0 in rep_onsets])))
        alt_DA_rates.append(float(np.mean([np.mean(res["rate_D_A"][_epoch_slice(t0, 0.0, 60.0, dt)]) for t0 in alt_onsets])))
        rep_PA_nmda.append(float(np.mean([np.mean(res["I_NMDA_P_A"][_epoch_slice(t0, 10.0, 120.0, dt)]) for t0 in rep_onsets])))
        alt_PA_nmda.append(float(np.mean([np.mean(res["I_NMDA_P_A"][_epoch_slice(t0, 10.0, 120.0, dt)]) for t0 in alt_onsets])))

    return {
        "n_seeds": n_seeds,
        "stats_D_A_rate": _paired_stats(rep_DA_rates, alt_DA_rates),
        "stats_P_A_nmda": _paired_stats(rep_PA_nmda, alt_PA_nmda),
    }


def run_fig6_local_global_study(
    cfg: WacongneConfig,
    n_seeds: int = 3,
) -> dict[str, Any]:
    """Reproduce Fig. 6 (local-global AAAAB blindness: 20 AAAAB + 100 test sequences)."""
    dt = cfg.dt_ms
    rng = np.random.default_rng(600)
    test_types = ["AAAAB"] * 70 + ["AAAAA"] * 20 + ["AAAA"] * 10
    rng.shuffle(test_types)
    all_seqs = ["AAAAB"] * 20 + list(test_types)

    events: list[tuple[float, str]] = []
    aaaab_t5: list[float] = []
    aaaab_t24: list[float] = []
    aaaaa_t5: list[float] = []
    aaaa_omit_t5: list[float] = []

    for idx, seq_str in enumerate(all_seqs):
        t_seq = 50.0 + idx * 1200.0
        for j, ch in enumerate(seq_str):
            events.append((t_seq + j * 150.0, ch))
        if idx >= 20:
            if seq_str == "AAAAB":
                aaaab_t5.append(t_seq + 4 * 150.0)
                aaaab_t24.append(t_seq + 2 * 150.0)
            elif seq_str == "AAAAA":
                aaaaa_t5.append(t_seq + 4 * 150.0)
            else:
                aaaa_omit_t5.append(t_seq + 4 * 150.0)

    n_steps = int(round((50.0 + len(all_seqs) * 1200.0 + 300.0) / dt))
    sched = make_tone_schedule(n_steps, dt, events, cfg.tone_amp, cfg.tone_dur_ms)

    aaaab_DB_t5, aaaab_DA_t24, aaaaa_DA_t5, omit_PB_t5 = [], [], [], []
    for s in range(n_seeds):
        net0 = build_network(cfg, seed=500 + s)
        res = simulate_protocol(cfg, net0, sched, plasticity_on=True, nmda_scale=1.0, seed=600 + s)
        aaaab_DB_t5.append(float(np.mean([np.mean(res["rate_D_B"][_epoch_slice(t0, 0.0, 60.0, dt)]) for t0 in aaaab_t5])))
        aaaab_DA_t24.append(float(np.mean([np.mean(res["rate_D_A"][_epoch_slice(t0, 0.0, 60.0, dt)]) for t0 in aaaab_t24])))
        aaaaa_DA_t5.append(float(np.mean([np.mean(res["rate_D_A"][_epoch_slice(t0, 0.0, 60.0, dt)]) for t0 in aaaaa_t5])))
        omit_PB_t5.append(float(np.mean([np.mean(res["rate_P_B"][_epoch_slice(t0, 0.0, 80.0, dt)]) for t0 in aaaa_omit_t5])))

    return {
        "n_seeds": n_seeds,
        "stats_local_blindness_DB_t5_vs_DA_t24": _paired_stats(aaaab_DB_t5, aaaab_DA_t24),
        "aaaaa_DA_t5_mean": float(np.mean(aaaaa_DA_t5)),
        "aaaa_omit_PB_t5_mean": float(np.mean(omit_PB_t5)),
    }


def run_fig8_duration_and_irregularity_study(
    cfg: WacongneConfig,
    n_seeds: int = 3,
    n_trials: int = 120,
) -> dict[str, Any]:
    """Reproduce Fig. 8 (150 vs 200 ms duration deviance + irregular ISI predictive degradation)."""
    dt = cfg.dt_ms
    rng = np.random.default_rng(850)
    # 1. Duration rule: 150 ms standard (A onset -> B offset), 10% 200 ms deviant
    dev_idx = set()
    cands = list(range(20, n_trials - 1))
    rng.shuffle(cands)
    for idx in cands:
        if len(dev_idx) >= max(4, int(round(0.10 * n_trials))):
            break
        if (idx - 1) not in dev_idx and (idx + 1) not in dev_idx:
            dev_idx.add(idx)

    events_dur: list[tuple[float, str]] = []
    dev_b_onsets: list[float] = []
    std_b_onsets: list[float] = []
    for k in range(n_trials):
        t0 = 50.0 + k * 550.0
        events_dur.append((t0, "A"))
        dur = 200.0 if k in dev_idx else 150.0
        events_dur.append((t0 + dur, "B"))
        if k in dev_idx:
            dev_b_onsets.append(t0 + 200.0)
        elif k >= 20 and (k - 1) not in dev_idx:
            std_b_onsets.append(t0 + 150.0)
    n_steps_dur = int(round((50.0 + n_trials * 550.0 + 300.0) / dt))
    sched_dur = make_tone_schedule(n_steps_dur, dt, events_dur, cfg.tone_amp, cfg.tone_dur_ms)

    # 2. Irregular ISI control vs regular 150 ms omission
    events_reg: list[tuple[float, str]] = []
    events_irr: list[tuple[float, str]] = []
    omit_reg_a: list[float] = []
    omit_irr_a: list[float] = []
    for k in range(n_trials):
        t0 = 50.0 + k * 550.0
        events_reg.append((t0, "A"))
        events_irr.append((t0, "A"))
        if k in dev_idx:
            omit_reg_a.append(t0)
            omit_irr_a.append(t0)
        else:
            events_reg.append((t0 + 150.0, "B"))
            events_irr.append((t0 + float(rng.uniform(100.0, 250.0)), "B"))
    sched_reg = make_tone_schedule(n_steps_dur, dt, events_reg, cfg.tone_amp, cfg.tone_dur_ms)
    sched_irr = make_tone_schedule(n_steps_dur, dt, events_irr, cfg.tone_amp, cfg.tone_dur_ms)

    dev_DB, std_DB, reg_PB, irr_PB = [], [], [], []
    for s in range(n_seeds):
        net0 = build_network(cfg, seed=700 + s)
        res_dur = simulate_protocol(cfg, net0, sched_dur, plasticity_on=True, nmda_scale=1.0, seed=800 + s)
        dev_DB.append(float(np.mean([np.mean(res_dur["rate_D_B"][_epoch_slice(t0, 0.0, 60.0, dt)]) for t0 in dev_b_onsets])))
        std_DB.append(float(np.mean([np.mean(res_dur["rate_D_B"][_epoch_slice(t0, 0.0, 60.0, dt)]) for t0 in std_b_onsets[: len(dev_b_onsets) * 2]])))

        res_reg = simulate_protocol(cfg, net0, sched_reg, plasticity_on=True, nmda_scale=1.0, seed=900 + s)
        res_irr = simulate_protocol(cfg, net0, sched_irr, plasticity_on=True, nmda_scale=1.0, seed=900 + s)
        reg_PB.append(float(np.mean([np.mean(res_reg["rate_P_B"][_epoch_slice(t0, 150.0, 220.0, dt)]) for t0 in omit_reg_a])))
        irr_PB.append(float(np.mean([np.mean(res_irr["rate_P_B"][_epoch_slice(t0, 150.0, 220.0, dt)]) for t0 in omit_irr_a])))

    return {
        "n_seeds": n_seeds,
        "stats_duration_DB_dev_vs_std": _paired_stats(dev_DB, std_DB),
        "stats_regular_vs_irregular_PB": _paired_stats(reg_PB, irr_PB),
    }
