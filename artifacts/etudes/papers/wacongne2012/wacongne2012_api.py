"""Pure-JAX implementation of Wacongne, Changeux & Dehaene (2012).

Reference:
    Wacongne, C., Changeux, J.-P., & Dehaene, S. (2012). A Neuronal Model of
    Predictive Coding Accounting for the Mismatch Negativity.
    The Journal of Neuroscience, 32(11), 3665-3678. (PMC6703454)
"""

from __future__ import annotations

import functools
from dataclasses import asdict, dataclass, replace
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
    mg_mode: str = "wacongne_literal_m04"  # wacongne_literal_m04 | wacongne_m04_mM | brunel_wang_2001
    nmda_dp_scale: float = 5.0  # D->P NMDA multiplier (1.0=literal 0.2*w_EE, 5.0=1.0*w_EE -> Fig.2 P_NMDA ~4.3)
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
    noise_is_variance: bool = False  # False: MATLAB sigma*randn; True: sqrt(noise_var) literal variance
    tone_amp: float = 5.0
    tone_dur_ms: float = 10.0
    # STDP & LTD parameters (M -> P)
    c_p: float = 60.0
    tau_p_ms: float = 30.0
    c_d: float = 100.0
    Th_Ca: float = 2.5
    ca_scale: float = 3.5  # A-W0-7: with nmda_dp_scale=5.0, ca_scale=3.5 stabilizes causal W_MP in [0.20, 0.45]
    ca_tau_ms: float = 0.0  # 0.0=instantaneous I_NMDA; >0=temporal postsynaptic Ca2+ trace d[Ca]/dt=-[Ca]/tau+I_NMDA
    w_mp_readout_scale: float = 1.0  # M2 diagnostic: readout efficacy on plastic M->P synapses
    lr_scale: float = 2.5e-4  # A-W0-4: keeps learned causal W_MP in ~[0, 1.0], non-causal ~0
    w_max: float = 1.0
    m08_mode: str = "anticausal_ltd"  # anticausal_ltd | literal_sym | causal_only
    # A-W0-2: 100-group (4 E + 1 I) synfire delay-line calibration (~380-400 ms)
    w_P_to_M: float = 2.5
    w_M_chain: float = 5.5
    w_M_inh_E: float = 5.0
    w_M_inh_I: float = 22.0
    w_M_chain_cv: float = 0.15  # +/-cv uniform heterogeneity on synfire group weights
    n_mem_groups: int = 100  # 4 E + 1 I per group -> 400 E/col (~360 ms); 135 -> 540 E/col (~485 ms)


def _layout(
    cfg: WacongneConfig,
) -> tuple[int, int, int, slice, slice, slice, slice, np.ndarray]:
    """Return population sizes, delay-line slices, and concatenated E-memory indices."""
    n_mem_i = int(cfg.n_mem_groups)
    n_mem_e = 4 * n_mem_i
    sl_m_a_e = slice(320, 320 + n_mem_e)
    sl_m_a_i = slice(sl_m_a_e.stop, sl_m_a_e.stop + n_mem_i)
    sl_m_b_e = slice(sl_m_a_i.stop, sl_m_a_i.stop + n_mem_e)
    sl_m_b_i = slice(sl_m_b_e.stop, sl_m_b_e.stop + n_mem_i)
    n_total = sl_m_b_i.stop
    mem_e_idx = np.concatenate(
        [np.arange(sl_m_a_e.start, sl_m_a_e.stop), np.arange(sl_m_b_e.start, sl_m_b_e.stop)]
    )
    return n_mem_e, n_mem_i, n_total, sl_m_a_e, sl_m_a_i, sl_m_b_e, sl_m_b_i, mem_e_idx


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
    """Construct the Wacongne (2012) network with fixed seed and parameterized delay line."""
    rng = np.random.default_rng(seed)
    n_mem_e, n_mem_i, n_total, sl_m_a_e, sl_m_a_i, sl_m_b_e, sl_m_b_i, mem_e_idx = _layout(cfg)

    # Neuron parameters (RS for E, FS for I)
    is_inh = np.zeros(n_total, dtype=bool)
    is_inh[SLICE_INH_A] = True
    is_inh[SLICE_INH_B] = True
    is_inh[sl_m_a_i] = True
    is_inh[sl_m_b_i] = True

    r2 = rng.random(n_total) ** 2
    a = np.where(is_inh, 0.06 + 0.04 * r2, 0.02).astype(np.float32)
    b = np.where(is_inh, 0.2, 0.2 + 0.04 * r2).astype(np.float32)
    c = np.where(is_inh, -65.0, -65.0 + 10.0 * r2).astype(np.float32)
    d = np.where(is_inh, 2.0, 8.0 - 2.0 * r2).astype(np.float32)

    noise_std = np.zeros(n_total, dtype=np.float32)
    def _ns(val: float) -> float:
        return float(np.sqrt(val)) if cfg.noise_is_variance else float(val)
    noise_std[SLICE_I_A] = _ns(cfg.noise_var_I)
    noise_std[SLICE_I_B] = _ns(cfg.noise_var_I)
    noise_std[SLICE_D_A] = _ns(cfg.noise_var_delta)
    noise_std[SLICE_D_B] = _ns(cfg.noise_var_delta)
    noise_std[SLICE_P_A] = _ns(cfg.noise_var_P)
    noise_std[SLICE_P_B] = _ns(cfg.noise_var_P)
    noise_std[SLICE_INH_A] = _ns(cfg.noise_var_Inh)
    noise_std[SLICE_INH_B] = _ns(cfg.noise_var_Inh)
    noise_std[sl_m_a_e] = _ns(cfg.noise_var_M)
    noise_std[sl_m_b_e] = _ns(cfg.noise_var_M)
    noise_std[sl_m_a_i] = _ns(cfg.noise_var_M)
    noise_std[sl_m_b_i] = _ns(cfg.noise_var_M)

    W_AMPA = np.zeros((n_total, n_total), dtype=np.float32)
    W_GABA = np.zeros((n_total, n_total), dtype=np.float32)

    for s_I, s_D, s_Inh, s_P, s_ME, s_MI in (
        (SLICE_I_A, SLICE_D_A, SLICE_INH_A, SLICE_P_A, sl_m_a_e, sl_m_a_i),
        (SLICE_I_B, SLICE_D_B, SLICE_INH_B, SLICE_P_B, sl_m_b_e, sl_m_b_i),
    ):
        W_AMPA[s_I, s_D] = _sample_weights(rng, (N_SUB, N_SUB), cfg.w_EE, cfg.p_I_to_delta)
        W_AMPA[s_P, s_Inh] = _sample_weights(rng, (N_SUB, N_SUB), cfg.w_EI, cfg.p_P_to_Inh)
        W_GABA[s_Inh, s_D] = _sample_weights(rng, (N_SUB, N_SUB), cfg.w_IE, cfg.p_Inh_to_delta)
        W_AMPA[s_D, s_P] = _sample_weights(rng, (N_SUB, N_SUB), cfg.w_EE, cfg.p_delta_to_P)
        # P -> early delay-line groups 0..2 (neurons 0..11)
        W_AMPA[s_P, s_ME.start : s_ME.start + 12] = _sample_weights(
            rng, (N_SUB, 12), cfg.w_P_to_M, cfg.p_P_to_M
        )
        # n_mem_groups (4 E + 1 I) synfire delay line (~3.5-4 ms/group)
        # plus local E->I->E feedback to enforce 1-2 spike pulse and Weber-law jitter
        for g in range(n_mem_i):
            e_lo = s_ME.start + 4 * g
            e_hi = e_lo + 4
            if g + 1 < n_mem_i:
                n_lo = s_ME.start + 4 * (g + 1)
                n_hi = n_lo + 4
                lo_jit = 1.0 - cfg.w_M_chain_cv
                hi_jit = 2.0 * cfg.w_M_chain_cv
                W_AMPA[e_lo:e_hi, n_lo:n_hi] = cfg.w_M_chain * (lo_jit + hi_jit * rng.random((4, 4)))
            g_inh = s_MI.start + g
            W_AMPA[e_lo:e_hi, g_inh] = cfg.w_M_inh_E
            inh_lo = s_ME.start + max(0, 4 * g - 4)
            W_GABA[g_inh, inh_lo:e_hi] = cfg.w_M_inh_I

    # Plastic M_E -> P synapses (all-to-all across A and B, p=0.5, w=0.4)
    M_P_mask = np.zeros((n_total, n_total), dtype=bool)
    w_mp = _sample_weights(rng, (2 * n_mem_e, 2 * N_SUB), cfg.w_M_to_P_init, cfg.p_M_to_P)
    W_AMPA[np.ix_(mem_e_idx, P_INDICES)] = w_mp
    M_P_mask[np.ix_(mem_e_idx, P_INDICES)] = w_mp > 0.0

    W_NMDA = (cfg.nmda_ampa_ratio * W_AMPA).astype(np.float32)
    if cfg.nmda_dp_scale != 1.0:
        W_NMDA[SLICE_D_A, SLICE_P_A] *= cfg.nmda_dp_scale
        W_NMDA[SLICE_D_B, SLICE_P_B] *= cfg.nmda_dp_scale
    # Keep internal delay-line chain and P->M trigger AMPA-only so waves fire 1 spike/neuron without reverberation
    for s_P, s_ME in ((SLICE_P_A, sl_m_a_e), (SLICE_P_B, sl_m_b_e)):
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
        "M_P_mask": jnp.asarray(M_P_mask[np.ix_(mem_e_idx, P_INDICES)]),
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


@functools.partial(
    jax.jit, static_argnames=("cfg", "plasticity_on", "record_delay_line", "record_fig3_traces")
)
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
    record_fig3_traces: bool,
) -> tuple[jax.Array, tuple[jax.Array, ...]]:
    dt = cfg.dt_ms
    prec = jax.lax.Precision.HIGHEST
    decay_stdp = jnp.exp(-dt / cfg.tau_p_ms)
    n_mem_e, _, n_total, sl_m_a_e, _, _, _, mem_idx_np = _layout(cfg)
    mem_idx_jnp = jnp.asarray(mem_idx_np)

    v0 = jnp.full((n_total,), -65.0, dtype=jnp.float32)
    u0 = b * v0
    z0 = jnp.zeros((n_total,), dtype=jnp.float32)
    pre_tr0 = jnp.zeros((2 * n_mem_e,), dtype=jnp.float32)
    post_tr0 = jnp.zeros((2 * N_SUB,), dtype=jnp.float32)
    ca_tr0 = jnp.zeros((2 * N_SUB,), dtype=jnp.float32)

    def step(carry, inp):
        v, u, s_ampa, s_gaba, x_nmda, s_nmda, W_MP, pre_tr, post_tr, ca_tr = carry
        tone_t, k_t = inp

        W_MP_eff = jnp.asarray(cfg.w_mp_readout_scale, dtype=jnp.float32) * W_MP
        g_ampa = jnp.matmul(s_ampa, W_AMPA_fixed, precision=prec).at[SLICE_P_ALL].add(
            jnp.matmul(s_ampa[mem_idx_jnp], W_MP_eff, precision=prec)
        )
        g_nmda = jnp.matmul(s_nmda, W_NMDA_fixed, precision=prec).at[SLICE_P_ALL].add(
            jnp.matmul(cfg.nmda_ampa_ratio * s_nmda[mem_idx_jnp], W_MP_eff, precision=prec)
        )
        g_gaba = jnp.matmul(s_gaba, W_GABA, precision=prec)

        g_ampa_eff = cfg.g_AMPA * g_ampa
        if cfg.mg_mode == "brunel_wang_2001":
            mg_block = 1.0 / (1.0 + (1.0 / 3.57) * jnp.exp(-0.062 * v))
        elif cfg.mg_mode == "wacongne_m04_mM":
            mg_block = 1.0 / (1.0 + 1.0 * jnp.exp(-0.062 * v / 3.57))
        else:
            mg_block = 1.0 / (1.0 + cfg.mg_conc * jnp.exp(-0.062 * v / 3.57))
        g_nmda_eff = nmda_sc * cfg.g_NMDA * mg_block * g_nmda
        g_gaba_eff = cfg.g_GABA * g_gaba

        I_AMPA = g_ampa_eff * (cfg.V_E - v)
        I_NMDA = g_nmda_eff * (cfg.V_E - v)
        I_GABA = g_gaba_eff * (cfg.V_I - v)
        G_syn = g_ampa_eff + g_nmda_eff + g_gaba_eff

        noise = jax.random.normal(k_t, (n_total,), dtype=jnp.float32) * noise_scale
        I_tone = jnp.zeros((n_total,), dtype=jnp.float32)
        I_tone = I_tone.at[SLICE_I_A].set(tone_t[0])
        I_tone = I_tone.at[SLICE_I_B].set(tone_t[1])

        I_syn = I_AMPA + I_NMDA + I_GABA + noise + I_tone
        v_n, u_n, spk = izhikevich_step(v, u, I_syn, a, b, c, d, dt, G_syn=G_syn)

        spk_e = jnp.where(is_inh, 0.0, spk)
        spk_i = jnp.where(is_inh, spk, 0.0)
        s_ampa_n, s_gaba_n, x_nmda_n, s_nmda_n = single_receptor_step(
            s_ampa, s_gaba, x_nmda, s_nmda, spk_e, spk_i, cfg
        )

        if cfg.ca_tau_ms > 0.0:
            ca_tr_n = ca_tr * jnp.exp(-dt / cfg.ca_tau_ms) + I_NMDA[_P_IDX_JNP]
        else:
            ca_tr_n = ca_tr
        if plasticity_on:
            spk_m = spk[mem_idx_jnp]
            spk_p = spk[_P_IDX_JNP]
            pre_tr_n = jnp.where(spk_m > 0.0, 1.0, pre_tr * decay_stdp)
            post_tr_n = jnp.where(spk_p > 0.0, 1.0, post_tr * decay_stdp)
            i_ca_src = ca_tr_n if cfg.ca_tau_ms > 0.0 else I_NMDA[_P_IDX_JNP]
            I_ca = cfg.ca_scale * i_ca_src
            drive_ca = cfg.c_p * (I_ca - cfg.Th_Ca)
            dw_post = jnp.outer(pre_tr_n, drive_ca * spk_p)
            if cfg.m08_mode == "literal_sym":
                dw_pre = jnp.outer(spk_m, drive_ca * post_tr_n - cfg.c_d)
            elif cfg.m08_mode == "causal_only":
                dw_pre = jnp.outer(spk_m, jnp.full_like(post_tr_n, -cfg.c_d))
            else:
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
            jnp.mean(v[sl_m_a_e]),
            spk[sl_m_a_e] if record_delay_line else jnp.zeros((1,), dtype=jnp.float32),
            v if record_fig3_traces else jnp.zeros((1,), dtype=jnp.float32),
            spk if record_fig3_traces else jnp.zeros((1,), dtype=jnp.float32),
        )
        return (v_n, u_n, s_ampa_n, s_gaba_n, x_nmda_n, s_nmda_n, W_MP_n, pre_tr_n, post_tr_n, ca_tr_n), rec

    carry0 = (v0, u0, z0, z0, z0, z0, W_MP0, pre_tr0, post_tr0, ca_tr0)
    carry_end, recs = jax.lax.scan(step, carry0, (tone_schedule, keys))
    return carry_end[6], recs


_simulate_scan_vmap = jax.jit(
    jax.vmap(
        _simulate_scan,
        in_axes=(None, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, None, None, None, None, None),
    ),
    static_argnames=("cfg", "plasticity_on", "record_delay_line", "record_fig3_traces"),
)


def simulate_protocol(
    cfg: WacongneConfig,
    net: dict[str, Any],
    tone_schedule: jax.Array,
    *,
    plasticity_on: bool = True,
    nmda_scale: float = 1.0,
    seed: int = 0,
    record_delay_line: bool = False,
    record_fig3_traces: bool = False,
) -> dict[str, Any]:
    """Run the 1,320-neuron Wacongne (2012) network on ``tone_schedule``."""
    n_steps = int(tone_schedule.shape[0])
    dt = cfg.dt_ms
    key0 = jax.random.PRNGKey(seed)
    keys = jax.random.split(key0, n_steps)

    noise_scale = net["noise_std"] / jnp.sqrt(jnp.asarray(dt, dtype=jnp.float32))
    mem_idx_jnp = jnp.asarray(_layout(cfg)[-1])
    W_AMPA0 = net["W_AMPA"]
    W_NMDA0 = net["W_NMDA"]
    W_MP0 = W_AMPA0[jnp.ix_(mem_idx_jnp, _P_IDX_JNP)]
    W_AMPA_fixed = W_AMPA0.at[jnp.ix_(mem_idx_jnp, _P_IDX_JNP)].set(0.0)
    W_NMDA_fixed = W_NMDA0.at[jnp.ix_(mem_idx_jnp, _P_IDX_JNP)].set(0.0)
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
        bool(record_fig3_traces),
    )
    (
        r_IA, r_IB, r_DA, r_DB, r_PA, r_PB,
        i_ampa_PA, i_nmda_PA, i_ampa_PB, i_nmda_PB,
        i_ampa_DA, i_nmda_DA, i_gaba_DA, i_ampa_DB, i_nmda_DB, i_gaba_DB,
        v_MA_mean, spk_MA, v_all, spk_all,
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
    if record_fig3_traces:
        out["v_all"] = np.asarray(v_all)
        out["spk_all"] = np.asarray(spk_all)
    return out


def simulate_protocol_batch(
    cfg: WacongneConfig,
    nets: list[dict[str, Any]],
    tone_schedule: jax.Array,
    *,
    plasticity_on: bool = True,
    nmda_scale: float = 1.0,
    seeds: list[int] | None = None,
) -> list[dict[str, Any]]:
    """Run ``n_seeds`` networks in parallel via ``jax.vmap`` on GPU/CPU."""
    n_batch = len(nets)
    if seeds is None:
        seeds = list(range(n_batch))
    n_steps = int(tone_schedule.shape[0])
    dt = cfg.dt_ms
    keys_b = jnp.stack([jax.random.split(jax.random.PRNGKey(s), n_steps) for s in seeds], axis=0)
    noise_b = jnp.stack(
        [n["noise_std"] / jnp.sqrt(jnp.asarray(dt, dtype=jnp.float32)) for n in nets], axis=0
    )
    mem_idx_jnp = jnp.asarray(_layout(cfg)[-1])
    W_MP0_b = jnp.stack([n["W_AMPA"][jnp.ix_(mem_idx_jnp, _P_IDX_JNP)] for n in nets], axis=0)
    W_AMPA_f_b = jnp.stack(
        [n["W_AMPA"].at[jnp.ix_(mem_idx_jnp, _P_IDX_JNP)].set(0.0) for n in nets], axis=0
    )
    W_NMDA_f_b = jnp.stack(
        [n["W_NMDA"].at[jnp.ix_(mem_idx_jnp, _P_IDX_JNP)].set(0.0) for n in nets], axis=0
    )
    W_MP_b, recs_b = _simulate_scan_vmap(
        tone_schedule,
        keys_b,
        jnp.stack([n["a"] for n in nets], axis=0),
        jnp.stack([n["b"] for n in nets], axis=0),
        jnp.stack([n["c"] for n in nets], axis=0),
        jnp.stack([n["d"] for n in nets], axis=0),
        jnp.stack([n["is_inh"] for n in nets], axis=0),
        noise_b,
        W_AMPA_f_b,
        W_NMDA_f_b,
        jnp.stack([n["W_GABA"] for n in nets], axis=0),
        W_MP0_b,
        jnp.stack([n["M_P_mask"] for n in nets], axis=0),
        jnp.asarray(nmda_scale, dtype=jnp.float32),
        cfg,
        bool(plasticity_on),
        False,
        False,
    )
    (
        r_IA, r_IB, r_DA, r_DB, r_PA, r_PB,
        i_ampa_PA, i_nmda_PA, i_ampa_PB, i_nmda_PB,
        i_ampa_DA, i_nmda_DA, i_gaba_DA, i_ampa_DB, i_nmda_DB, i_gaba_DB,
        v_MA_mean, _, _, _,
    ) = recs_b
    results: list[dict[str, Any]] = []
    for i in range(n_batch):
        results.append(
            {
                "rate_I_A": np.asarray(r_IA[i]) * (1000.0 / dt),
                "rate_I_B": np.asarray(r_IB[i]) * (1000.0 / dt),
                "rate_D_A": np.asarray(r_DA[i]) * (1000.0 / dt),
                "rate_D_B": np.asarray(r_DB[i]) * (1000.0 / dt),
                "rate_P_A": np.asarray(r_PA[i]) * (1000.0 / dt),
                "rate_P_B": np.asarray(r_PB[i]) * (1000.0 / dt),
                "I_AMPA_P_A": np.asarray(i_ampa_PA[i]),
                "I_NMDA_P_A": np.asarray(i_nmda_PA[i]),
                "I_AMPA_P_B": np.asarray(i_ampa_PB[i]),
                "I_NMDA_P_B": np.asarray(i_nmda_PB[i]),
                "I_AMPA_D_A": np.asarray(i_ampa_DA[i]),
                "I_NMDA_D_A": np.asarray(i_nmda_DA[i]),
                "I_GABA_D_A": np.asarray(i_gaba_DA[i]),
                "I_AMPA_D_B": np.asarray(i_ampa_DB[i]),
                "I_NMDA_D_B": np.asarray(i_nmda_DB[i]),
                "I_GABA_D_B": np.asarray(i_gaba_DB[i]),
                "v_M_A_E_mean": np.asarray(v_MA_mean[i]),
                "W_MP_final": np.asarray(W_MP_b[i]),
            }
        )
    return results


def with_learned_weights(
    net: dict[str, Any], W_MP: np.ndarray, nmda_ampa_ratio: float = 0.2
) -> dict[str, Any]:
    """Return a copy of ``net`` with ``M_E -> P`` weights set to ``W_MP``."""
    out = dict(net)
    W_AMPA = np.array(net["W_AMPA"], copy=True)
    W_NMDA = np.array(net["W_NMDA"], copy=True)
    n_mem_e = int(W_MP.shape[0]) // 2
    n_mem_i = n_mem_e // 4
    sl_a = slice(320, 320 + n_mem_e)
    sl_b = slice(320 + n_mem_e + n_mem_i, 320 + 2 * n_mem_e + n_mem_i)
    mem_idx = np.concatenate([np.arange(sl_a.start, sl_a.stop), np.arange(sl_b.start, sl_b.stop)])
    W_AMPA[np.ix_(mem_idx, P_INDICES)] = W_MP
    W_NMDA[np.ix_(mem_idx, P_INDICES)] = nmda_ampa_ratio * W_MP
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
            t_crit = float(stats.t.ppf(0.975, df=n - 1))
            se = sd_diff / float(np.sqrt(n))
            ci_lo = float(np.mean(diff) - t_crit * se)
            ci_hi = float(np.mean(diff) + t_crit * se)
        except Exception:
            p_f = float("nan")
            ci_lo = float("nan")
            ci_hi = float("nan")
    else:
        p_f = float("nan")
        ci_lo = float("nan")
        ci_hi = float("nan")
    return {
        "n": int(n),
        "mean_a": float(np.mean(xa)),
        "sd_a": float(np.std(xa, ddof=1)) if n > 1 else 0.0,
        "mean_b": float(np.mean(xb)),
        "sd_b": float(np.std(xb, ddof=1)) if n > 1 else 0.0,
        "mean_diff": float(np.mean(diff)),
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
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


def _downsample_2ms(arr: np.ndarray, dt_ms: float) -> np.ndarray:
    step = max(1, int(round(2.0 / dt_ms)))
    n = (arr.shape[0] // step) * step
    return np.round(np.mean(arr[:n].reshape(-1, step), axis=1), 5)


def _bin_rate_10ms(arr: np.ndarray, dt_ms: float) -> np.ndarray:
    step = max(1, int(round(10.0 / dt_ms)))
    n = (arr.shape[0] // step) * step
    return np.round(np.mean(arr[:n].reshape(-1, step), axis=1), 4)


def _extract_epoch_bundle(
    res: dict[str, Any], onsets_ms: list[float], win_ms: tuple[float, float], dt_ms: float
) -> dict[str, np.ndarray]:
    """Extract 2ms-binned currents & 10ms-binned firing rates for all A/B layers."""
    out: dict[str, np.ndarray] = {}
    for k in (
        "I_AMPA_P_A", "I_NMDA_P_A", "I_AMPA_P_B", "I_NMDA_P_B",
        "I_AMPA_D_A", "I_NMDA_D_A", "I_GABA_D_A",
        "I_AMPA_D_B", "I_NMDA_D_B", "I_GABA_D_B",
    ):
        out[k] = _downsample_2ms(_mean_epoch_trace(res[k], onsets_ms, win_ms, dt_ms), dt_ms)
    for k in ("rate_I_A", "rate_I_B", "rate_D_A", "rate_D_B", "rate_P_A", "rate_P_B"):
        out[k] = _bin_rate_10ms(_mean_epoch_trace(res[k], onsets_ms, win_ms, dt_ms), dt_ms)
    return out


def _average_bundles(bundles: list[dict[str, np.ndarray]]) -> dict[str, list[float]]:
    keys = bundles[0].keys()
    return {k: np.round(np.mean(np.stack([b[k] for b in bundles], axis=0), axis=0), 5).tolist() for k in keys}


def run_c2_weber_delay_line_control(cfg: WacongneConfig, n_trials: int = 10) -> dict[str, Any]:
    """Calibration C2: delay-line span, rest Vm, and trial-to-trial Weber-law SD."""
    n_mem_e, _, _, _, _, _, _, _ = _layout(cfg)
    net = build_network(cfg, seed=0)
    n_steps = int(round((150.0 + 4.5 * cfg.n_mem_groups) / cfg.dt_ms))
    sched = make_tone_schedule(n_steps, cfg.dt_ms, [(50.0, "A")], cfg.tone_amp, cfg.tone_dur_ms)
    groups = [(20, 24), (100, 104), (200, 204), (300, 304), (360, 364), (392, 396)]
    if n_mem_e >= 540:
        groups.extend([(440, 444), (480, 484), (532, 536)])
    lats: dict[str, list[float]] = {f"g{lo}": [] for lo, _ in groups}
    rest_spks, rest_vs = [], []
    spk_example = None
    v_example = None
    for s in range(n_trials):
        res = simulate_protocol(cfg, net, sched, plasticity_on=False, seed=s, record_delay_line=True)
        sm = res["spk_M_A_E"]
        rest_spks.append(float(np.mean(sm[:80, :])))
        rest_vs.append(float(np.mean(res["v_M_A_E_mean"][:80])))
        if s == 0:
            ti, ni = np.where(sm > 0.0)
            spk_example = {"t_ms": np.round(ti * cfg.dt_ms, 2).tolist(), "neuron": ni.tolist()}
            v_example = np.round(res["v_M_A_E_mean"], 3).tolist()
        for lo, hi in groups:
            ti, _ = np.where(sm[:, lo:hi] > 0.0)
            if ti.size > 0:
                lats[f"g{lo}"].append(float(np.median(ti) * cfg.dt_ms - 50.0))
    summary = {
        k: {
            "mean_ms": float(np.mean(v)),
            "sd_ms": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
        }
        for k, v in lats.items()
    }
    return {
        "n_trials": n_trials,
        "rest_spk_mean": float(np.mean(rest_spks)),
        "rest_v_mean_mV": float(np.mean(rest_vs)),
        "stage_latency_stats": summary,
        "spk_example": spk_example,
        "v_example": v_example,
    }


def run_fig3_oddball_snapshot(cfg: WacongneConfig, seed: int = 0) -> dict[str, Any]:
    """Reproduce Fig. 3 (150 ms SOA oddball raster + mean Vm for M, P, D, I in both columns)."""
    n_std = 20
    soa_ms = 150.0
    events = [(50.0 + i * soa_ms, "A") for i in range(n_std)]
    t_std = 50.0 + (n_std - 1) * soa_ms  # last A standard
    t_dev = t_std + soa_ms  # deviant B 150 ms later
    events.append((t_dev, "B"))
    n_steps = int(round((t_dev + 120.0) / cfg.dt_ms))
    sched = make_tone_schedule(n_steps, cfg.dt_ms, events, cfg.tone_amp, cfg.tone_dur_ms)
    net = build_network(cfg, seed=seed)
    res = simulate_protocol(
        cfg, net, sched, plasticity_on=True, nmda_scale=1.0, seed=seed, record_fig3_traces=True
    )
    k0 = int(round((t_std - 50.0) / cfg.dt_ms))
    k1 = int(round((t_std + 240.0) / cfg.dt_ms))
    v_win = res["v_all"][k0:k1]  # (580, 1320)
    t_rel_ms = (-50.0 + np.arange(v_win.shape[0]) * cfg.dt_ms).astype(np.float32)

    def _pop_panel(sl: slice, max_n: int | None = None) -> dict[str, Any]:
        sub = v_win[:, sl]
        mean_v = np.round(np.mean(sub, axis=1), 2).tolist()
        if max_n is not None and sub.shape[1] > max_n:
            idx = np.linspace(0, sub.shape[1] - 1, max_n, dtype=int)
            sub_ds = sub[::2, idx].T
        else:
            sub_ds = sub[::2, :].T
        return {
            "v_img": np.round(np.clip(sub_ds, -80.0, -20.0), 1).tolist(),
            "mean_v": mean_v,
        }

    _, _, _, sl_m_a_e, _, sl_m_b_e, _, _ = _layout(cfg)
    return {
        "t_rel_ms": np.round(t_rel_ms, 2).tolist(),
        "t_img_ms": np.round(t_rel_ms[::2], 2).tolist(),
        "A": {
            "M": _pop_panel(sl_m_a_e, max_n=200),
            "P": _pop_panel(SLICE_P_A),
            "D": _pop_panel(SLICE_D_A),
            "I": _pop_panel(SLICE_I_A),
        },
        "B": {
            "M": _pop_panel(sl_m_b_e, max_n=200),
            "P": _pop_panel(SLICE_P_B),
            "D": _pop_panel(SLICE_D_B),
            "I": _pop_panel(SLICE_I_B),
        },
    }


def run_fig7_omission_study(
    cfg: WacongneConfig,
    n_seeds: int = 8,
    n_train_pairs: int = 60,
    n_test_pairs: int = 80,
    isi_ms: float = 150.0,
    pair_soa_ms: float = 550.0,
) -> dict[str, Any]:
    """Reproduce Fig. 7 (AB omission vs A-only control, n=8) + NMDA learning/expression blockade."""
    dt = cfg.dt_ms
    rng_seq = np.random.default_rng(700)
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

    nets0 = [build_network(cfg, seed=100 + s) for s in range(n_seeds)]
    res_tr_list = simulate_protocol_batch(
        cfg, nets0, sched_train, plasticity_on=True, nmda_scale=1.0, seeds=[200 + s for s in range(n_seeds)]
    )
    nets_ab = [
        with_learned_weights(nets0[s], res_tr_list[s]["W_MP_final"], cfg.nmda_ampa_ratio) for s in range(n_seeds)
    ]
    res_ab_list = simulate_protocol_batch(
        cfg, nets_ab, sched_test_ab, plasticity_on=False, nmda_scale=1.0, seeds=[300 + s for s in range(n_seeds)]
    )
    res_tr_a_list = simulate_protocol_batch(
        cfg, nets0, sched_test_aonly, plasticity_on=True, nmda_scale=1.0, seeds=[400 + s for s in range(n_seeds)]
    )
    nets_a = [
        with_learned_weights(nets0[s], res_tr_a_list[s]["W_MP_final"], cfg.nmda_ampa_ratio) for s in range(n_seeds)
    ]
    res_a_list = simulate_protocol_batch(
        cfg, nets_a, sched_test_aonly, plasticity_on=False, nmda_scale=1.0, seeds=[500 + s for s in range(n_seeds)]
    )
    res_expr_list = simulate_protocol_batch(
        cfg, nets_ab, sched_test_ab, plasticity_on=False, nmda_scale=0.1, seeds=[300 + s for s in range(n_seeds)]
    )
    res_tr_nmda_list = simulate_protocol_batch(
        cfg, nets0, sched_train, plasticity_on=True, nmda_scale=0.1, seeds=[200 + s for s in range(n_seeds)]
    )
    nets_learn_blk = [
        with_learned_weights(nets0[s], res_tr_nmda_list[s]["W_MP_final"], cfg.nmda_ampa_ratio)
        for s in range(n_seeds)
    ]
    res_learn_blk_list = simulate_protocol_batch(
        cfg, nets_learn_blk, sched_test_ab, plasticity_on=False, nmda_scale=1.0, seeds=[300 + s for s in range(n_seeds)]
    )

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
    ab_bundles, omit_bundles, aonly_bundles = [], [], []
    win = (-100.0, 400.0)  # A at t=100ms, expected B at t=250ms -> 0..500 ms

    n_mem_e, _, _, _, _, _, _, _ = _layout(cfg)
    for s in range(n_seeds):
        res_tr = res_tr_list[s]
        res_ab = res_ab_list[s]
        res_a = res_a_list[s]
        res_expr = res_expr_list[s]
        res_tr_nmda = res_tr_nmda_list[s]
        res_learn_blk = res_learn_blk_list[s]

        metrics["ctrl_w_ma_pb"].append(float(np.mean(res_tr["W_MP_final"][:n_mem_e, 40:])))
        metrics["learn_nmda_w_ma_pb"].append(float(np.mean(res_tr_nmda["W_MP_final"][:n_mem_e, 40:])))

        def win_mean(arr: np.ndarray, onsets: list[float], lo: float = 150.0, hi: float = 250.0) -> float:
            return float(np.mean([float(np.mean(arr[_epoch_slice(t0, lo, hi, dt)])) for t0 in onsets]))

        metrics["omit_PB_rate"].append(win_mean(res_ab["rate_P_B"], omit_a_onsets))
        metrics["aonly_PB_rate"].append(win_mean(res_a["rate_P_B"], omit_a_onsets))
        metrics["omit_PB_ampa"].append(win_mean(res_ab["I_AMPA_P_B"], omit_a_onsets))
        metrics["aonly_PB_ampa"].append(win_mean(res_a["I_AMPA_P_B"], omit_a_onsets))
        metrics["omit_PB_nmda"].append(win_mean(res_ab["I_NMDA_P_B"], omit_a_onsets))
        metrics["aonly_PB_nmda"].append(win_mean(res_a["I_NMDA_P_B"], omit_a_onsets))
        metrics["omit_DB_gaba"].append(win_mean(res_ab["I_GABA_D_B"], omit_a_onsets))
        metrics["aonly_DB_gaba"].append(win_mean(res_a["I_GABA_D_B"], omit_a_onsets))
        metrics["omit_DB_rate"].append(win_mean(res_ab["rate_D_B"], omit_a_onsets, 150.0, 220.0))
        metrics["std_DB_rate"].append(win_mean(res_ab["rate_D_B"], std_a_onsets[: len(omit_a_onsets)], 150.0, 220.0))
        metrics["expr_nmda_omit_PB_ampa"].append(win_mean(res_expr["I_AMPA_P_B"], omit_a_onsets))
        metrics["expr_nmda_omit_PB_rate"].append(win_mean(res_expr["rate_P_B"], omit_a_onsets))
        metrics["learn_nmda_omit_PB_ampa"].append(win_mean(res_learn_blk["I_AMPA_P_B"], omit_a_onsets))
        metrics["learn_nmda_omit_PB_rate"].append(win_mean(res_learn_blk["rate_P_B"], omit_a_onsets))

        ab_bundles.append(_extract_epoch_bundle(res_ab, std_a_onsets, win, dt))
        omit_bundles.append(_extract_epoch_bundle(res_ab, omit_a_onsets, win, dt))
        aonly_bundles.append(_extract_epoch_bundle(res_a, omit_a_onsets, win, dt))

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
        "traces": {
            "ab_present": _average_bundles(ab_bundles),
            "ab_omit": _average_bundles(omit_bundles),
            "aonly_ctrl": _average_bundles(aonly_bundles),
        },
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


STANDARD_SELECTIONS = ("early", "time_matched")


def select_standards(std_idx: list[int], dev_idx: list[int], n: int, mode: str = "early") -> list[int]:
    """Pick ``n`` standard trial indices to compare with the deviants.

    ``"early"`` is the first ``n`` standards (the selection that produced the
    earlier receipts); it mixes learning stage with condition, because the
    deviants span the whole run. ``"time_matched"`` gives each deviant, in
    order, its nearest unused standard, and goes round again until ``n`` are
    taken, so the chosen standards follow the deviants through the run.
    Returns a sorted list; a pool shorter than ``n`` is returned whole.
    """
    if mode not in STANDARD_SELECTIONS:
        raise ValueError(f"standard_selection must be one of {STANDARD_SELECTIONS}, got {mode!r}")
    if mode == "early":
        return list(std_idx[:n])
    free = sorted(std_idx)
    if n >= len(free):
        return free
    if not dev_idx:
        return free[:n]
    chosen: list[int] = []
    devs = sorted(dev_idx)
    while len(chosen) < n and free:
        for d in devs:
            if len(chosen) >= n or not free:
                break
            j = min(range(len(free)), key=lambda k: (abs(free[k] - d), free[k]))
            chosen.append(free.pop(j))
    return sorted(chosen)


def _empirical_transitions(seq: list[str], max_dt_ms: float = 440.0, soa_ms: float = 200.0) -> dict[str, list[float]]:
    """Compute empirical P(Y(t) | X(t-dt)) across 0..max_dt_ms in 2 ms bins for Fig. 4."""
    bins = np.arange(0.0, max_dt_ms, 2.0)
    out: dict[str, list[float]] = {}
    for x in ("A", "B"):
        for y in ("A", "B"):
            prof = np.zeros_like(bins)
            for k in (1, 2):
                dt_k = k * soa_ms
                if dt_k < max_dt_ms:
                    cnt_x = sum(1 for i in range(k, len(seq)) if seq[i - k] == x)
                    cnt_xy = sum(1 for i in range(k, len(seq)) if seq[i - k] == x and seq[i] == y)
                    prob = cnt_xy / max(1, cnt_x)
                    mask = (bins >= dt_k - 15.0) & (bins <= dt_k + 15.0)
                    prof[mask] = prob
            out[f"{x}_to_{y}"] = np.round(prof, 4).tolist()
    return out


def run_fig2_fig4_oddball_study(
    cfg: WacongneConfig,
    n_seeds: int = 5,
    n_tones: int = 240,
    soa_ms: float = 200.0,
    standard_selection: str = "early",
) -> dict[str, Any]:
    """Reproduce Figs. 2 & 4 (5/10/20/30% oddball, full 0-250ms traces, 4x4 W_MP, NMDA block).

    ``standard_selection`` ``"early"`` keeps the first standards (old receipts);
    ``"time_matched"`` takes standards beside the deviants (``select_standards``).
    """
    dt = cfg.dt_ms
    probs = (0.05, 0.10, 0.20, 0.30)
    out_probs: dict[str, Any] = {}
    w_mp_by_prob: dict[str, dict[str, list[float]]] = {}
    emp_trans_by_prob: dict[str, dict[str, list[float]]] = {}
    nmda_blk_ratio: list[float] = []
    win = (-100.0, 150.0)  # tone at t=100ms -> 0..250ms matching Fig. 2

    for p in probs:
        p_key = f"{int(round(p * 100))}pct"
        dev_DB_rates, std_DA_rates = [], []
        dev_PB_nmda, std_PA_nmda = [], []
        smmn_col_nmda, smmn_layer_nmda = [], []
        std_bundles, dev_bundles, w_mp_list = [], [], []

        seq, std_idx, dev_idx = _generate_oddball_sequence(n_tones, p, seed=800 + int(p * 100))
        emp_trans_by_prob[p_key] = _empirical_transitions(seq, max_dt_ms=440.0, soa_ms=soa_ms)
        events = [(50.0 + i * soa_ms, tok) for i, tok in enumerate(seq)]
        n_steps = int(round((50.0 + n_tones * soa_ms + 200.0) / dt))
        sched = make_tone_schedule(n_steps, dt, events, cfg.tone_amp, cfg.tone_dur_ms)
        dev_onsets = [50.0 + i * soa_ms for i in dev_idx]
        std_pick = select_standards(std_idx, dev_idx, max(len(dev_idx) * 2, 20), standard_selection)
        std_onsets = [50.0 + i * soa_ms for i in std_pick]

        nets0 = [build_network(cfg, seed=200 + s) for s in range(n_seeds)]
        res_list = simulate_protocol_batch(
            cfg, nets0, sched, plasticity_on=True, nmda_scale=1.0, seeds=[300 + s for s in range(n_seeds)]
        )
        if abs(p - 0.10) < 1e-6:
            nets_l = [
                with_learned_weights(nets0[s], res_list[s]["W_MP_final"], cfg.nmda_ampa_ratio) for s in range(n_seeds)
            ]
            res_blk_list = simulate_protocol_batch(
                cfg, nets_l, sched, plasticity_on=False, nmda_scale=0.1, seeds=[300 + s for s in range(n_seeds)]
            )
        else:
            res_blk_list = []

        for s in range(n_seeds):
            res = res_list[s]
            w_mp_list.append(res["W_MP_final"])
            dev_r = float(np.mean([np.mean(res["rate_D_B"][_epoch_slice(t0, 0.0, 60.0, dt)]) for t0 in dev_onsets]))
            std_r = float(np.mean([np.mean(res["rate_D_A"][_epoch_slice(t0, 0.0, 60.0, dt)]) for t0 in std_onsets]))
            dev_n = float(np.mean([np.mean(res["I_NMDA_P_B"][_epoch_slice(t0, 10.0, 120.0, dt)]) for t0 in dev_onsets]))
            std_n = float(np.mean([np.mean(res["I_NMDA_P_A"][_epoch_slice(t0, 10.0, 120.0, dt)]) for t0 in std_onsets]))
            p_layer_nmda = res["I_NMDA_P_A"] + res["I_NMDA_P_B"]
            dev_ln = float(np.mean([np.mean(p_layer_nmda[_epoch_slice(t0, 10.0, 120.0, dt)]) for t0 in dev_onsets]))
            std_ln = float(np.mean([np.mean(p_layer_nmda[_epoch_slice(t0, 10.0, 120.0, dt)]) for t0 in std_onsets]))

            dev_DB_rates.append(dev_r)
            std_DA_rates.append(std_r)
            dev_PB_nmda.append(dev_n)
            std_PA_nmda.append(std_n)
            smmn_col_nmda.append(dev_n - std_n)
            smmn_layer_nmda.append(dev_ln - std_ln)
            std_bundles.append(_extract_epoch_bundle(res, std_onsets, win, dt))
            dev_bundles.append(_extract_epoch_bundle(res, dev_onsets, win, dt))

            if res_blk_list:
                res_blk = res_blk_list[s]
                dev_n_blk = float(
                    np.mean([np.mean(res_blk["I_NMDA_P_B"][_epoch_slice(t0, 10.0, 120.0, dt)]) for t0 in dev_onsets])
                )
                nmda_blk_ratio.append(1.0 - dev_n_blk / max(1e-9, dev_n))

        n_mem_e, _, _, _, _, _, _, _ = _layout(cfg)
        w_mean = np.mean(np.stack(w_mp_list, axis=0), axis=0)
        w_mp_by_prob[p_key] = {
            "A_to_A": np.round(np.mean(w_mean[:n_mem_e, :40], axis=1), 5).tolist(),
            "A_to_B": np.round(np.mean(w_mean[:n_mem_e, 40:], axis=1), 5).tolist(),
            "B_to_A": np.round(np.mean(w_mean[n_mem_e:, :40], axis=1), 5).tolist(),
            "B_to_B": np.round(np.mean(w_mean[n_mem_e:, 40:], axis=1), 5).tolist(),
        }
        out_probs[p_key] = {
            "stats_D_rate": _paired_stats(dev_DB_rates, std_DA_rates),
            "stats_P_nmda": _paired_stats(dev_PB_nmda, std_PA_nmda),
            "smmn_nmda_mean": float(np.mean(smmn_col_nmda)),
            "smmn_nmda_sd": float(np.std(smmn_col_nmda, ddof=1)) if n_seeds > 1 else 0.0,
            "smmn_layer_nmda_mean": float(np.mean(smmn_layer_nmda)),
            "smmn_layer_nmda_sd": float(np.std(smmn_layer_nmda, ddof=1)) if n_seeds > 1 else 0.0,
            "traces_std": _average_bundles(std_bundles),
            "traces_dev": _average_bundles(dev_bundles),
        }

    return {
        "n_seeds": n_seeds,
        "standard_selection": standard_selection,
        "by_prob": out_probs,
        "expr_nmda_oddball_reduction_frac": float(np.mean(nmda_blk_ratio)),
        "w_mp_by_prob": w_mp_by_prob,
        "empirical_transitions_by_prob": emp_trans_by_prob,
    }


def run_fig5_alternating_study(
    cfg: WacongneConfig,
    n_seeds: int = 5,
    n_tones: int = 240,
    isi_ms: float = 200.0,
    standard_selection: str = "early",
) -> dict[str, Any]:
    """Reproduce Fig. 5 (alternating ABAB... with rare AAA repetition, full 0-500ms traces).

    ``standard_selection`` is as in ``run_fig2_fig4_oddball_study``; the
    repeats play the deviants.
    """
    dt = cfg.dt_ms
    seq = ["A" if i % 2 == 0 else "B" for i in range(n_tones)]
    rep_idx = list(range(41, n_tones - 4, 24))
    for idx in rep_idx:
        seq[idx] = "A"
    alt_idx = [
        i for i in range(42, n_tones - 2, 2)
        if i not in rep_idx and (i - 1) not in rep_idx and (i + 1) not in rep_idx
    ]

    events = [(50.0 + i * isi_ms, tok) for i, tok in enumerate(seq)]
    n_steps = int(round((50.0 + n_tones * isi_ms + 250.0) / dt))
    sched = make_tone_schedule(n_steps, dt, events, cfg.tone_amp, cfg.tone_dur_ms)
    nets0 = [build_network(cfg, seed=300 + s) for s in range(n_seeds)]
    res_list = simulate_protocol_batch(
        cfg, nets0, sched, plasticity_on=True, nmda_scale=1.0, seeds=[400 + s for s in range(n_seeds)]
    )

    rep_onsets = [50.0 + i * isi_ms for i in rep_idx]
    alt_pick = select_standards(alt_idx, rep_idx, len(rep_idx) * 2, standard_selection)
    alt_onsets = [50.0 + i * isi_ms for i in alt_pick]
    # Pair-onset (previous tone A) for full 0..500ms Fig. 5 plot (tone1 at 100ms, tone2 at 100+isi)
    rep_pair_onsets = [50.0 + (i - 1) * isi_ms for i in rep_idx]
    alt_pair_onsets = [50.0 + (i - 1) * isi_ms for i in alt_pick]
    win = (-100.0, 400.0)

    rep_DA_rates, alt_DA_rates, rep_PA_nmda, alt_PA_nmda = [], [], [], []
    freq_bundles, rare_bundles = [], []
    for s in range(n_seeds):
        res = res_list[s]
        rep_DA_rates.append(float(np.mean([np.mean(res["rate_D_A"][_epoch_slice(t0, 0.0, 60.0, dt)]) for t0 in rep_onsets])))
        alt_DA_rates.append(float(np.mean([np.mean(res["rate_D_A"][_epoch_slice(t0, 0.0, 60.0, dt)]) for t0 in alt_onsets])))
        rep_PA_nmda.append(float(np.mean([np.mean(res["I_NMDA_P_A"][_epoch_slice(t0, 10.0, 120.0, dt)]) for t0 in rep_onsets])))
        alt_PA_nmda.append(float(np.mean([np.mean(res["I_NMDA_P_A"][_epoch_slice(t0, 10.0, 120.0, dt)]) for t0 in alt_onsets])))
        freq_bundles.append(_extract_epoch_bundle(res, alt_pair_onsets, win, dt))
        rare_bundles.append(_extract_epoch_bundle(res, rep_pair_onsets, win, dt))

    return {
        "n_seeds": n_seeds,
        "isi_ms": isi_ms,
        "standard_selection": standard_selection,
        "stats_D_A_rate": _paired_stats(rep_DA_rates, alt_DA_rates),
        "stats_P_A_nmda": _paired_stats(rep_PA_nmda, alt_PA_nmda),
        "traces_freq": _average_bundles(freq_bundles),
        "traces_rare": _average_bundles(rare_bundles),
    }


def run_fig6_local_global_study(cfg: WacongneConfig, n_seeds: int = 5) -> dict[str, Any]:
    """Reproduce Fig. 6 (local-global AAAAB blindness: 20 AAAAB + 100 test sequences)."""
    dt = cfg.dt_ms
    rng = np.random.default_rng(600)
    test_types = ["AAAAB"] * 70 + ["AAAAA"] * 20 + ["AAAA"] * 10
    rng.shuffle(test_types)
    all_seqs = ["AAAAB"] * 20 + list(test_types)

    events: list[tuple[float, str]] = []
    aaaab_seq_onsets, aaaaa_seq_onsets = [], []
    aaaab_t5, aaaab_t24, aaaaa_t5, aaaa_omit_t5 = [], [], [], []
    for idx, seq_str in enumerate(all_seqs):
        t_seq = 50.0 + idx * 1200.0
        for j, ch in enumerate(seq_str):
            events.append((t_seq + j * 150.0, ch))
        if idx >= 20:
            if seq_str == "AAAAB":
                aaaab_seq_onsets.append(t_seq)
                aaaab_t5.append(t_seq + 4 * 150.0)
                aaaab_t24.append(t_seq + 2 * 150.0)
            elif seq_str == "AAAAA":
                aaaaa_seq_onsets.append(t_seq)
                aaaaa_t5.append(t_seq + 4 * 150.0)
            else:
                aaaa_omit_t5.append(t_seq + 4 * 150.0)

    n_steps = int(round((50.0 + len(all_seqs) * 1200.0 + 300.0) / dt))
    sched = make_tone_schedule(n_steps, dt, events, cfg.tone_amp, cfg.tone_dur_ms)
    nets0 = [build_network(cfg, seed=500 + s) for s in range(n_seeds)]
    res_list = simulate_protocol_batch(
        cfg, nets0, sched, plasticity_on=True, nmda_scale=1.0, seeds=[600 + s for s in range(n_seeds)]
    )

    aaaab_DB_t5, aaaab_DA_t24, aaaaa_DA_t5, omit_PB_t5 = [], [], [], []
    gstd_bundles, gdev_bundles = [], []
    win = (-100.0, 900.0)  # tones at 100, 250, 400, 550, 700 ms -> 0..1000 ms
    for s in range(n_seeds):
        res = res_list[s]
        aaaab_DB_t5.append(float(np.mean([np.mean(res["rate_D_B"][_epoch_slice(t0, 0.0, 60.0, dt)]) for t0 in aaaab_t5])))
        aaaab_DA_t24.append(float(np.mean([np.mean(res["rate_D_A"][_epoch_slice(t0, 0.0, 60.0, dt)]) for t0 in aaaab_t24])))
        aaaaa_DA_t5.append(float(np.mean([np.mean(res["rate_D_A"][_epoch_slice(t0, 0.0, 60.0, dt)]) for t0 in aaaaa_t5])))
        omit_PB_t5.append(float(np.mean([np.mean(res["rate_P_B"][_epoch_slice(t0, 0.0, 80.0, dt)]) for t0 in aaaa_omit_t5])))
        gstd_bundles.append(_extract_epoch_bundle(res, aaaab_seq_onsets, win, dt))
        gdev_bundles.append(_extract_epoch_bundle(res, aaaaa_seq_onsets, win, dt))

    return {
        "n_seeds": n_seeds,
        "stats_local_blindness_DB_t5_vs_DA_t24": _paired_stats(aaaab_DB_t5, aaaab_DA_t24),
        "stats_global_dev_DA_t5_vs_std_DB_t5": _paired_stats(aaaaa_DA_t5, aaaab_DB_t5),
        "aaaaa_DA_t5_mean": float(np.mean(aaaaa_DA_t5)),
        "aaaa_omit_PB_t5_mean": float(np.mean(omit_PB_t5)),
        "traces_gstd": _average_bundles(gstd_bundles),
        "traces_gdev": _average_bundles(gdev_bundles),
    }


def run_fig8_duration_and_irregularity_study(
    cfg: WacongneConfig,
    n_seeds: int = 5,
    n_trials: int = 120,
) -> dict[str, Any]:
    """Reproduce Fig. 8 (physically identical 150ms sound under Rule 150 vs Rule 200 + irregular ISI)."""
    dt = cfg.dt_ms
    rng = np.random.default_rng(850)
    dev_idx = set()
    cands = list(range(20, n_trials - 1))
    rng.shuffle(cands)
    for idx in cands:
        if len(dev_idx) >= max(5, int(round(0.10 * n_trials))):
            break
        if (idx - 1) not in dev_idx and (idx + 1) not in dev_idx:
            dev_idx.add(idx)

    # Block 1: Rule 150ms (90% 150ms standard, 10% 200ms deviant; ISI=300ms -> trial SOA=500ms)
    events_r150, std_150_a = [], []
    for k in range(n_trials):
        t0 = 50.0 + k * 500.0
        events_r150.append((t0, "A"))
        dur = 200.0 if k in dev_idx else 150.0
        events_r150.append((t0 + dur, "B"))
        if k not in dev_idx and k >= 20 and (k - 1) not in dev_idx:
            std_150_a.append(t0)

    # Block 2: Rule 200ms (90% 200ms standard, 10% 150ms deviant)
    events_r200, dev_150_a = [], []
    for k in range(n_trials):
        t0 = 50.0 + k * 500.0
        events_r200.append((t0, "A"))
        dur = 150.0 if k in dev_idx else 200.0
        events_r200.append((t0 + dur, "B"))
        if k in dev_idx:
            dev_150_a.append(t0)

    n_steps = int(round((50.0 + n_trials * 500.0 + 300.0) / dt))
    sched_r150 = make_tone_schedule(n_steps, dt, events_r150, cfg.tone_amp, cfg.tone_dur_ms)
    sched_r200 = make_tone_schedule(n_steps, dt, events_r200, cfg.tone_amp, cfg.tone_dur_ms)

    # Irregular ISI control vs regular 150ms omission
    events_reg, events_irr, omit_reg_a, omit_irr_a = [], [], [], []
    for k in range(n_trials):
        t0 = 50.0 + k * 500.0
        events_reg.append((t0, "A"))
        events_irr.append((t0, "A"))
        if k in dev_idx:
            omit_reg_a.append(t0)
            omit_irr_a.append(t0)
        else:
            events_reg.append((t0 + 150.0, "B"))
            events_irr.append((t0 + float(rng.uniform(100.0, 250.0)), "B"))
    sched_reg = make_tone_schedule(n_steps, dt, events_reg, cfg.tone_amp, cfg.tone_dur_ms)
    sched_irr = make_tone_schedule(n_steps, dt, events_irr, cfg.tone_amp, cfg.tone_dur_ms)

    nets0 = [build_network(cfg, seed=700 + s) for s in range(n_seeds)]
    res_r150 = simulate_protocol_batch(cfg, nets0, sched_r150, plasticity_on=True, seeds=[800 + s for s in range(n_seeds)])
    res_r200 = simulate_protocol_batch(cfg, nets0, sched_r200, plasticity_on=True, seeds=[850 + s for s in range(n_seeds)])
    res_reg = simulate_protocol_batch(cfg, nets0, sched_reg, plasticity_on=True, seeds=[900 + s for s in range(n_seeds)])
    res_irr = simulate_protocol_batch(cfg, nets0, sched_irr, plasticity_on=True, seeds=[900 + s for s in range(n_seeds)])

    dev_DB_150, std_DB_150, dev_PB_omit200, std_PB_omit200, reg_PB, irr_PB = [], [], [], [], [], []
    r150_bundles, r200_bundles = [], []
    win = (-100.0, 400.0)  # onset A at 100ms, 150ms offset B at 250ms, expected 200ms at 300ms
    for s in range(n_seeds):
        dev_DB_150.append(float(np.mean([np.mean(res_r200[s]["rate_D_B"][_epoch_slice(t0, 150.0, 200.0, dt)]) for t0 in dev_150_a])))
        std_DB_150.append(float(np.mean([np.mean(res_r150[s]["rate_D_B"][_epoch_slice(t0, 150.0, 200.0, dt)]) for t0 in std_150_a[: len(dev_150_a) * 2]])))
        dev_PB_omit200.append(float(np.mean([np.mean(res_r200[s]["I_AMPA_P_B"][_epoch_slice(t0, 190.0, 250.0, dt)]) for t0 in dev_150_a])))
        std_PB_omit200.append(float(np.mean([np.mean(res_r150[s]["I_AMPA_P_B"][_epoch_slice(t0, 190.0, 250.0, dt)]) for t0 in std_150_a[: len(dev_150_a) * 2]])))
        reg_PB.append(float(np.mean([np.mean(res_reg[s]["rate_P_B"][_epoch_slice(t0, 150.0, 220.0, dt)]) for t0 in omit_reg_a])))
        irr_PB.append(float(np.mean([np.mean(res_irr[s]["rate_P_B"][_epoch_slice(t0, 150.0, 220.0, dt)]) for t0 in omit_irr_a])))
        r150_bundles.append(_extract_epoch_bundle(res_r150[s], std_150_a[: len(dev_150_a) * 2], win, dt))
        r200_bundles.append(_extract_epoch_bundle(res_r200[s], dev_150_a, win, dt))

    return {
        "n_seeds": n_seeds,
        "stats_ident150_DB_rule200_vs_rule150": _paired_stats(dev_DB_150, std_DB_150),
        "stats_ident150_late_omit_PB_ampa": _paired_stats(dev_PB_omit200, std_PB_omit200),
        "stats_regular_vs_irregular_PB": _paired_stats(reg_PB, irr_PB),
        "traces_rule150_std150": _average_bundles(r150_bundles),
        "traces_rule200_dev150": _average_bundles(r200_bundles),
    }


def run_fig9_prediction_vs_habituation_study(
    cfg: WacongneConfig,
    n_seeds: int = 5,
    n_pairs: int = 120,
    plasticity_on: bool = True,
    zero_w_mp: bool = False,
    pretrain_ab_pairs: int = 0,
    pretrain_inter_pair_ms: float = 600.0,
) -> dict[str, Any]:
    """Reproduce Fig. 9 critical MEG test: 70% AB, 10% AA, 10% BA, 10% BB (200 ms SOA, 1200 ms inter-pair)."""
    dt = cfg.dt_ms
    n_mem_e, _, _, _, _, _, _, _ = _layout(cfg)
    rng = np.random.default_rng(910)
    n_test = max(10, int(n_pairs) - 20)
    n_rare = max(1, n_test // 10)
    n_ab = n_test - 3 * n_rare
    pair_types = ["AB"] * n_ab + ["AA"] * n_rare + ["BA"] * n_rare + ["BB"] * n_rare
    rng.shuffle(pair_types)
    all_pairs = ["AB"] * 20 + list(pair_types)

    events, ab_t2, aa_t2, ba_t2, bb_t2 = [], [], [], [], []
    for k, pt in enumerate(all_pairs):
        t0 = 50.0 + k * 1200.0
        events.append((t0, pt[0]))
        events.append((t0 + 200.0, pt[1]))
        if k >= 20:
            if pt == "AB":
                ab_t2.append(t0 + 200.0)
            elif pt == "AA":
                aa_t2.append(t0 + 200.0)
            elif pt == "BA":
                ba_t2.append(t0 + 200.0)
            else:
                bb_t2.append(t0 + 200.0)
    n_steps = int(round((50.0 + len(all_pairs) * 1200.0 + 300.0) / dt))
    sched = make_tone_schedule(n_steps, dt, events, cfg.tone_amp, cfg.tone_dur_ms)
    nets0 = [build_network(cfg, seed=950 + s) for s in range(n_seeds)]
    if zero_w_mp:
        z_w = np.zeros((2 * n_mem_e, 2 * N_SUB), dtype=np.float32)
        nets0 = [with_learned_weights(net, z_w, cfg.nmda_ampa_ratio) for net in nets0]
    elif pretrain_ab_pairs > 0:
        pre_events: list[tuple[float, str]] = []
        for k in range(int(pretrain_ab_pairs)):
            t0 = 50.0 + k * float(pretrain_inter_pair_ms)
            pre_events.append((t0, "A"))
            pre_events.append((t0 + 200.0, "B"))
        n_pre_steps = int(round((50.0 + int(pretrain_ab_pairs) * float(pretrain_inter_pair_ms) + 300.0) / dt))
        sched_pre = make_tone_schedule(n_pre_steps, dt, pre_events, cfg.tone_amp, cfg.tone_dur_ms)
        pre_list = simulate_protocol_batch(
            cfg, nets0, sched_pre, plasticity_on=True, seeds=[930 + s for s in range(n_seeds)]
        )
        nets0 = [
            with_learned_weights(nets0[s], pre_list[s]["W_MP_final"], cfg.nmda_ampa_ratio)
            for s in range(n_seeds)
        ]

    res_list = simulate_protocol_batch(
        cfg, nets0, sched, plasticity_on=bool(plasticity_on), seeds=[960 + s for s in range(n_seeds)]
    )

    aa_nmda, ab_nmda, ba_nmda, bb_nmda = [], [], [], []
    aa_d, ab_d, ba_d, bb_d = [], [], [], []
    aa_dgaba, ab_dgaba, aa_dampa, ab_dampa = [], [], [], []
    w_ma_pb_win, w_ma_pa_win, w_ma_pb_pk, w_ma_pa_pk = [], [], [], []
    w_ma_pb_full_pk, w_ma_pb_full_stage = [], []
    for s in range(n_seeds):
        r = res_list[s]
        p_sum = r["I_NMDA_P_A"] + r["I_NMDA_P_B"]
        aa_nmda.append(float(np.mean([np.mean(p_sum[_epoch_slice(t0, 10.0, 120.0, dt)]) for t0 in aa_t2])))
        ab_nmda.append(float(np.mean([np.mean(p_sum[_epoch_slice(t0, 10.0, 120.0, dt)]) for t0 in ab_t2])))
        ba_nmda.append(float(np.mean([np.mean(p_sum[_epoch_slice(t0, 10.0, 120.0, dt)]) for t0 in ba_t2])))
        bb_nmda.append(float(np.mean([np.mean(p_sum[_epoch_slice(t0, 10.0, 120.0, dt)]) for t0 in bb_t2])))
        aa_d.append(float(np.mean([np.mean(r["rate_D_A"][_epoch_slice(t0, 0.0, 60.0, dt)]) for t0 in aa_t2])))
        ab_d.append(float(np.mean([np.mean(r["rate_D_B"][_epoch_slice(t0, 0.0, 60.0, dt)]) for t0 in ab_t2])))
        ba_d.append(float(np.mean([np.mean(r["rate_D_A"][_epoch_slice(t0, 0.0, 60.0, dt)]) for t0 in ba_t2])))
        bb_d.append(float(np.mean([np.mean(r["rate_D_B"][_epoch_slice(t0, 0.0, 60.0, dt)]) for t0 in bb_t2])))
        aa_dgaba.append(float(np.mean([np.mean(r["I_GABA_D_A"][_epoch_slice(t0, 0.0, 60.0, dt)]) for t0 in aa_t2])))
        ab_dgaba.append(float(np.mean([np.mean(r["I_GABA_D_B"][_epoch_slice(t0, 0.0, 60.0, dt)]) for t0 in ab_t2])))
        aa_dampa.append(float(np.mean([np.mean(r["I_AMPA_D_A"][_epoch_slice(t0, 0.0, 60.0, dt)]) for t0 in aa_t2])))
        ab_dampa.append(float(np.mean([np.mean(r["I_AMPA_D_B"][_epoch_slice(t0, 0.0, 60.0, dt)]) for t0 in ab_t2])))
        w_f = r["W_MP_final"]
        w_ma_pa_prof = np.mean(w_f[:n_mem_e, :N_SUB], axis=1)
        w_ma_pb_prof = np.mean(w_f[:n_mem_e, N_SUB:], axis=1)
        w_ma_pa_win.append(float(np.mean(w_ma_pa_prof[190:251])))
        w_ma_pb_win.append(float(np.mean(w_ma_pb_prof[190:251])))
        w_ma_pa_pk.append(float(np.max(w_ma_pa_prof[190:251])))
        w_ma_pb_pk.append(float(np.max(w_ma_pb_prof[190:251])))
        w_ma_pb_full_pk.append(float(np.max(w_ma_pb_prof)))
        w_ma_pb_full_stage.append(int(np.argmax(w_ma_pb_prof)))

    return {
        "n_seeds": n_seeds,
        "n_pairs": int(n_pairs),
        "plasticity_on": bool(plasticity_on),
        "zero_w_mp": bool(zero_w_mp),
        "pretrain_ab_pairs": int(pretrain_ab_pairs),
        "stats_AA_vs_AB_P_nmda": _paired_stats(aa_nmda, ab_nmda),
        "stats_AA_vs_AB_D_rate": _paired_stats(aa_d, ab_d),
        "stats_BA_vs_BB_P_nmda": _paired_stats(ba_nmda, bb_nmda),
        "stats_BA_vs_BB_D_rate": _paired_stats(ba_d, bb_d),
        "stats_AA_vs_AB_D_gaba": _paired_stats(aa_dgaba, ab_dgaba),
        "stats_AA_vs_AB_D_ampa": _paired_stats(aa_dampa, ab_dampa),
        "W_MA_PB_win_mean": float(np.mean(w_ma_pb_win)),
        "W_MA_PA_win_mean": float(np.mean(w_ma_pa_win)),
        "W_MA_PB_peak": float(np.mean(w_ma_pb_pk)),
        "W_MA_PA_peak": float(np.mean(w_ma_pa_pk)),
        "W_MA_PB_full_peak_mean": float(np.mean(w_ma_pb_full_pk)),
        "W_MA_PB_full_peak_stage_mean": float(np.mean(w_ma_pb_full_stage)),
    }


def run_ablations_study(cfg: WacongneConfig, n_seeds: int = 3, standard_selection: str = "early") -> dict[str, Any]:
    """Run Ablations A1 (strict literal L0), A2 (3-way Mg2+), and A3 (3-way m08 STDP)."""
    from dataclasses import replace

    # Analytical Mg2+ block values
    mg_analytical = {}
    for name, fn in (
        ("wacongne_literal_m04", lambda v: 1.0 / (1.0 + 1e-3 * np.exp(-0.062 * v / 3.57))),
        ("wacongne_m04_mM", lambda v: 1.0 / (1.0 + 1.0 * np.exp(-0.062 * v / 3.57))),
        ("brunel_wang_2001", lambda v: 1.0 / (1.0 + (1.0 / 3.57) * np.exp(-0.062 * v))),
    ):
        mg_analytical[name] = {f"B({v})": round(float(fn(v)), 5) for v in (-65, -50, -20)}

    # A1: Strictly literal L0
    a1_out = {}
    for label, c_a1 in (
        ("L0_literal_var_1p9", replace(cfg, noise_is_variance=True, tone_amp=1.9, nmda_dp_scale=1.0, ca_scale=1.0)),
        ("L0_sigma_5p0_ca1", replace(cfg, noise_is_variance=False, tone_amp=5.0, nmda_dp_scale=1.0, ca_scale=1.0)),
    ):
        f7 = run_fig7_omission_study(c_a1, n_seeds=n_seeds, n_train_pairs=40, n_test_pairs=40)
        a1_out[label] = {
            "stats_PB_rate": f7["stats_PB_rate"],
            "stats_PB_ampa": f7["stats_PB_ampa"],
            "ctrl_w_ma_pb_mean": float(np.mean(f7["metrics"]["ctrl_w_ma_pb"])),
        }

    # A2: 3-way Mg2+ comparison (all at frozen dp=5, ca=3.5)
    a2_out = {}
    for mg_m in ("wacongne_literal_m04", "wacongne_m04_mM", "brunel_wang_2001"):
        c_mg = replace(cfg, mg_mode=mg_m)
        f7_mg = run_fig7_omission_study(c_mg, n_seeds=n_seeds, n_train_pairs=60, n_test_pairs=60)
        a2_out[mg_m] = {
            "stats_PB_rate": f7_mg["stats_PB_rate"],
            "stats_PB_ampa": f7_mg["stats_PB_ampa"],
            "ctrl_w_ma_pb_mean": float(np.mean(f7_mg["metrics"]["ctrl_w_ma_pb"])),
            "learn_nmda_PB_ampa_reduction_frac": f7_mg["learn_nmda_PB_ampa_reduction_frac"],
        }

    # A3: 3-way m08 STDP ablation
    a3_out = {}
    for m08_m in ("literal_sym", "anticausal_ltd", "causal_only"):
        c_m = replace(cfg, m08_mode=m08_m)
        f2_m = run_fig2_fig4_oddball_study(c_m, n_seeds=n_seeds, n_tones=160, standard_selection=standard_selection)
        p10 = f2_m["by_prob"]["10pct"]
        w_aa = np.asarray(f2_m["w_mp_by_prob"]["10pct"]["A_to_A"])
        w_ba = np.asarray(f2_m["w_mp_by_prob"]["10pct"]["B_to_A"])
        a3_out[m08_m] = {
            "smmn_col_10pct": p10["smmn_nmda_mean"],
            "smmn_layer_10pct": p10["smmn_layer_nmda_mean"],
            "W_AA_echo55_max": float(np.max(w_aa[:56])),
            "W_AA_peak_stage": int(np.argmax(w_aa)),
            "W_BA_peak_stage": int(np.argmax(w_ba)),
            "W_BA_peak_val": float(np.max(w_ba)),
        }

    return {"mg_analytical": mg_analytical, "A1_literal_L0": a1_out, "A2_mg_3way": a2_out, "A3_m08_3way": a3_out}


def _jacobian_cond(J: np.ndarray) -> dict[str, Any]:
    svals = np.linalg.svd(J, compute_uv=False)
    cond = float(svals[0] / max(1e-12, svals[-1]))
    return {"J": np.round(J, 4).tolist(), "singular_values": np.round(svals, 4).tolist(), "cond": cond}


def run_diag1_scaling_identifiability(
    cfg: WacongneConfig, n_seeds: int = 3, standard_selection: str = "early"
) -> dict[str, Any]:
    """D1: Test identifiability of (nmda_dp_scale, ca_scale) along iso-product 17.5 and off-product."""
    from dataclasses import replace

    iso_pairs = [(1.0, 17.5), (2.5, 7.0), (5.0, 3.5), (7.0, 2.5), (10.0, 1.75)]
    off_pairs = [(6.0, 3.5), (5.0, 4.2)]

    def _eval_pair(dp: float, ca: float) -> dict[str, Any]:
        c = replace(cfg, nmda_dp_scale=dp, ca_scale=ca)
        f7 = run_fig7_omission_study(c, n_seeds=n_seeds, n_train_pairs=60, n_test_pairs=60)
        # 10% oddball probe (single probability to keep runtime focused)
        dt = c.dt_ms
        n_tones = 160
        soa_ms = 200.0
        seq, std_idx, dev_idx = _generate_oddball_sequence(n_tones, 0.10, seed=810)
        events = [(50.0 + i * soa_ms, tok) for i, tok in enumerate(seq)]
        n_steps = int(round((50.0 + n_tones * soa_ms + 200.0) / dt))
        sched = make_tone_schedule(n_steps, dt, events, c.tone_amp, c.tone_dur_ms)
        dev_onsets = [50.0 + i * soa_ms for i in dev_idx]
        std_pick = select_standards(std_idx, dev_idx, max(len(dev_idx) * 2, 20), standard_selection)
        std_onsets = [50.0 + i * soa_ms for i in std_pick]
        nets0 = [build_network(c, seed=200 + s) for s in range(n_seeds)]
        res_list = simulate_protocol_batch(c, nets0, sched, plasticity_on=True, seeds=[300 + s for s in range(n_seeds)])
        dev_p_peak, smmn_layer, w_ma_pb_pk = [], [], []
        n_mem_e = _layout(c)[0]
        for s in range(n_seeds):
            r = res_list[s]
            dev_p_peak.append(float(np.mean([np.max(r["I_NMDA_P_B"][_epoch_slice(t0, 0.0, 120.0, dt)]) for t0 in dev_onsets])))
            p_sum = r["I_NMDA_P_A"] + r["I_NMDA_P_B"]
            d_ln = float(np.mean([np.mean(p_sum[_epoch_slice(t0, 10.0, 120.0, dt)]) for t0 in dev_onsets]))
            s_ln = float(np.mean([np.mean(p_sum[_epoch_slice(t0, 10.0, 120.0, dt)]) for t0 in std_onsets]))
            smmn_layer.append(d_ln - s_ln)
            w_ma_pb_pk.append(float(np.max(np.mean(r["W_MP_final"][:n_mem_e, N_SUB:], axis=1))))
        return {
            "nmda_dp_scale": float(dp),
            "ca_scale": float(ca),
            "product": float(dp * ca),
            "P_NMDA_peak_10pct": float(np.mean(dev_p_peak)),
            "smmn_layer_10pct": float(np.mean(smmn_layer)),
            "ctrl_w_ma_pb_mean": float(np.mean(f7["metrics"]["ctrl_w_ma_pb"])),
            "w_ma_pb_peak_10pct": float(np.mean(w_ma_pb_pk)),
            "omit_PB_ampa_mean": float(f7["stats_PB_ampa"]["mean_a"]),
            "omit_PB_ampa_d": float(f7["stats_PB_ampa"]["cohens_d"]),
            "omit_PB_ampa_p": float(f7["stats_PB_ampa"]["p_value"]),
        }

    iso_rows = [_eval_pair(dp, ca) for dp, ca in iso_pairs]
    off_rows = [_eval_pair(dp, ca) for dp, ca in off_pairs]
    base = iso_rows[2]  # (5.0, 3.5)
    p_dp, p_ca = off_rows[0], off_rows[1]
    dlog_dp = float(np.log(p_dp["nmda_dp_scale"] / base["nmda_dp_scale"]))
    dlog_ca = float(np.log(p_ca["ca_scale"] / base["ca_scale"]))

    def _dlog(r1: dict[str, Any], r0: dict[str, Any], key: str) -> float:
        return float(np.log(max(1e-9, r1[key]) / max(1e-9, r0[key])))

    J_learn_only = np.array(
        [
            [_dlog(p_dp, base, "ctrl_w_ma_pb_mean") / dlog_dp, _dlog(p_ca, base, "ctrl_w_ma_pb_mean") / dlog_ca],
            [_dlog(p_dp, base, "omit_PB_ampa_mean") / dlog_dp, _dlog(p_ca, base, "omit_PB_ampa_mean") / dlog_ca],
        ],
        dtype=np.float64,
    )
    J_joint = np.array(
        [
            [_dlog(p_dp, base, "P_NMDA_peak_10pct") / dlog_dp, _dlog(p_ca, base, "P_NMDA_peak_10pct") / dlog_ca],
            [_dlog(p_dp, base, "ctrl_w_ma_pb_mean") / dlog_dp, _dlog(p_ca, base, "ctrl_w_ma_pb_mean") / dlog_ca],
        ],
        dtype=np.float64,
    )
    return {
        "n_seeds": n_seeds,
        "iso_product_rows": iso_rows,
        "off_product_rows": off_rows,
        "jacobian_learning_only": _jacobian_cond(J_learn_only),
        "jacobian_joint_biophysical": _jacobian_cond(J_joint),
    }


def run_diag2_physiological_mg_qualification(
    cfg: WacongneConfig, n_seeds: int = 3, standard_selection: str = "early"
) -> dict[str, Any]:
    """D2: Qualify physiological Mg2+ (mM & Brunel-Wang) via active-state g_NMDA compensation."""
    from dataclasses import replace

    def _mg_b(mode: str, v: float) -> float:
        if mode == "brunel_wang_2001":
            return float(1.0 / (1.0 + (1.0 / 3.57) * np.exp(-0.062 * v)))
        if mode == "wacongne_m04_mM":
            return float(1.0 / (1.0 + 1.0 * np.exp(-0.062 * v / 3.57)))
        return float(1.0 / (1.0 + 1e-3 * np.exp(-0.062 * v / 3.57)))

    # Measure V_P at rest vs evoked D->P burst under baseline M1
    snap = run_fig3_oddball_snapshot(cfg, seed=0)
    t_rel = np.asarray(snap["t_rel_ms"])
    vp_b = np.asarray(snap["B"]["P"]["mean_v"])
    v_rest = float(np.mean(vp_b[(t_rel >= -40.0) & (t_rel <= 0.0)]))
    # Tone B deviant occurs at t_rel = 150.0 ms
    v_active = float(np.mean(vp_b[(t_rel >= 150.0) & (t_rel <= 210.0)]))

    modes_out = {}
    b_m1_act = _mg_b("wacongne_literal_m04", v_active)
    for label, mode in (
        ("M1_literal_m04", "wacongne_literal_m04"),
        ("M2_m04_mM_compensated", "wacongne_m04_mM"),
        ("M3_brunel_wang_compensated", "brunel_wang_2001"),
    ):
        b_rest = _mg_b(mode, v_rest)
        b_act = _mg_b(mode, v_active)
        k_comp = float(b_m1_act / b_act) if mode != "wacongne_literal_m04" else 1.0
        c_m = replace(cfg, mg_mode=mode, g_NMDA=cfg.g_NMDA * k_comp)
        f7 = run_fig7_omission_study(c_m, n_seeds=n_seeds, n_train_pairs=80, n_test_pairs=80)
        # 10% oddball probe + SNR
        dt = c_m.dt_ms
        seq, std_idx, dev_idx = _generate_oddball_sequence(160, 0.10, seed=810)
        events = [(50.0 + i * 200.0, tok) for i, tok in enumerate(seq)]
        n_steps = int(round((50.0 + 160 * 200.0 + 200.0) / dt))
        sched = make_tone_schedule(n_steps, dt, events, c_m.tone_amp, c_m.tone_dur_ms)
        dev_onsets = [50.0 + i * 200.0 for i in dev_idx]
        std_pick = select_standards(std_idx, dev_idx, max(len(dev_idx) * 2, 20), standard_selection)
        std_onsets = [50.0 + i * 200.0 for i in std_pick]
        nets0 = [build_network(c_m, seed=200 + s) for s in range(n_seeds)]
        res_list = simulate_protocol_batch(c_m, nets0, sched, plasticity_on=True, seeds=[300 + s for s in range(n_seeds)])
        nets_l = [with_learned_weights(nets0[s], res_list[s]["W_MP_final"], c_m.nmda_ampa_ratio) for s in range(n_seeds)]
        res_blk = simulate_protocol_batch(c_m, nets_l, sched, plasticity_on=False, nmda_scale=0.1, seeds=[300 + s for s in range(n_seeds)])
        dev_nmda, std_nmda, blk_red, snr_vals = [], [], [], []
        for s in range(n_seeds):
            r = res_list[s]
            dn = float(np.mean([np.mean(r["I_NMDA_P_B"][_epoch_slice(t0, 10.0, 120.0, dt)]) for t0 in dev_onsets]))
            sn = float(np.mean([np.mean(r["I_NMDA_P_A"][_epoch_slice(t0, 10.0, 120.0, dt)]) for t0 in std_onsets]))
            bn = float(np.mean([np.mean(res_blk[s]["I_NMDA_P_B"][_epoch_slice(t0, 10.0, 120.0, dt)]) for t0 in dev_onsets]))
            rest_n = float(np.mean(r["I_NMDA_P_B"][:80]))
            dev_nmda.append(dn)
            std_nmda.append(sn)
            blk_red.append(1.0 - bn / max(1e-9, dn))
            snr_vals.append(dn / max(1e-6, rest_n))
        modes_out[label] = {
            "mg_mode": mode,
            "k_comp": k_comp,
            "B_rest": b_rest,
            "B_active": b_act,
            "voltage_gating_contrast": float(b_act / max(1e-9, b_rest)),
            "fig7_stats_PB_rate": f7["stats_PB_rate"],
            "fig7_stats_PB_ampa": f7["stats_PB_ampa"],
            "fig7_expr_retained_frac": f7["expr_nmda_PB_ampa_retained_frac"],
            "fig7_learn_reduction_frac": f7["learn_nmda_PB_ampa_reduction_frac"],
            "fig7_ctrl_w_ma_pb": float(np.mean(f7["metrics"]["ctrl_w_ma_pb"])),
            "oddball_stats_P_nmda": _paired_stats(dev_nmda, std_nmda),
            "oddball_expr_block_reduction": float(np.mean(blk_red)),
            "oddball_evoked_to_rest_nmda_snr": float(np.mean(snr_vals)),
        }
    return {"V_P_rest_mV": v_rest, "V_P_active_mV": v_active, "modes": modes_out}


def run_diag3_delay_line_secondary_peak(
    cfg: WacongneConfig, n_seeds: int = 5, standard_selection: str = "early"
) -> dict[str, Any]:
    """D3: Extend delay line to 135 groups (540 E, ~485 ms) and test ~400 ms Fig. 4 secondary peak."""
    from dataclasses import replace

    c_ext = replace(cfg, n_mem_groups=135)
    c2_ext = run_c2_weber_delay_line_control(c_ext, n_trials=6)
    f2_ext = run_fig2_fig4_oddball_study(
        c_ext, n_seeds=n_seeds, n_tones=240, soa_ms=200.0, standard_selection=standard_selection
    )
    # Re-run per-seed W_MP profiles at 10% for paired secondary-peak vs trough stats
    dt = c_ext.dt_ms
    n_mem_e = _layout(c_ext)[0]
    seq, _, _ = _generate_oddball_sequence(240, 0.10, seed=810)
    events = [(50.0 + i * 200.0, tok) for i, tok in enumerate(seq)]
    n_steps = int(round((50.0 + 240 * 200.0 + 200.0) / dt))
    sched = make_tone_schedule(n_steps, dt, events, c_ext.tone_amp, c_ext.tone_dur_ms)
    nets0 = [build_network(c_ext, seed=200 + s) for s in range(n_seeds)]
    res_list = simulate_protocol_batch(c_ext, nets0, sched, plasticity_on=True, seeds=[300 + s for s in range(n_seeds)])

    p1_aa, trough_aa, p2_aa, p1_ba, trough_ba, p2_ba = [], [], [], [], [], []
    for s in range(n_seeds):
        w = res_list[s]["W_MP_final"]
        waa = np.mean(w[:n_mem_e, :N_SUB], axis=1)
        wba = np.mean(w[n_mem_e:, :N_SUB], axis=1)
        p1_aa.append(float(np.max(waa[180:261])))
        trough_aa.append(float(np.mean(waa[280:361])))
        p2_aa.append(float(np.max(waa[390:501])))
        p1_ba.append(float(np.max(wba[180:261])))
        trough_ba.append(float(np.mean(wba[280:361])))
        p2_ba.append(float(np.max(wba[390:501])))

    return {
        "n_mem_groups": 135,
        "n_mem_e": n_mem_e,
        "c2_stage_latency_stats": c2_ext["stage_latency_stats"],
        "rest_spk_mean": c2_ext["rest_spk_mean"],
        "w_mp_10pct": f2_ext["w_mp_by_prob"]["10pct"],
        "stats_AA_peak2_vs_trough": _paired_stats(p2_aa, trough_aa),
        "stats_BA_peak2_vs_trough": _paired_stats(p2_ba, trough_ba),
        "AA_peak1_mean": float(np.mean(p1_aa)),
        "BA_peak1_mean": float(np.mean(p1_ba)),
    }


def run_diag4_fig9_reversal_dissection(cfg: WacongneConfig, n_seeds: int = 5) -> dict[str, Any]:
    """D4: Causal dissection of Fig. 9 AA vs AB reversal across plasticity & pair-count arms."""
    arms = {}
    specs = [
        ("arm0_no_plast_zero_W", dict(n_pairs=120, plasticity_on=False, zero_w_mp=True, pretrain_ab_pairs=0)),
        ("arm1_no_plast_init_W", dict(n_pairs=120, plasticity_on=False, zero_w_mp=False, pretrain_ab_pairs=0)),
        ("arm2_plast_120", dict(n_pairs=120, plasticity_on=True, zero_w_mp=False, pretrain_ab_pairs=0)),
        ("arm3_plast_300", dict(n_pairs=300, plasticity_on=True, zero_w_mp=False, pretrain_ab_pairs=0)),
        ("arm4_plast_600", dict(n_pairs=600, plasticity_on=True, zero_w_mp=False, pretrain_ab_pairs=0)),
        ("arm5_pretrain600_test120", dict(n_pairs=120, plasticity_on=True, zero_w_mp=False, pretrain_ab_pairs=600)),
    ]
    for name, kw in specs:
        arms[name] = run_fig9_prediction_vs_habituation_study(cfg, n_seeds=n_seeds, **kw)
    return {"n_seeds": n_seeds, "arms": arms}


def run_diag5_generalization(cfg: WacongneConfig, n_seeds: int = 3) -> dict[str, Any]:
    """D5: Zero-retuning generalization across untrained SOAs, AAB triplet, and P(B|A) grading."""
    dt = cfg.dt_ms
    n_mem_e = _layout(cfg)[0]

    # G1: Untrained SOAs
    soa_rows = []
    for soa in (100.0, 150.0, 200.0, 250.0, 300.0, 400.0):
        pair_soa = max(550.0, soa + 350.0)
        f7_s = run_fig7_omission_study(
            cfg, n_seeds=n_seeds, n_train_pairs=80, n_test_pairs=80, isi_ms=soa, pair_soa_ms=pair_soa
        )
        # Inspect peak stage in M_A -> P_B from trained networks
        tr_ev = []
        for k in range(80):
            t0 = 50.0 + k * pair_soa
            tr_ev.extend([(t0, "A"), (t0 + soa, "B")])
        sched_tr = make_tone_schedule(int(round((50.0 + 80 * pair_soa + 250.0) / dt)), dt, tr_ev, cfg.tone_amp, cfg.tone_dur_ms)
        nets0 = [build_network(cfg, seed=100 + s) for s in range(n_seeds)]
        res_tr = simulate_protocol_batch(cfg, nets0, sched_tr, plasticity_on=True, seeds=[200 + s for s in range(n_seeds)])
        w_prof = np.mean([np.mean(r["W_MP_final"][:n_mem_e, N_SUB:], axis=1) for r in res_tr], axis=0)
        soa_rows.append({
            "soa_ms": float(soa),
            "peak_stage": int(np.argmax(w_prof)),
            "peak_weight": float(np.max(w_prof)),
            "stats_PB_ampa": f7_s["stats_PB_ampa"],
            "stats_PB_rate": f7_s["stats_PB_rate"],
        })
    valid_x = np.array([r["soa_ms"] for r in soa_rows if r["soa_ms"] <= 300.0], dtype=np.float64)
    valid_y = np.array([r["peak_stage"] for r in soa_rows if r["soa_ms"] <= 300.0], dtype=np.float64)
    slope, intercept = np.polyfit(valid_x, valid_y, 1)
    y_pred = slope * valid_x + intercept
    r2 = float(1.0 - np.sum((valid_y - y_pred) ** 2) / max(1e-12, np.sum((valid_y - np.mean(valid_y)) ** 2)))

    # G2: Untrained AAB triplet (A@0, A@150, B@300; 80% AAB, 10% AA_, 10% AAA)
    rng_g2 = np.random.default_rng(777)
    n_tr_g2 = 120
    types_g2 = ["AAB"] * 80 + ["AA_"] * 10 + ["AAA"] * 10
    rng_g2.shuffle(types_g2)
    all_g2 = ["AAB"] * 20 + list(types_g2)
    ev_g2, ev_aa_ctrl, omit_b_t0, dev_a_t0, std_a_t0 = [], [], [], [], []
    for k, tok in enumerate(all_g2):
        t0 = 50.0 + k * 800.0
        ev_g2.extend([(t0, "A"), (t0 + 150.0, "A")])
        ev_aa_ctrl.extend([(t0, "A"), (t0 + 150.0, "A")])
        if tok == "AAB":
            ev_g2.append((t0 + 300.0, "B"))
            if k >= 20:
                std_a_t0.append(t0 + 300.0)
        elif tok == "AA_":
            if k >= 20:
                omit_b_t0.append(t0)
        else:
            ev_g2.append((t0 + 300.0, "A"))
            if k >= 20:
                dev_a_t0.append(t0 + 300.0)
    n_st_g2 = int(round((50.0 + len(all_g2) * 800.0 + 300.0) / dt))
    sched_g2 = make_tone_schedule(n_st_g2, dt, ev_g2, cfg.tone_amp, cfg.tone_dur_ms)
    sched_g2_ctrl = make_tone_schedule(n_st_g2, dt, ev_aa_ctrl, cfg.tone_amp, cfg.tone_dur_ms)
    nets0 = [build_network(cfg, seed=100 + s) for s in range(n_seeds)]
    res_g2 = simulate_protocol_batch(cfg, nets0, sched_g2, plasticity_on=True, seeds=[200 + s for s in range(n_seeds)])
    res_g2_c = simulate_protocol_batch(cfg, nets0, sched_g2_ctrl, plasticity_on=True, seeds=[300 + s for s in range(n_seeds)])
    omit_pb_ampa, ctrl_pb_ampa, omit_pb_rate, ctrl_pb_rate = [], [], [], []
    dev_da, std_da, w_p150, w_p300 = [], [], [], []
    for s in range(n_seeds):
        r, rc = res_g2[s], res_g2_c[s]
        omit_pb_ampa.append(float(np.mean([np.mean(r["I_AMPA_P_B"][_epoch_slice(t0, 290.0, 380.0, dt)]) for t0 in omit_b_t0])))
        ctrl_pb_ampa.append(float(np.mean([np.mean(rc["I_AMPA_P_B"][_epoch_slice(t0, 290.0, 380.0, dt)]) for t0 in omit_b_t0])))
        omit_pb_rate.append(float(np.mean([np.mean(r["rate_P_B"][_epoch_slice(t0, 290.0, 380.0, dt)]) for t0 in omit_b_t0])))
        ctrl_pb_rate.append(float(np.mean([np.mean(rc["rate_P_B"][_epoch_slice(t0, 290.0, 380.0, dt)]) for t0 in omit_b_t0])))
        dev_da.append(float(np.mean([np.mean(r["rate_D_A"][_epoch_slice(t0, 0.0, 60.0, dt)]) for t0 in dev_a_t0])))
        std_da.append(float(np.mean([np.mean(r["rate_D_A"][_epoch_slice(t0, 0.0, 60.0, dt)]) for t0 in std_a_t0[: len(dev_a_t0)]])))
        wpb = np.mean(r["W_MP_final"][:n_mem_e, N_SUB:], axis=1)
        w_p150.append(float(np.max(wpb[140:201])))
        w_p300.append(float(np.max(wpb[300:381])))

    # G3: Transition probability P(B|A) grading in {0.2, 0.5, 0.8}
    g3_rows = []
    for p_ba in (0.2, 0.5, 0.8):
        rng_p = np.random.default_rng(550 + int(p_ba * 100))
        n_tr_p = 80
        is_ab = [bool(rng_p.random() < p_ba) for _ in range(n_tr_p)]
        ev_p = []
        for k, flag in enumerate(is_ab):
            t0 = 50.0 + k * 550.0
            ev_p.append((t0, "A"))
            if flag:
                ev_p.append((t0 + 150.0, "B"))
        sched_p = make_tone_schedule(int(round((50.0 + n_tr_p * 550.0 + 250.0) / dt)), dt, ev_p, cfg.tone_amp, cfg.tone_dur_ms)
        nets0 = [build_network(cfg, seed=100 + s) for s in range(n_seeds)]
        res_p = simulate_protocol_batch(cfg, nets0, sched_p, plasticity_on=True, seeds=[200 + s for s in range(n_seeds)])
        # Evaluate omission on frozen learned weights
        nets_l = [with_learned_weights(nets0[s], res_p[s]["W_MP_final"], cfg.nmda_ampa_ratio) for s in range(n_seeds)]
        ev_t, omit_t = [], []
        for k in range(60):
            t0 = 50.0 + k * 550.0
            ev_t.append((t0, "A"))
            if k >= 10 and k % 10 == 5:
                omit_t.append(t0)
            else:
                ev_t.append((t0 + 150.0, "B"))
        sched_t = make_tone_schedule(int(round((50.0 + 60 * 550.0 + 250.0) / dt)), dt, ev_t, cfg.tone_amp, cfg.tone_dur_ms)
        res_t = simulate_protocol_batch(cfg, nets_l, sched_t, plasticity_on=False, seeds=[300 + s for s in range(n_seeds)])
        w_pks, o_ampas = [], []
        for s in range(n_seeds):
            w_pks.append(float(np.max(np.mean(res_p[s]["W_MP_final"][:n_mem_e, N_SUB:], axis=1))))
            o_ampas.append(float(np.mean([np.mean(res_t[s]["I_AMPA_P_B"][_epoch_slice(t0, 150.0, 250.0, dt)]) for t0 in omit_t])))
        g3_rows.append({
            "p_B_given_A": float(p_ba),
            "W_MA_PB_peak_mean": float(np.mean(w_pks)),
            "omit_PB_ampa_mean": float(np.mean(o_ampas)),
        })

    return {
        "n_seeds": n_seeds,
        "G1_untrained_soas": {
            "rows": soa_rows,
            "stage_vs_soa_slope": float(slope),
            "stage_vs_soa_intercept": float(intercept),
            "stage_vs_soa_r2": r2,
        },
        "G2_untrained_aab_triplet": {
            "stats_PB_omit_ampa": _paired_stats(omit_pb_ampa, ctrl_pb_ampa),
            "stats_PB_omit_rate": _paired_stats(omit_pb_rate, ctrl_pb_rate),
            "stats_DA_deviant_AAA_vs_AAB": _paired_stats(dev_da, std_da),
            "W_MA_PB_150ms_peak": float(np.mean(w_p150)),
            "W_MA_PB_300ms_peak": float(np.mean(w_p300)),
        },
        "G3_transition_prob_grading": g3_rows,
    }


def run_full_1to1_investigation(cfg: WacongneConfig, standard_selection: str = "early") -> dict[str, Any]:
    """G1: Investigate literal NMDA/Ca (50 ms tones, ca_scale=1.0), 400-E delay span, original trial counts, and Fig. 9 equilibrium."""
    from dataclasses import asdict, replace

    dt = cfg.dt_ms
    n_mem_e = _layout(cfg)[0]

    # I1: Literal ca_scale=1.0 with published tone_dur_ms=50.0 and nmda_dp_scale=5.0
    i1_rows = []
    ev_i1 = []
    for k in range(300):
        t0 = 50.0 + k * 550.0
        ev_i1.extend([(t0, "A"), (t0 + 200.0, "B")])
    n_st_i1 = int(round((50.0 + 300 * 550.0 + 250.0) / dt))
    best_ca1_amp = None
    best_ca1_peak = 0.0
    for amp in (1.9, 2.5, 3.0):
        c_i1 = replace(cfg, tone_dur_ms=50.0, tone_amp=amp, nmda_dp_scale=5.0, ca_scale=1.0)
        sched_i1 = make_tone_schedule(n_st_i1, dt, ev_i1, c_i1.tone_amp, c_i1.tone_dur_ms)
        nets0 = [build_network(c_i1, seed=100 + s) for s in range(3)]
        res_i1 = simulate_protocol_batch(c_i1, nets0, sched_i1, plasticity_on=True, seeds=[200 + s for s in range(3)])
        w_pks, w_means, p_peaks = [], [], []
        for s in range(3):
            wp = np.mean(res_i1[s]["W_MP_final"][:n_mem_e, N_SUB:], axis=1)
            w_pks.append(float(np.max(wp)))
            w_means.append(float(np.mean(wp[190:251])))
            p_peaks.append(float(np.max(res_i1[s]["I_NMDA_P_B"][:2000])))
        pk_m = float(np.mean(w_pks))
        if pk_m > best_ca1_peak:
            best_ca1_peak = pk_m
            best_ca1_amp = amp
        i1_rows.append({
            "tone_amp": float(amp),
            "tone_dur_ms": 50.0,
            "ca_scale": 1.0,
            "W_MA_PB_peak": pk_m,
            "W_MA_PB_win_mean": float(np.mean(w_means)),
            "P_NMDA_peak": float(np.mean(p_peaks)),
        })

    # I2: Original 400 E + 100 I (n_mem_groups=100) delay-line span sweep
    i2_rows = []
    chosen_w_chain = cfg.w_M_chain
    for w_ch in (4.2, 4.5, 4.8, 5.1, 5.5):
        c_i2 = replace(cfg, n_mem_groups=100, w_M_chain=w_ch)
        c2 = run_c2_weber_delay_line_control(c_i2, n_trials=5)
        st = c2["stage_latency_stats"]
        g392_list = st.get("g392", {})
        g392_mean = float(g392_list.get("mean_ms", 0.0)) if g392_list else 0.0
        g392_sd = float(g392_list.get("sd_ms", 0.0)) if g392_list else 0.0
        i2_rows.append({
            "w_M_chain": float(w_ch),
            "rest_spk_mean": float(c2["rest_spk_mean"]),
            "g20_mean_ms": float(st.get("g20", {}).get("mean_ms", 0.0)),
            "g200_mean_ms": float(st.get("g200", {}).get("mean_ms", 0.0)),
            "g392_mean_ms": g392_mean,
            "g392_sd_ms": g392_sd,
        })
        if c2["rest_spk_mean"] == 0.0 and g392_mean >= 415.0:
            chosen_w_chain = w_ch

    # Select 1:1 config: preserve ca_scale=1.0 only if causal STDP succeeded (>= 0.15), else sealed baseline + calibrated 400-E span
    if best_ca1_peak >= 0.15 and best_ca1_amp is not None:
        cfg_1to1 = replace(cfg, tone_dur_ms=50.0, tone_amp=best_ca1_amp, ca_scale=1.0, w_M_chain=chosen_w_chain)
    else:
        cfg_1to1 = replace(cfg, w_M_chain=chosen_w_chain)

    # I3: Original paper trial counts on cfg_1to1
    # I3a: Oddball 2000 tones (10% n=5 + expr NMDA block; 20% & 30% n=3), averaging W_MP post-tone 200
    oddball_1to1 = {}
    for p_dev, ns in ((0.10, 5), (0.20, 3), (0.30, 3)):
        p_key = f"{int(round(p_dev * 100))}pct"
        seq, std_idx, dev_idx = _generate_oddball_sequence(2000, p_dev, seed=800 + int(p_dev * 100))
        events = [(50.0 + i * 200.0, tok) for i, tok in enumerate(seq)]
        n_steps = int(round((50.0 + 2000 * 200.0 + 250.0) / dt))
        sched = make_tone_schedule(n_steps, dt, events, cfg_1to1.tone_amp, cfg_1to1.tone_dur_ms)
        dev_onsets = [50.0 + i * 200.0 for i in dev_idx if i >= 200]
        std_pick = select_standards(
            [i for i in std_idx if i >= 200],
            [i for i in dev_idx if i >= 200],
            max(len(dev_onsets) * 2, 40),
            standard_selection,
        )
        std_onsets = [50.0 + i * 200.0 for i in std_pick]
        nets0 = [build_network(cfg_1to1, seed=200 + s) for s in range(ns)]
        res_list = simulate_protocol_batch(cfg_1to1, nets0, sched, plasticity_on=True, seeds=[300 + s for s in range(ns)])
        dev_r, std_r, dev_n, std_n, smmn_l, w_aa_p1, w_ba_p1, w_ba_p2, w_trough = [], [], [], [], [], [], [], [], []
        blk_red = []
        if abs(p_dev - 0.10) < 1e-6:
            nets_l = [with_learned_weights(nets0[s], res_list[s]["W_MP_final"], cfg_1to1.nmda_ampa_ratio) for s in range(ns)]
            res_blk = simulate_protocol_batch(cfg_1to1, nets_l, sched, plasticity_on=False, nmda_scale=0.1, seeds=[300 + s for s in range(ns)])
        else:
            res_blk = []
        for s in range(ns):
            r = res_list[s]
            dev_r.append(float(np.mean([np.mean(r["rate_D_B"][_epoch_slice(t0, 0.0, 60.0, dt)]) for t0 in dev_onsets])))
            std_r.append(float(np.mean([np.mean(r["rate_D_A"][_epoch_slice(t0, 0.0, 60.0, dt)]) for t0 in std_onsets])))
            dn = float(np.mean([np.mean(r["I_NMDA_P_B"][_epoch_slice(t0, 10.0, 120.0, dt)]) for t0 in dev_onsets]))
            sn = float(np.mean([np.mean(r["I_NMDA_P_A"][_epoch_slice(t0, 10.0, 120.0, dt)]) for t0 in std_onsets]))
            dev_n.append(dn)
            std_n.append(sn)
            p_sum = r["I_NMDA_P_A"] + r["I_NMDA_P_B"]
            d_ln = float(np.mean([np.mean(p_sum[_epoch_slice(t0, 10.0, 120.0, dt)]) for t0 in dev_onsets]))
            s_ln = float(np.mean([np.mean(p_sum[_epoch_slice(t0, 10.0, 120.0, dt)]) for t0 in std_onsets]))
            smmn_l.append(d_ln - s_ln)
            w_aa = np.mean(r["W_MP_final"][:n_mem_e, :N_SUB], axis=1)
            w_ba = np.mean(r["W_MP_final"][n_mem_e:, :N_SUB], axis=1)
            w_aa_p1.append(float(np.max(w_aa[160:240])))
            w_ba_p1.append(float(np.max(w_ba[160:240])))
            w_trough.append(float(np.mean(w_ba[260:330])))
            w_ba_p2.append(float(np.max(w_ba[340:400])))
            if res_blk:
                bn = float(np.mean([np.mean(res_blk[s]["I_NMDA_P_B"][_epoch_slice(t0, 10.0, 120.0, dt)]) for t0 in dev_onsets]))
                blk_red.append(1.0 - bn / max(1e-9, dn))
        oddball_1to1[p_key] = {
            "n_seeds": ns,
            "stats_D_rate": _paired_stats(dev_r, std_r),
            "stats_P_nmda": _paired_stats(dev_n, std_n),
            "smmn_layer_nmda_mean": float(np.mean(smmn_l)),
            "W_AA_peak1_mean": float(np.mean(w_aa_p1)),
            "W_BA_peak1_mean": float(np.mean(w_ba_p1)),
            "W_BA_trough_mean": float(np.mean(w_trough)),
            "W_BA_peak2_400ms_mean": float(np.mean(w_ba_p2)),
            "stats_BA_peak2_vs_trough": _paired_stats(w_ba_p2, w_trough),
            "expr_nmda_block_reduction": float(np.mean(blk_red)) if blk_red else None,
        }

    # I3b: Omission Fig. 7 at 1500 pairs (ISI=200 ms) vs 500 single tones, n=5
    fig7_1500 = run_fig7_omission_study(
        cfg_1to1, n_seeds=5, n_train_pairs=1500, n_test_pairs=500, isi_ms=200.0, pair_soa_ms=550.0
    )
    fig7_1500_compact = {k: v for k, v in fig7_1500.items() if k != "traces"}

    # I3c: Alternating Fig. 5 at 1500 pairs (3000 tones, 200 ms SOA, n=5)
    fig5_1500 = run_fig5_alternating_study(
        cfg_1to1, n_seeds=5, n_tones=3000, isi_ms=200.0, standard_selection=standard_selection
    )
    fig5_1500_compact = {
        "n_seeds": fig5_1500["n_seeds"],
        "n_tones": 3000,
        "isi_ms": fig5_1500["isi_ms"],
        "stats_D_A_rate": fig5_1500["stats_D_A_rate"],
        "stats_P_A_nmda": fig5_1500["stats_P_A_nmda"],
    }

    # I3d: Local-Global Fig. 6 (exact 20+100, n=5)
    fig6_1to1 = run_fig6_local_global_study(cfg_1to1, n_seeds=5)
    fig6_1to1_compact = {k: v for k, v in fig6_1to1.items() if k not in ("traces_gstd", "traces_gdev")}

    # I4: Fig. 9 after 1500-pair AB equilibrium (n=5)
    fig9_1500 = run_fig9_prediction_vs_habituation_study(
        cfg_1to1, n_seeds=5, n_pairs=120, plasticity_on=True, pretrain_ab_pairs=1500, pretrain_inter_pair_ms=550.0
    )

    return {
        "I1_ca1_50ms_test": i1_rows,
        "I1_ca1_succeeded": bool(best_ca1_peak >= 0.15),
        "I2_delay_line_400E_sweep": i2_rows,
        "chosen_w_M_chain": float(chosen_w_chain),
        "cfg_1to1": asdict(cfg_1to1),
        "I3_oddball_2000tones": oddball_1to1,
        "I3_fig7_omission_1500pairs": fig7_1500_compact,
        "I3_fig5_alternating_1500pairs": fig5_1500_compact,
        "I3_fig6_local_global": fig6_1to1_compact,
        "I4_fig9_1500pair_equilibrium": fig9_1500,
    }


def run_lineage_investigation(cfg: WacongneConfig, standard_selection: str = "early") -> dict[str, Any]:
    """Investigate distinct Wacongne (2012) lineages: L0 (literal), L1 (ca_scale=1.0), M1 (Fig.5 fix), M2 (Fig.9)."""
    dt = cfg.dt_ms
    n_mem_e, _, _, _, _, _, _, _ = _layout(cfg)

    def _ab_pair_probe(c_test: WacongneConfig, n_pairs: int = 200, n_seeds: int = 2) -> dict[str, float]:
        ev: list[tuple[float, str]] = []
        for k in range(n_pairs):
            t0 = 50.0 + k * 550.0
            ev.append((t0, "A"))
            ev.append((t0 + 200.0, "B"))
        n_st = int(round((50.0 + n_pairs * 550.0 + 300.0) / dt))
        sched = make_tone_schedule(n_st, dt, ev, c_test.tone_amp, c_test.tone_dur_ms)
        nets = [build_network(c_test, seed=2100 + s) for s in range(n_seeds)]
        res = simulate_protocol_batch(c_test, nets, sched, plasticity_on=True, seeds=[2200 + s for s in range(n_seeds)])
        pb_pk, aa_echo, p_nmda_pk = [], [], []
        for r in res:
            w_f = r["W_MP_final"]
            w_ma_pb = np.mean(w_f[:n_mem_e, N_SUB:], axis=1)
            w_ma_pa = np.mean(w_f[:n_mem_e, :N_SUB], axis=1)
            pb_pk.append(float(np.max(w_ma_pb[120:260])))
            aa_echo.append(float(np.max(w_ma_pa[:55])))
            p_nmda_pk.append(float(np.max(r["I_NMDA_P_B"])))
        return {
            "W_MA_PB_peak": float(np.mean(pb_pk)),
            "W_AA_echo55_max": float(np.mean(aa_echo)),
            "P_NMDA_peak": float(np.mean(p_nmda_pk)),
        }

    # L0: Strictly literal printed equations
    c_l0 = replace(cfg, tone_amp=1.9, noise_is_variance=True, nmda_dp_scale=1.0, ca_scale=1.0, m08_mode="literal_sym")
    l0 = _ab_pair_probe(c_l0, n_pairs=100, n_seeds=1)
    print("[L0] literal done", flush=True)

    # L1a: ca_scale=1.0 + literal_sym m08 across tone duration & amplitude
    l1a_rows = []
    for td in (10.0, 30.0, 50.0):
        for ta in (3.0, 5.0):
            c_t = replace(cfg, ca_scale=1.0, m08_mode="literal_sym", tone_dur_ms=td, tone_amp=ta)
            r_t = _ab_pair_probe(c_t, n_pairs=200, n_seeds=1)
            l1a_rows.append({"tone_dur_ms": td, "tone_amp": ta, **r_t})
    print("[L1a] literal_sym sweep done", flush=True)

    # L1b: ca_scale=1.0 + temporal postsynaptic calcium integration (ca_tau_ms > 0)
    l1b_rows = []
    for tau_ca in (20.0, 50.0):
        c_t = replace(cfg, ca_scale=1.0, ca_tau_ms=tau_ca, m08_mode="anticausal_ltd")
        r_t = _ab_pair_probe(c_t, n_pairs=200, n_seeds=2)
        f7 = run_fig7_omission_study(c_t, n_seeds=3, n_train_pairs=60, n_test_pairs=80)
        l1b_rows.append({
            "ca_tau_ms": tau_ca,
            **r_t,
            "fig7_PB_ampa_d": f7["stats_PB_ampa"]["cohens_d"],
            "fig7_PB_ampa_p": f7["stats_PB_ampa"]["p_value"],
        })
    print("[L1b] temporal Ca2+ done", flush=True)

    # L1c: ca_scale=1.0 + c_d threshold sweep
    l1c_rows = []
    for cd_val in (100.0, 50.0, 30.0, 20.0):
        c_t = replace(cfg, ca_scale=1.0, c_d=cd_val, m08_mode="anticausal_ltd")
        r_t = _ab_pair_probe(c_t, n_pairs=200, n_seeds=2)
        l1c_rows.append({"c_d": cd_val, **r_t})
    print("[L1c] c_d threshold sweep done", flush=True)

    # M1: Corrected Fig. 5 (even-index alt_idx -> tone A)
    m1_200 = run_fig5_alternating_study(cfg, n_seeds=5, n_tones=240, isi_ms=200.0, standard_selection=standard_selection)
    m1_150 = run_fig5_alternating_study(cfg, n_seeds=5, n_tones=240, isi_ms=150.0, standard_selection=standard_selection)
    c_1to1 = replace(cfg, w_M_chain=4.5)
    m1_1500 = run_fig5_alternating_study(
        c_1to1, n_seeds=5, n_tones=1000, isi_ms=200.0, standard_selection=standard_selection
    )
    m1 = {
        "w55_240tones_200ms": {"stats_D_A_rate": m1_200["stats_D_A_rate"], "stats_P_A_nmda": m1_200["stats_P_A_nmda"]},
        "w55_240tones_150ms": {"stats_D_A_rate": m1_150["stats_D_A_rate"], "stats_P_A_nmda": m1_150["stats_P_A_nmda"]},
        "w45_1000tones_200ms": {"stats_D_A_rate": m1_1500["stats_D_A_rate"], "stats_P_A_nmda": m1_1500["stats_P_A_nmda"]},
    }
    print("[M1] corrected Fig. 5 done", flush=True)

    # M2: Fig. 9 AA vs AB mechanistic resolution — pretrain 1500 AB pairs ONCE and reuse pretrained weights
    pre_events: list[tuple[float, str]] = []
    for k in range(1500):
        t0 = 50.0 + k * 550.0
        pre_events.append((t0, "A"))
        pre_events.append((t0 + 200.0, "B"))
    n_pre_st = int(round((50.0 + 1500 * 550.0 + 300.0) / dt))
    sched_pre = make_tone_schedule(n_pre_st, dt, pre_events, c_1to1.tone_amp, c_1to1.tone_dur_ms)
    nets_0 = [build_network(c_1to1, seed=950 + s) for s in range(5)]
    pre_res = simulate_protocol_batch(c_1to1, nets_0, sched_pre, plasticity_on=True, seeds=[930 + s for s in range(5)])
    nets_pre = [with_learned_weights(nets_0[s], pre_res[s]["W_MP_final"], c_1to1.nmda_ampa_ratio) for s in range(5)]
    print("[M2] 1500-pair pretraining done", flush=True)

    # Build 120-pair Fig. 9 schedule once
    rng9 = np.random.default_rng(910)
    n_rare = 10
    pair_types = ["AB"] * 70 + ["AA"] * n_rare + ["BA"] * n_rare + ["BB"] * n_rare
    rng9.shuffle(pair_types)
    all_pairs = ["AB"] * 20 + list(pair_types)
    ev9, ab_t2, aa_t2, ba_t2, bb_t2 = [], [], [], [], []
    for k, pt in enumerate(all_pairs):
        t0 = 50.0 + k * 1200.0
        ev9.append((t0, pt[0]))
        ev9.append((t0 + 200.0, pt[1]))
        if k >= 20:
            if pt == "AB":
                ab_t2.append(t0 + 200.0)
            elif pt == "AA":
                aa_t2.append(t0 + 200.0)
            elif pt == "BA":
                ba_t2.append(t0 + 200.0)
            else:
                bb_t2.append(t0 + 200.0)
    sched9 = make_tone_schedule(int(round((50.0 + len(all_pairs) * 1200.0 + 300.0) / dt)), dt, ev9, c_1to1.tone_amp, c_1to1.tone_dur_ms)

    def _eval_fig9_from_pre(c_eval: WacongneConfig, pl_on: bool) -> dict[str, Any]:
        res_l = simulate_protocol_batch(c_eval, nets_pre, sched9, plasticity_on=pl_on, seeds=[960 + s for s in range(5)])
        aa_d, ab_d, ba_d, bb_d, aa_n, ab_n, w_pk, w_st = [], [], [], [], [], [], [], []
        for r in res_l:
            p_sum = r["I_NMDA_P_A"] + r["I_NMDA_P_B"]
            aa_n.append(float(np.mean([np.mean(p_sum[_epoch_slice(t0, 10.0, 120.0, dt)]) for t0 in aa_t2])))
            ab_n.append(float(np.mean([np.mean(p_sum[_epoch_slice(t0, 10.0, 120.0, dt)]) for t0 in ab_t2])))
            aa_d.append(float(np.mean([np.mean(r["rate_D_A"][_epoch_slice(t0, 0.0, 60.0, dt)]) for t0 in aa_t2])))
            ab_d.append(float(np.mean([np.mean(r["rate_D_B"][_epoch_slice(t0, 0.0, 60.0, dt)]) for t0 in ab_t2])))
            ba_d.append(float(np.mean([np.mean(r["rate_D_A"][_epoch_slice(t0, 0.0, 60.0, dt)]) for t0 in ba_t2])))
            bb_d.append(float(np.mean([np.mean(r["rate_D_B"][_epoch_slice(t0, 0.0, 60.0, dt)]) for t0 in bb_t2])))
            w_prof = np.mean(r["W_MP_final"][:n_mem_e, N_SUB:], axis=1)
            w_pk.append(float(np.max(w_prof)))
            w_st.append(int(np.argmax(w_prof)))
        return {
            "plasticity_on": pl_on,
            "w_mp_readout_scale": c_eval.w_mp_readout_scale,
            "stats_AA_vs_AB_D_rate": _paired_stats(aa_d, ab_d),
            "stats_AA_vs_AB_P_nmda": _paired_stats(aa_n, ab_n),
            "stats_BA_vs_BB_D_rate": _paired_stats(ba_d, bb_d),
            "W_MA_PB_full_peak_mean": float(np.mean(w_pk)),
            "W_MA_PB_full_peak_stage_mean": float(np.mean(w_st)),
        }

    m2_rows = [_eval_fig9_from_pre(c_1to1, False), _eval_fig9_from_pre(c_1to1, True)]
    best_scale = None
    for sc in (2.0, 4.0, 6.0):
        row = _eval_fig9_from_pre(replace(c_1to1, w_mp_readout_scale=sc), False)
        m2_rows.append(row)
        if best_scale is None and row["stats_AA_vs_AB_D_rate"]["mean_diff"] > 0.0:
            best_scale = sc
    print(f"[M2] Fig. 9 readout sweep done (best_scale={best_scale})", flush=True)
    m2_fig7_check = None
    if best_scale is not None:
        c_best = replace(c_1to1, w_mp_readout_scale=best_scale)
        f7_b = run_fig7_omission_study(c_best, n_seeds=3, n_train_pairs=300, n_test_pairs=150, isi_ms=200.0, pair_soa_ms=550.0)
        m2_fig7_check = {k: v for k, v in f7_b.items() if k != "traces"}

    return {
        "L0_literal": l0,
        "L1a_ca1_literal_sym": l1a_rows,
        "L1b_ca1_temporal_ca": l1b_rows,
        "L1c_ca1_cd_threshold": l1c_rows,
        "M1_fig5_corrected": m1,
        "M2_fig9_resolution": m2_rows,
        "M2_best_readout_scale": best_scale,
        "M2_fig7_at_best_scale": m2_fig7_check,
    }


def run_canonical_single_config_audit(cfg: WacongneConfig, standard_selection: str = "early") -> dict[str, Any]:
    """Evaluate ONE single frozen canonical configuration across ALL 8 paradigms (Figs. 2-9).

    First pilots C_canon_A (ca_scale=1.0, ca_tau_ms=20.0) vs C_canon_B (ca_scale=3.5, ca_tau_ms=0.0)
    at w_M_chain=4.5, w_mp_readout_scale=2.0, selects ONE frozen config, and runs Figs. 2-9 (n=5)
    with zero per-paradigm retuning.
    """
    c_a = replace(cfg, w_M_chain=4.5, ca_scale=1.0, ca_tau_ms=20.0, w_mp_readout_scale=2.0)
    c_b = replace(cfg, w_M_chain=4.5, ca_scale=3.5, ca_tau_ms=0.0, w_mp_readout_scale=2.0)

    pilot: dict[str, Any] = {}
    for label, c_cand in (("C_canon_A_ca1_tau20", c_a), ("C_canon_B_ca35_inst", c_b)):
        f2_p = run_fig2_fig4_oddball_study(c_cand, n_seeds=3, n_tones=240, standard_selection=standard_selection)
        f7_p = run_fig7_omission_study(c_cand, n_seeds=3, n_train_pairs=120, n_test_pairs=80, isi_ms=200.0, pair_soa_ms=550.0)
        pilot[label] = {
            "fig2_10pct_D_rate_d": f2_p["by_prob"]["10pct"]["stats_D_rate"]["cohens_d"],
            "fig2_10pct_P_nmda_d": f2_p["by_prob"]["10pct"]["stats_P_nmda"]["cohens_d"],
            "fig7_PB_ampa_d": f7_p["stats_PB_ampa"]["cohens_d"],
            "fig7_PB_ampa_p": f7_p["stats_PB_ampa"]["p_value"],
        }
        print(f"[Canonical Pilot] {label}: {pilot[label]}", flush=True)

    # Prefer C_canon_A if Fig. 2 & Fig. 7 both hold (eliminates ca_scale > 1), else C_canon_B
    a_ok = pilot["C_canon_A_ca1_tau20"]["fig2_10pct_D_rate_d"] > 1.0 and pilot["C_canon_A_ca1_tau20"]["fig7_PB_ampa_d"] > 1.0
    chosen_label = "C_canon_A_ca1_tau20" if a_ok else "C_canon_B_ca35_inst"
    c_canon = c_a if a_ok else c_b
    print(f"[Canonical] Selected frozen C_canon={chosen_label}", flush=True)

    f3 = run_c2_weber_delay_line_control(c_canon, n_trials=10)
    f2_4 = run_fig2_fig4_oddball_study(c_canon, n_seeds=5, n_tones=2000, standard_selection=standard_selection)
    f5 = run_fig5_alternating_study(c_canon, n_seeds=5, n_tones=1000, isi_ms=200.0, standard_selection=standard_selection)
    f6 = run_fig6_local_global_study(c_canon, n_seeds=5)
    f7 = run_fig7_omission_study(c_canon, n_seeds=5, n_train_pairs=300, n_test_pairs=150, isi_ms=200.0, pair_soa_ms=550.0)
    f8 = run_fig8_duration_and_irregularity_study(c_canon, n_seeds=5)
    f9 = run_fig9_prediction_vs_habituation_study(
        c_canon, n_seeds=5, n_pairs=120, plasticity_on=False, pretrain_ab_pairs=1500, pretrain_inter_pair_ms=550.0
    )

    def _strip(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if not k.startswith("traces")}

    # Extract compact Fig. 4 weight-profile peaks at 10% oddball
    w10 = f2_4["w_mp_by_prob"]["10pct"]
    b_to_a = np.asarray(w10["B_to_A"])
    a_to_a = np.asarray(w10["A_to_A"])

    return {
        "chosen_label": chosen_label,
        "cfg_canon": asdict(c_canon),
        "pilot": pilot,
        "fig3_delay_line": f3,
        "fig2_4_oddball": {
            "by_prob": {str(k): _strip(v) for k, v in f2_4["by_prob"].items()},
            "expr_nmda_oddball_reduction_frac": f2_4["expr_nmda_oddball_reduction_frac"],
            "fig4_10pct_B_to_A_peak": float(np.max(b_to_a)),
            "fig4_10pct_B_to_A_peak_stage": int(np.argmax(b_to_a)),
            "fig4_10pct_A_to_A_peak": float(np.max(a_to_a)),
            "fig4_10pct_A_to_A_peak_stage": int(np.argmax(a_to_a)),
        },
        "fig5_alternating": _strip(f5),
        "fig6_local_global": _strip(f6),
        "fig7_omission": _strip(f7),
        "fig8_duration": _strip(f8),
        "fig9_paired_tones": _strip(f9),
    }
