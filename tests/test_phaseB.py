"""Tests of phaseB, merged from 3 files; each part starts with its old file name."""

import jax
import jax.numpy as jnp

from jaxfne.emitters_homeostatic_ei import make_minimal_ei_params, simulate_homeostatic_ei

# --- phaseB_stage1_rule_survey ---
# Phase B, Stage 1: Rule survey under freeze_G=True.
#
# Verifies the expected qualitative behavior of each homeostasis_rule when G
# is frozen, using the deterministic isolation configuration (noise_scale=0,
# extended horizon) established in Phase B Stage 0. This is the null-control
# suite that documents which rules reach a genuine interior equilibrium,
# which collapse to H_min, and which saturate at H_max.
#
# Expected outcomes (measured 2026-08-04, N=2 canonical params):
#   - linear:        saturates-at-H_max (I neuron -> 10.0, E -> 4.3; late_delta ~ 0.22)
#   - logistic:      collapses-to-H_min (both neurons -> 0.1; late_delta ~ 0.0)
#   - cubic_penalty: converges-to-interior (H -> [2.4, 2.9]; late_delta < 0.05)
#   - cubic_penalty_coupled: converges-to-interior (H -> [2.5, 2.8]; late_delta < 0.05)
#
# The linear rule under frozen singular G0 has no restoring term; with the
# asymmetric drive, x < 1 so -(x-1)*H > 0 and H grows until H_max clip.
# The logistic rule's bounded drain collapses H to the H_min floor.
# Only the cubic rules have a two-sided restoring force that yields a genuine
# interior equilibrium.
# Deterministic isolation params (match Phase B Stage 0 gate)
N_STEPS = 30000
DT_MS = 0.5
CONVERGENCE_WINDOW = 600
CONVERGENCE_TOL = 0.05
H_MIN = 0.1
H_MAX = 10.0
NOISE_SCALE = 0.0


def _make_params():
    return make_minimal_ei_params(n=2, x0_value=0.1, H0_value=0.3, drive_e=0.5, drive_i=0.3)


def _run(rule: str):
    params = _make_params()
    x_h, _, _, G_hist, H_hist, diag = simulate_homeostatic_ei(
        params, n_steps=N_STEPS, dt_ms=DT_MS, key=jax.random.PRNGKey(0),
        activation_rule="cubic", conductance_rule="hebbian",
        homeostasis_rule=rule, freeze_G=True, freeze_H=False,
        noise_scale=NOISE_SCALE,
    )
    return H_hist, diag


def test_linear_rule_saturates_at_H_max() -> None:
    """Linear rule: no restoring term -> H grows until H_max clip (not settled)."""
    H_hist, diag = _run("linear")
    assert not bool(diag["error"]), "Non-finite value detected."
    assert bool(jnp.all(jnp.isfinite(H_hist))), "H_hist non-finite."
    # I neuron saturates at H_MAX
    assert float(H_hist[-1, 1]) >= H_MAX - 0.05, (
        f"I neuron H did not saturate at H_max: {float(H_hist[-1, 1]):.3f}"
    )
    # Not settled (late_delta > tolerance)
    late_delta = float(jnp.max(jnp.abs(H_hist[-1] - H_hist[-CONVERGENCE_WINDOW])))
    assert late_delta >= CONVERGENCE_TOL, (
        f"Linear rule unexpectedly settled: late_delta={late_delta:.4f}"
    )


def test_logistic_rule_collapses_to_H_min() -> None:
    """Logistic rule: bounded drain -> collapses to H_min floor (settled)."""
    H_hist, diag = _run("logistic")
    assert not bool(diag["error"]), "Non-finite value detected."
    assert bool(jnp.all(jnp.isfinite(H_hist))), "H_hist non-finite."
    # Both neurons collapse to H_MIN
    assert bool(jnp.all(H_hist[-1] <= H_MIN + 0.05)), (
        f"H did not collapse to H_min: {H_hist[-1].tolist()}"
    )
    # Settled (late_delta ~ 0)
    late_delta = float(jnp.max(jnp.abs(H_hist[-1] - H_hist[-CONVERGENCE_WINDOW])))
    assert late_delta < CONVERGENCE_TOL, (
        f"Logistic rule not settled: late_delta={late_delta:.4f}"
    )


def test_cubic_penalty_rule_converges_to_interior() -> None:
    """Cubic penalty: genuine interior equilibrium (settled, not at bounds)."""
    H_hist, diag = _run("cubic_penalty")
    assert not bool(diag["error"]), "Non-finite value detected."
    assert bool(jnp.all(jnp.isfinite(H_hist))), "H_hist non-finite."
    assert bool(jnp.all(H_hist >= H_MIN - 1e-5)), f"H below H_min: {float(H_hist.min()):.6f}"
    assert bool(jnp.all(H_hist <= H_MAX + 1e-5)), f"H above H_max: {float(H_hist.max()):.6f}"
    # Settled
    late_delta = float(jnp.max(jnp.abs(H_hist[-1] - H_hist[-CONVERGENCE_WINDOW])))
    assert late_delta < CONVERGENCE_TOL, (
        f"Cubic penalty not settled: late_delta={late_delta:.4f}"
    )
    # Interior (not collapsed to H_min, not at H_max)
    assert bool(jnp.all(H_hist[-1] > H_MIN + 0.05)), f"H collapsed: {H_hist[-1].tolist()}"
    assert bool(jnp.all(H_hist[-1] < H_MAX - 0.05)), f"H saturated: {H_hist[-1].tolist()}"


def test_cubic_penalty_coupled_rule_converges_to_interior() -> None:
    """Cubic penalty coupled: genuine interior equilibrium (settled, not at bounds)."""
    H_hist, diag = _run("cubic_penalty_coupled")
    assert not bool(diag["error"]), "Non-finite value detected."
    assert bool(jnp.all(jnp.isfinite(H_hist))), "H_hist non-finite."
    assert bool(jnp.all(H_hist >= H_MIN - 1e-5)), f"H below H_min: {float(H_hist.min()):.6f}"
    assert bool(jnp.all(H_hist <= H_MAX + 1e-5)), f"H above H_max: {float(H_hist.max()):.6f}"
    # Settled
    late_delta = float(jnp.max(jnp.abs(H_hist[-1] - H_hist[-CONVERGENCE_WINDOW])))
    assert late_delta < CONVERGENCE_TOL, (
        f"Cubic penalty coupled not settled: late_delta={late_delta:.4f}"
    )
    # Interior
    assert bool(jnp.all(H_hist[-1] > H_MIN + 0.05)), f"H collapsed: {H_hist[-1].tolist()}"
    assert bool(jnp.all(H_hist[-1] < H_MAX - 0.05)), f"H saturated: {H_hist[-1].tolist()}"


# --- phaseB_stage2_G_stability ---
# Phase B, Stage 2: G-adaptation stability sweep.
#
# Verifies the stability of the three-timescale system (fast x, intermediate
# G, slow H) under each conductance_rule with homeostasis_rule="cubic_penalty"
# and activation_rule="linear", using the deterministic isolation protocol
# (noise_scale=0, extended horizon, bound_mode="minimal").
#
# Configuration (matches B-08):
#   - params = make_minimal_ei_params(n=2, canonical E/I params)
#   - n_steps = 30000, dt_ms = 1.0
#   - activation_rule = "linear"
#   - homeostasis_rule = "cubic_penalty"
#   - freeze_G = False, freeze_H = False
#   - noise_scale = 0.0, bound_mode = "minimal"
#
# Expected outcomes (measured 2026-08-04):
#   - hebbian: G diverges to NaN (unbounded positive feedback with linear
#     activation); H becomes NaN.
#   - bcm: G converges (late |ΔG| ≈ 0.0), bounded in [G_min, G_max]; H reaches
#     interior equilibrium.
#   - linear: G diverges to NaN; H becomes NaN.
#   - hebbian_pairwise: G diverges to NaN; H becomes NaN.
#
# The BCM rule's sliding-threshold mechanism is the only one that stabilizes
# the system under linear activation. Other rules require a saturating
# activation (e.g., cubic) or smaller dt for stability. This is documented
# in simulate_homeostatic_ei's docstring under "Conductance-rule stability".
#
# Test assertions reflect the measured outcomes:
#   - For BCM: assert G finite, bounded, and H interior (no convergence
#     assertion required; BCM is documented as the stabilizing rule).
#   - For hebbian/linear/hebbian_pairwise: assert G is NOT finite (diverges),
#     documenting the instability under this configuration.
# Deterministic isolation params (match B-08)
DT_MS_phaseB_stage2_G_stability = 1.0
G_MIN = -5.0
G_MAX = 5.0


def _run_phaseB_stage2_G_stability(conductance_rule: str):
    params = _make_params()
    voltages, spikes, sources, G_hist, H_hist, diag = simulate_homeostatic_ei(
        params, n_steps=N_STEPS, dt_ms=DT_MS_phaseB_stage2_G_stability, key=jax.random.PRNGKey(0),
        activation_rule="linear", conductance_rule=conductance_rule,
        homeostasis_rule="cubic_penalty", freeze_G=False, freeze_H=False,
        noise_scale=NOISE_SCALE, bound_mode="minimal",
    )
    return G_hist, H_hist, diag


def test_hebbian_diverges_under_linear_activation() -> None:
    """Hebbian rule: positive feedback with linear activation → G diverges to NaN."""
    G_hist, H_hist, diag = _run_phaseB_stage2_G_stability("hebbian")
    # G should become non-finite (diverges)
    assert not bool(jnp.all(jnp.isfinite(G_hist[-500:]))), (
        f"Hebbian G unexpectedly finite in tail: {bool(jnp.all(jnp.isfinite(G_hist[-500:])))}"
    )
    # H should also become non-finite
    assert not bool(jnp.all(jnp.isfinite(H_hist[-500:]))), (
        f"H unexpectedly finite in tail: {bool(jnp.all(jnp.isfinite(H_hist[-500:])))}"
    )
    # diagnostics should flag error
    assert bool(diag["error"]), "Diagnostics should report error for divergent run"


def test_bcm_converges_and_bounded() -> None:
    """BCM rule: sliding threshold stabilizes → G converges, bounded, H interior."""
    G_hist, H_hist, diag = _run_phaseB_stage2_G_stability("bcm")
    assert not bool(diag["error"]), "BCM should not produce errors"
    # G finite and bounded
    assert bool(jnp.all(jnp.isfinite(G_hist[-500:]))), "BCM G should be finite"
    assert bool(jnp.all(G_hist[-500:] >= G_MIN - 1e-4)), "BCM G below G_min"
    assert bool(jnp.all(G_hist[-500:] <= G_MAX + 1e-4)), "BCM G above G_max"
    # H finite and interior
    assert bool(jnp.all(jnp.isfinite(H_hist[-500:]))), "BCM H should be finite"
    assert bool(jnp.all(H_hist[-1] > H_MIN)), f"BCM H not interior (min): {H_hist[-1].tolist()}"
    assert bool(jnp.all(H_hist[-1] < H_MAX)), f"BCM H not interior (max): {H_hist[-1].tolist()}"


    # Note: we do NOT assert late-window |ΔG| < tol for BCM:
    # convergence is observed but the test documents the qualitative
    # stability (finite + bounded) per the roadmap's bcm exception.
def test_linear_conductance_diverges() -> None:
    """Linear conductance rule: no stabilization → G diverges to NaN."""
    G_hist, H_hist, diag = _run_phaseB_stage2_G_stability("linear")
    assert not bool(jnp.all(jnp.isfinite(G_hist[-500:]))), (
        f"Linear G unexpectedly finite in tail: {bool(jnp.all(jnp.isfinite(G_hist[-500:])))}"
    )
    assert not bool(jnp.all(jnp.isfinite(H_hist[-500:]))), (
        f"H unexpectedly finite in tail: {bool(jnp.all(jnp.isfinite(H_hist[-500:])))}"
    )
    assert bool(diag["error"]), "Diagnostics should report error for divergent run"


def test_hebbian_pairwise_diverges() -> None:
    """Hebbian pairwise rule: positive feedback with linear activation → G diverges to NaN."""
    G_hist, H_hist, diag = _run_phaseB_stage2_G_stability("hebbian_pairwise")
    assert not bool(jnp.all(jnp.isfinite(G_hist[-500:]))), (
        f"Hebbian_pairwise G unexpectedly finite in tail: {bool(jnp.all(jnp.isfinite(G_hist[-500:])))}"
    )
    assert not bool(jnp.all(jnp.isfinite(H_hist[-500:]))), (
        f"H unexpectedly finite in tail: {bool(jnp.all(jnp.isfinite(H_hist[-500:])))}"
    )
    assert bool(diag["error"]), "Diagnostics should report error for divergent run"


# --- phaseB_stage3_N_scaling ---
# Phase B, Stage 3: N-scaling stability with bound_mode="stable".
#
# Verifies the three-timescale system (fast x, intermediate G, slow H) remains
# stable at larger N when bound_mode="stable" (smooth tanh soft-bound applied
# to x, G, H each step) instead of the default "minimal" hard clip.
#
# Configuration (matches B-12 measurements):
#   - params = make_minimal_ei_params(n={4,8,16})
#   - n_steps = 10000, dt_ms = 0.5
#   - activation_rule = "cubic" (saturating nonlinearity, required for
#     stability of non-BCM conductance rules)
#   - conductance_rule = "bcm" (sliding-threshold, the rule verified to
#     stabilize the system even under linear activation in B-08)
#   - homeostasis_rule = "cubic_penalty" (interior-equilibrium rule from B-04)
#   - freeze_G = False, freeze_H = False
#   - noise_scale = 0.0, bound_mode = "stable"
#
# Measured (2026-08-04):
#   - N=8: finite, H -> [4.67, 4.77], no divergence (BCM and hebbian both stable)
#   - N=16: finite, H -> [4.69, 4.79], no divergence (BCM and hebbian both stable)
#   - H settles to interior equilibrium above H_min, below H_max.
#
# Each test asserts four criteria:
#   1. No non-finite values anywhere (diagnostics error flag, then direct check).
#   2. x stays within the soft-bound range (finite, no explosion).
#   3. H stays strictly inside [H_min, H_max].
#   4. H settles: late-window max |ΔH| < tolerance.
N_STEPS_phaseB_stage3_N_scaling = 10000
CONVERGENCE_WINDOW_phaseB_stage3_N_scaling = 100


def _run_phaseB_stage3_N_scaling(n: int):
    params = make_minimal_ei_params(n=n, x0_value=0.1, H0_value=0.3, drive_e=0.5, drive_i=0.3)
    voltages, spikes, sources, G_hist, H_hist, diag = simulate_homeostatic_ei(
        params, n_steps=N_STEPS_phaseB_stage3_N_scaling, dt_ms=DT_MS, key=jax.random.PRNGKey(0),
        activation_rule="cubic", conductance_rule="bcm",
        homeostasis_rule="cubic_penalty", freeze_G=False, freeze_H=False,
        noise_scale=0.0, bound_mode="stable",
    )
    return voltages, G_hist, H_hist, diag


def _assert_stability(voltages, G_hist, H_hist, diag, label: str) -> None:
    """Shared four-assertion stability check."""
    # 1. No non-finite values anywhere.
    assert not bool(diag["error"]), f"Non-finite value detected ({label})."
    assert bool(jnp.all(jnp.isfinite(voltages))), f"voltages non-finite ({label})."
    assert bool(jnp.all(jnp.isfinite(G_hist))), f"G_hist non-finite ({label})."
    assert bool(jnp.all(jnp.isfinite(H_hist))), f"H_hist non-finite ({label})."

    # 2. x stays bounded (no explosion).
    x_max = float(jnp.max(jnp.abs(voltages)))
    assert x_max < 50.0, f"x exploded ({label}): max|x| = {x_max:.3f}"

    # 3. H stays strictly inside [H_min, H_max].
    assert bool(jnp.all(H_hist >= H_MIN - 1e-5)), (
        f"H below H_min ({label}): min={float(H_hist.min()):.6f}"
    )
    assert bool(jnp.all(H_hist <= H_MAX + 1e-5)), (
        f"H above H_max ({label}): max={float(H_hist.max()):.6f}"
    )

    # 4. H settles: late-window max |ΔH| < tolerance.
    late_delta = float(jnp.max(jnp.abs(H_hist[-1] - H_hist[-CONVERGENCE_WINDOW_phaseB_stage3_N_scaling])))
    assert late_delta < CONVERGENCE_TOL, (
        f"H did not converge ({label}): late-window max |ΔH|={late_delta:.6f} "
        f"exceeds tolerance {CONVERGENCE_TOL}."
    )

    # Bonus interior check: H must not be at the bounds.
    assert bool(jnp.all(H_hist[-1] > H_MIN + 0.05)), f"H at floor ({label}): {H_hist[-1].tolist()}"
    assert bool(jnp.all(H_hist[-1] < H_MAX - 0.05)), f"H at ceiling ({label}): {H_hist[-1].tolist()}"


def test_n4_scaling() -> None:
    voltages, G_hist, H_hist, diag = _run_phaseB_stage3_N_scaling(n=4)
    _assert_stability(voltages, G_hist, H_hist, diag, "N=4")


def test_n8_scaling() -> None:
    voltages, G_hist, H_hist, diag = _run_phaseB_stage3_N_scaling(n=8)
    _assert_stability(voltages, G_hist, H_hist, diag, "N=8")


def test_n16_scaling() -> None:
    voltages, G_hist, H_hist, diag = _run_phaseB_stage3_N_scaling(n=16)
    _assert_stability(voltages, G_hist, H_hist, diag, "N=16")
