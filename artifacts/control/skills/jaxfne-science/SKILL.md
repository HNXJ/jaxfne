---
name: jaxfne-science
description: Scientific simulation, falsification, HDP/TFNE analysis, Etudes, and quantitative evidence.
metadata:
  audience: agents
---
# jaxfne scientific procedure

## WHEN
SCIENCE work: scientific simulation, falsification, HDP/TFNE analysis, Etudes, and quantitative evidence.

## AUTHORITIES
1. Repository `artifacts/AGENTS.md` (required tests, evidence pipeline).
2. Protocol rules (e.g. `docs/theory/doctrine/rbs_rbd_hdp.md`).

## RULES
- Numerical dtype is part of the declared protocol. Release gates and the current etudes use float32. Do not promote arrays to float64 unless that protocol says so.
- Hypothesis, observables, nulls, protocol, metrics, and acceptance criteria declared beforehand.
- Failed prospective runs are preserved (never tuned after observing validation).
- No biological mechanism inferred beyond implemented model; proxy quantities have explicit status.
- RBS: H is finite-dimensional relative state; H != homeostasis.
- Layer flow: backend receipts (`score_p6.json`, `manifest.json`) -> midend ledgers/skills (`LEDGER.md`, `RESULT_P6.md`) -> frontend docs/dashboard (`docs/`, `dashboard/models/*.md`, `dashboard/notebooks/*.html`); never leak internal machinery into researcher-facing prose.
- Every script under `artifacts/` or `scripts/` importing `jaxfne` must insert `Path(__file__).resolve().parents[N]` into `sys.path` first and assert `"site-packages" not in jaxfne.__file__` (`P-025`).
- Claim-conditioned verification: plan evidence from the scientific claim
  (V=V(claim)) — a "runs" claim needs execution, a rate claim needs signal
  analysis plus numerical adequacy, a plasticity claim needs an intervention
  on the mutable rule.
- Pre-simulation timestep & drive diagnostic (diagnosis-before-optimization): before multi-`dt` runs or parameter tuning, verify (i) per-step vs ZOH-scaled tonic drive (`jaxfne.emitters_lif.zoh_lif_drive_step`, $I_{\mathrm{step}} = I_{\mathrm{cont}} \tau_m (1 - e^{-\Delta t / \tau_m})$, and `jaxfne.emitters_lif.phi_step_avg` for conductance step averaging), (ii) Poisson event-rate scaling (`p = lambda * dt` and impulse vs current units), (iii) synaptic charge normalization and exact fan-out accounting (`jaxfne.emitters_lif.count_outgoing_synaptic_events`), and (iv) hard refractory `t_ref_ms` vs soft `tau_rp_ms` (which is inert when `eta_rp_mV=0`). Test firing-rate invariance across `dt` on a development seed before consuming held-out seeds.
- Explicit `dtype="float64"` in precision checks: `jaxfne.enable_x64()` (or `jax.config.update("jax_enable_x64", True)`) alone does not override `RuntimeConfiguration` or `Simulation`'s `dtype="float32"` default; always pass `dtype="float64"` explicitly and assert realized `sig.V_m.dtype == np.float64`.
- Causal vs. statistical connectivity boundaries: Granger directionality (`DAI`) measures statistical predictive dependence, not causal synaptic transmission without known connectivity or perturbation interventions.
- Static vs. temporal learning boundaries: static feature reconstruction (e.g., Hebbian PC on static patterns) does not automatically transfer to temporal sequence prediction; separate static and temporal-transition evaluation explicitly.

## STEPS
1. Declare protocol and falsification criteria before run.
2. Use smallest model capable of falsifying the claim; reuse package-native operators.
3. Verify metric definitions on simple known data before interpreting results.
4. Run prospective simulation, record raw + interpretation receipts, and export per-paper replicator notebooks via `scripts/export_dashboard_notebook.py`.

## STOP
- Missing control/null; ambiguous metric definition; unrecorded prospective run.

## VERIFY
- Receipt with exact parameter and hash provenance.

## DONE
- Evidence preserved with declared polarity (POSITIVE, NEGATIVE, UNRESOLVED).
