# jaxfne issue log

Open issues only. Closed entries (I-001…I-014, P-001…P-010, P-013..P-015, P-021..P-026) and
their verdicts are archived byte-for-byte at
`artifacts/archive/0.5.x/ISSUE_LOG_2026-09-27.md` and `artifacts/archive/0.5.x/issues_closed.md`.
A new issue takes the next free P-ID; a solved issue gets a resolution line, then moves to a dated
closed batch beside them (`artifacts/archive/0.5.x/issues_closed_<date>.md`, pinned write-once like
`issues_closed.md`; P-035 and P-036: `issues_closed_2026-10-20.md`; P-038, P-039, P-041 to P-044:
`issues_closed_2026-10-25.md`; from 0.5.8 the batches sit in `artifacts/archive/0.5.x/issues_closed/`,
P-037: `issues_closed_2026-10-26.md`; P-045, P-046, P-049, P-050: `issues_closed_2026-10-27.md`; P-048, P-051, P-054:
`issues_closed_2026-11-03.md`; P-040, P-057 to P-065: `issues_closed_2026-11-21.md`; P-066:
`issues_closed_2026-11-22.md`; P-068: `issues_closed_2026-11-23.md`; P-067, P-069 to P-074, P-077: `issues_closed_2026-11-30.md`;
from 2026-12 one subfolder per month (the folder holds 8 files), P-075, P-078: `2026-12/issues_closed_2026-12-01.md`; P-047, P-076, P-079: `2026-12/issues_closed_2026-12-02.md`; P-053, P-055: `2026-12/issues_closed_2026-12-04.md`).

Entry fields: date, type (`BUG` `FRICTION` `DOC` `PERF` `SCIENCE` `IDEA`),
area, observation, severity, minimal reproduction, expected, actual, evidence,
possible future change.

## Open

Moved to 0.5.11 by Hamm (2026-11-23, plan §10.3 item 2; P-076 on 2026-11-30) and returned to Open on
2026-12-01, when 0.5.10 was published. Each entry keeps its closing check (milestone routing per archived `/mnt/f/warehouse/jaxfne/archive_pre_v0514_2026-12-10/artifacts/etudes/meta/plans/release_plan_0.5.9-0.6.0.md`: `P-056`/`T-90` -> `0.5.12`, `P-052` -> `0.5.12` `D03`/`S3`; `P-053` `CLOSED — NOT_REPRODUCED` and `P-055` `FIXED` archived in `2026-12/issues_closed_2026-12-04.md`).

### P-052

- Status 2026-11-03: the implementation part is closed (sigmoid_beta, 2026-10-27, below); open is only
  whether the surrogate gradient is fit for training (Hamm, deferred to 0.5.10). Proposed closing check
  (external audit 2026-11-03): surrogate-based optimization improves a prespecified forward-model loss on
  held-out tasks across seeds and horizons; agreement with finite differences is neither necessary nor
  sufficient.
- Date: 2026-10-27. Type: SCIENCE. Area: gradient path of the Izhikevich dense route
  (`jaxfne/optim/handles.py`, `SurrogateConfig` in `_runtime_config.py`). Severity: high for any
  training or credit-assignment claim; none for forward simulation.
- The hard spike threshold carries no derivative, and the surrogate exists only at the loss
  (sigmoid soft rate on `V_m`); `SurrogateConfig` is a declaration only. So the gradient never
  crosses from one neuron to another through `W . spikes`. Reproduction
  (`scripts/perf/recurrent_grad_check.py`, N=20 E/PV, 2000 steps, float64, CPU): Jacobian of
  per-neuron mean `V_m` w.r.t. per-neuron `a`, off-diagonal max 0 (0 of 380 nonzero), while a
  central finite difference on `a[0]` moves all 19 other neurons' mean `V_m` (max 3.8 mV per unit).
  The compiled gradient at N=3200 has one dot (forward `W @ spikes`) and no transpose in the
  backward loop, so gradient timings (precision profile 2026-10-27) are a lower bound on training.
- Possible change: a kernel-level surrogate (`custom_jvp` on the spike threshold, e.g. the declared
  `straight_through` or `sigmoid_beta`), then the same check shows nonzero off-diagonal entries
  matching the surrogate derivative. Which surrogate is Hamm's call (it defines the training model).
- Resolved 2026-10-27 (Hamm chose sigmoid_beta): `RuntimeConfig(surrogate=SurrogateConfig("sigmoid_beta",
  beta))` emits spikes through `emitters.spike_sigmoid_beta` on the dense default-order route; forward
  outputs are bit-identical, other routes refuse it (`tests/test_surrogate_gradient.py`). The check now
  shows Wᵀ in the backward graph and nonzero off-diagonal entries, whose direction disagrees with the
  finite difference (corr -0.2 to -0.4) and whose norm grows with T; record in
  `artifacts/runs/perf/profiles/precision_058.md`. The slope and whether a surrogate that disagrees with
  the finite difference is fit for training stay open (Hamm).
- 2026-11-03: deferred to 0.5.10 (Hamm); the 0.5.9 changelog entry states the surrogate is not validated for
  training.
- 2026-11-08 (Hamm, O-85): the finite-difference disagreement and the growth with T stand as recorded
  properties; fitness is decided by the held-out training-loss check above, preregistered and run in 0.5.11
  (todo 24).
- 2026-11-23 (Hamm): moved to 0.5.11. Closes when: the preregistered held-out training-loss check (O-85, R58) is
  run and scored.
- **2026-12-04 (`0.5.12` `D03` — `BOUNDED — HORIZON_LIMITED (T <= 500 fit; T = 1000 negative)`, zero post-hoc retuning):** Executed `issues_p052_p053_p055_audit.md §3` (`N=100` E/PV, `dt=0.1 ms`, `lr=1e-2`, `40` Adam steps, `clip=1e3`, `seeds=[101..110]` (`n=10`), `heldout_seeds=[201..208]`, `T1` `{250, 500, 1000}`, `T2` `{500, 1000}`, `float32` RTX A4000 `D` + `Regime HI` `highest` spot-check + `float64` CPU spot-check) in `/mnt/f/warehouse/jaxfne/v0512_campaign/p052_surrogate_heldout_receipt.json` (`tests/test_p052_surrogate_heldout.py`):
  - **`T <= 500` (`T1 T=250, 500`, `T2 T=500`):** `sigmoid_beta` (`beta in {1.0, 5.0, 10.0}`) strictly outperforms `hard_spike` (`p = 0.001953` raw, Holm-Bonferroni `p_adj = 0.0293 < 0.05` across all 15 `(task, T, beta)` tests; `dz = +2.23..+25.98`, `gmax <= 0.0083`) and beats `frozen_init` and `shuffled_null` (`p = 0.0039..0.027`, except `T2 T=500 beta=10.0` `p = 0.0547`). `Regime HI` (`highest` matmul precision) on `T1 T=500` matches (`hard=0.000415 -> surr=0.000204/0.000306/0.000347`, `p = 0.001953`), ruling out TF32 artifact. CPU `float64` spot-check (`seed=101, T=250, beta=5.0`): `frozen_soft=0.001651 -> surr_soft=0.001000`, `all_finite=True`.
  - **`T = 1000` (`T1`, `T2`):** Surrogate gradient norm amplifies (`gmax` up to `1.7677` on `T1` and `3.0674` on `T2` at `beta=10.0`), and `sigmoid_beta` **fails to beat** `hard_spike` (`delta_mean < 0` on all 6 `T=1000` cells, `p = 0.001953..0.193`) or `shuffled_null`. **Disposition:** `sigmoid_beta` is fit for held-out training at `T <= 500` steps and **unfit / outperformed at `T >= 1000` steps**.

### P-056

- Date: 2026-10-20, recorded 2026-11-06 (was O-56 on the `_temp_kernel-lfp` lane). Type: SCIENCE. Area: hybrid
  kernel LFP (`jaxfne.fields.kernel_lfp`) of a column on the AdEx route (Billeh 2020 wiring, Hagen 2016 cells,
  iSTDP settle). Severity: medium for any laminar-spectrum claim from that column.
- Observation: in the lane pilot, deep layers carry under 0.5% of the L2/3 LFP power; no deep alpha-beta peak.
- Expected: deep-layer alpha-beta power, as in laminar recordings.
- Possible change: settle the column longer, then attribute the deficit (inferred candidates: deep-layer rates,
  kernel amplitude of deep pyramids, coherence radius). Closes when a settled column shows deep alpha-beta power
  or the cause is named. Discriminator plan (static, not run): `p053_p056_source_audit_2026-11-13.md`.
- 2026-11-23 (Hamm): moved to 0.5.11 while the S08 inputs (population map, per-class N, weights, drive, deep-power
  threshold) are unset. Closes when: as above (T-90).
- **2026-12-05 (`0.5.13` `A03` — `BOUNDED — DEEP_POWER_PRESENT_NO_RHYTHMIC_PEAK`, zero post-hoc retuning):** Executed 4-class AdEx (`E/PV/SOM` Tahvili et al. 2026 + `VIP` Pronneke et al. 2015 Table 1) + explicit `L1` + Billeh (2020) `N=4,000` (`5` seeds `0..4`, `T=12 s` = `2 s` settle + `10 s` Welch, `dt=0.1 ms`, RTX A4000 CUDA `Regime HI`) in `/mnt/f/warehouse/jaxfne/v0513_campaign/p056_s08_column_receipt.json` (archived `/mnt/f/warehouse/jaxfne/archive_pre_v0514_2026-12-10/artifacts/programme/design/plans/v0513/p056_s08_column_study.md`, `tests/test_adex_vip_and_p056_controls.py`):
  - **Deep power:** `S08_4class_full` apical `R_L5 = 5.399 ± 0.521`, `R_L6 = 3.231 ± 0.214` (basal seed-0 sensitivity `2.902 / 7.213`), ruling out `R < 0.005` once whole-cell cancellation (`< 1e-12 mV`) is avoided and deep layers fire actively (`E=0.88, L5=1.67, L6=5.34 Hz`).
  - **Matched controls (`n=5`, Holm-Bonferroni):** Cellular `VIP -> SOM` significantly shifts `R_L6` (`n = 5`, `3.231 -> 3.847`, `dz = -2.033`, `p_holm = 0.0418`); anatomical `L1` merge shifts `R_L6` (`3.231 -> 2.934`, `dz = +1.551`, `p_holm = 0.0768`); `iSTDP-off` and fixed-grown controls are non-significant (`p_holm = 0.227–0.527`).
  - **Shuffle null (`100` perms/seed):** `8–25 Hz` peak prominence (`1.676 / 1.582`) does NOT exceed the 99th-percentile spike-time shuffle null (`L5 2.322–2.522` / `L6 2.970–3.336`), establishing that deep `8–25 Hz` power under unpatterned Poisson drive is broadband/anatomical rather than an emergent rhythmic oscillation.
