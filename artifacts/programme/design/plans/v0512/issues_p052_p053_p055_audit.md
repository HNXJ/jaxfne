# Known Issues Audit (`P-055`, `P-053`, `P-052`, `P-056` / `T-90`) — Block `B-2026-12-03-4`

Audited on `dev@236ef997` (`0` edits inside `jaxfne/`, `artifacts/etudes/papers/pcl/port/run_tuning.py`, or `artifacts/assurance/issue_log/ISSUE_LOG.md`). Warehouse receipts: `/mnt/f/warehouse/jaxfne/v0512_campaign/{p055_replay_135_0_0_0.json,p053_discriminators_236ef997.json}` (`SHA256SUMS.txt`).

---

## 1. `P-055` Root-Cause Proof (Status Preserved `REJECT` Until `B-2026-12-03-5` Closure)

**Authority status rule:** `artifacts/assurance/issue_log/ISSUE_LOG.md:86-107` keeps **`P-055` = `REJECT`** throughout Block `B-2026-12-03-4`. Both `run_tuning.py` and `ISSUE_LOG.md` stay untouched here; closure executes in **`B-2026-12-03-5`** once the fix, unit regression test, and full 16-file `test7` core rerun pass independent non-writer review.

### 1.1 Exact Replay & Refutation of `exp()` ULP Hypothesis
Replaying `/mnt/f/warehouse/pcl/data/PCL_datasets_and_networks/grating/counterphase_gratingComplex/test7/135/0/0/0.npz` (`cSTDP3`, `--inhibition no-local`, `learning=False`, `27,918` events to `t <= 160000 us`) reproduces the archived warehouse streams through index `2300` (`wh_numba_match_2300=true`, `wh_core_match_2300=true`):
- Simple spikes are `100%` identical (`138` spikes) to `160000 us`.
- First divergence (`idx=2262`, `t=153986 us`): complex cell **`797`** (`global_idx = 5184 + 797 = 5981`) spikes `[79021, 153986]` in Numba/Python (`V = 2.112081385322187 mV -> +1.1242117760960626 mV >= 3.0 mV`) vs `[79021, 154989]` in buggy Core (`V = 1.8915234574161661 mV -> 2.9787966910181636 mV < 3.0 mV`).
- Before `153986 us`, **`6,335 / 6,336` cells agree within `<= 3.55e-14 mV`** (`top_10_diffs_before_153986` max `3.5527e-14 mV` on cell `2110`). ONLY complex cell `797` diverges (`-0.2205579279060208 mV`), refuting the `2026-11-12` `libm math.exp` vs XLA ULP accumulation claim.

### 1.2 Verified Root Cause (`artifacts/etudes/papers/pcl/port/run_tuning.py:230-233`)
Under `--inhibition no-local` (`local_s=False` and `local_c=False`), lines `231` and `233` assign **colliding singleton group IDs**:
```python
if not net.local_s:
    groups[:ns] = ns + nc + np.arange(ns, dtype=np.int64)
if not net.local_c:
    groups[ns:] = ns + nc + np.arange(nc, dtype=np.int64)
```
Because both start at `ns + nc = 6336`, `groups[c] == groups[ns + c] == ns + nc + c` for every `c < nc` (`0..1151`). Specifically, simple cell `797` and complex cell `797` (`global_idx=5981`) share group `7133`, collapsing `blocks["members"].shape` from `(6336, 1)` to **`(5184, 2)`** (`weights_max_abs = 0.0`). Whenever simple cell `797` spikes (`t = 91991 us`), `_cascade` (`jaxfne/emitters_lif.py:1529-1531`) dispatches `_inhibit_vec` across groupmates with `wts = 0.0`, which still evaluates `Vd - wts - R - Ad` (`Ad = 0` on complex cells) and subtracts spurious refractory potential:
$$R_{\mathrm{spurious}}(91991) = \Delta_{\mathrm{RP}} \exp\!\left(-\frac{91991 - 79021}{\tau_{\mathrm{RP}}}\right) = 10.0 \exp\!\left(-\frac{12970}{5000}\right) = 0.7472055928589216\ \mathrm{mV}.$$

### 1.3 Analytic Decay & In-Memory Counterfactual Proof (`p055_replay_135_0_0_0.json`)
Comparing buggy Core vs pure-Python `PCLEventRef` (`tau_m_c = 50000.0 us`) across five event timestamps matches `-R_spurious(91991) * exp(-(t - 91991) / 50000.0)` to **`<= 2.22e-15 mV`**:

| `t_us` | `ev_count` | `py_V_at_t` (mV) | `bug_core_V_at_t` (mV) | `core - py` (mV) | Analytic `-R*exp(-dt/tau_m)` | Residual (mV) |
|---:|---:|---:|---:|---:|---:|---:|
| `91991` | `7862` | `-11.201398478682213` | `-11.948604071541137` | `-0.7472055928589239` | `-0.7472055928589216` | `-2.22e-15` |
| `93990` | `8249` | `-10.324955024098092` | `-11.042876624880927` | `-0.7179216007828355` | `-0.7179216007828347` | `-7.77e-16` |
| `101015` | `9760` | `-8.278081448967018` | `-8.901900517453644` | `-0.6238190684866254` | `-0.6238190684866265` | `+1.11e-15` |
| `151019` | `21720` | `1.1491542676382343` | `0.9196824158137598` | `-0.2294718518244745` | `-0.22947185182447435` | `-1.39e-16` |
| `153000` | `22713` | `2.112081385322187` | `1.8915234574161661` | `-0.2205579279060208` | `-0.22055792790602052` | `-2.78e-16` |

Monkey-patching ONLY line `233` in memory (`groups[ns:] = ns + nc + ns + np.arange(nc, dtype=np.int64)`, **`0` edits to `jaxfne/`**) yields:
- Mode group/member invariants: `full` (`117`, `[117, 64]`), `local-only` (`117`, `[117, 64]`), `no-local` (**`6336`**, **`[6336, 1]`**), `no-local-simple` (`5220`, `[5220, 32]`).
- Full `135/0/0/0.npz` slice (`t <= 160000 us`, `27,918` events, CPU float64 vs `numba`): **`138` simple spikes** and **`2,537` complex spikes**, `simple_counts_equal=true`, `complex_counts_equal=true`, `simple_times_and_cells_equal=true`, `complex_times_and_cells_equal=true`, **`all_spikes_exact_equal_to_160ms=true`** (cell `797` restored to `[79021, 153986]`).

**Exact `B-2026-12-03-5` closure plan (`D01`):**
1. Apply the 1-line disjoint-ID fix at `artifacts/etudes/papers/pcl/port/run_tuning.py:233`.
2. Add a pytest checking `_core_tables` uniqueness/shapes across all 4 `--inhibition` modes + exact `135/0/0/0.npz` slice parity (`simple` & `complex` spike counts/times/cells).
3. Run all `16` `test7` core replays (`--engine core --inhibition no-local`) and compare bit-for-bit against `/mnt/f/warehouse/pcl/r5/exact_numba/`.
4. Obtain independent non-writer `ACCEPT`, then archive `P-055` cleanly into a dated closed-issues batch (`ISSUE_LOG.md` updated only at closure).

---

## 2. `P-053` Remaining 4-Factor Discriminators (`10/10` `NOT_REPRODUCED`)

`ISSUE_LOG.md:82-84` keeps `P-053` open until every untried sparse fixture form (event order, repeated addresses, timestamp ties, zero vs epsilon weights) is tested against `PCLEventRef`. Executed `10/10` cases (`5` discriminators $\times$ `2` seeds, CPU float64, `rtol = 1e-12`, `atol = 0`) in `/mnt/f/warehouse/jaxfne/v0512_campaign/p053_discriminators_236ef997.json`:

| Factor | Seed | Simple Spk | Complex Spk | Spk Equal | `max_rel(w_s)` | `max_rel(wi_s)` | `max_rel(w_c)` | `+0.4%` Ctrl `rel` (>=1e-6) |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `F1_event_order_A` | 0 | 2 | 11 | `true` | `7.0903e-16` | `4.0351e-16` | `7.2563e-16` | `4.7618e-4` (`true`) |
| `F1_event_order_A` | 1 | 2 | 12 | `true` | `7.3558e-16` | `2.1797e-16` | `8.0105e-16` | `7.2486e-4` (`true`) |
| `F1_event_order_B` | 0 | 2 | 11 | `true` | `6.4949e-16` | `2.1886e-16` | `1.1073e-15` | `4.6226e-4` (`true`) |
| `F1_event_order_B` | 1 | 2 | 12 | `true` | `6.3676e-16` | `2.1797e-16` | `8.0105e-16` | `7.2289e-4` (`true`) |
| `F2_repeated_addresses` | 0 | 4 | 20 | `true` | `9.5729e-16` | `2.8962e-16` | `1.2363e-15` | `5.8853e-3` (`true`) |
| `F2_repeated_addresses` | 1 | 4 | 18 | `true` | `7.5895e-16` | `1.8892e-16` | `9.5398e-16` | `7.7328e-5` (`true`) |
| `F3_timestamp_ties` | 0 | 2 | 12 | `true` | `2.2052e-16` | `0.0` | `1.1003e-15` | `6.4188e-4` (`true`) |
| `F3_timestamp_ties` | 1 | 2 | 12 | `true` | `6.6047e-16` | `0.0` | `1.3852e-15` | `8.5904e-4` (`true`) |
| `F4_zero_vs_epsilon` | 0 | 2 | 12 | `true` | `6.1655e-16` | `0.0` | `7.2796e-16` | `7.0779e-4` (`true`) |
| `F4_zero_vs_epsilon` | 1 | 2 | 11 | `true` | `8.6320e-16` | `4.4326e-16` | `9.5361e-16` | `7.3284e-4` (`true`) |

Global maxima: `w_s = 9.5729e-16`, `wi_s = 4.4326e-16`, `w_c = 1.3852e-15`; `all_spikes_equal=true`, `all_within_rtol_1e_12=true`, `all_engaged_spikes_and_ws=true`, `all_ctrl_detected=true` -> **`NOT_REPRODUCED`** across every remaining discriminator form. Queued in **`B-2026-12-03-5`** (`D02`) to extend `tests/` (`test_p053_sparse_fixture.py`) and close `P-053` cleanly under non-writer review.

---

## 3. `P-052` Unsigned Held-Out Surrogate-Gradient Training Protocol Draft (`S3`)

Grounded on `ISSUE_LOG.md:24-58` (`O-85`, `R58`) and `artifacts/runs/perf/profiles/precision_058.md` (measured properties preserved: `SurrogateConfig("sigmoid_beta", beta)` acts only on the dense Izhikevich default-order route, adds `W^T` with `+16%` compiled temporaries, correlates `-0.22` to `-0.38` with central finite differences, and exhibits `10x–1000x` gradient norm growth for `T >= 1000` steps). **Status: DRAFT, UNSIGNED — awaiting Hamm's signature (`S3`) before running.**

1. **Question & Estimand:** Does `SurrogateConfig("sigmoid_beta", beta)` gradient optimization strictly reduce **held-out** forward-model loss $\Delta L_{\mathrm{held\text{-}out}} = L_{\mathrm{held\text{-}out}}(\theta_0) - L_{\mathrm{held\text{-}out}}(\theta^*)$ beyond matched non-surrogate baselines across independent test stimuli/seeds? Finite-difference disagreement stands as a recorded negative control, neither disqualifying nor proving training fitness (`ISSUE_LOG.md:29-30`).
2. **Circuit, Dtype & Horizons:** Dense Izhikevich E/PV (`0.8/0.2`, `cortical_eig` preset, `N = 100`, `dt = 0.1 ms`), tested in **`float32`** (GPU/CPU) plus a `float64` spot check on CPU; horizon sweep **`T in {250, 500, 1000}`** steps to directly stress the observed `T >= 1000` gradient amplification regime (`precision_058.md:37`).
3. **Held-Out Task Suite (Non-Trivial Generalization):**
   - *Task T1 (Multi-target rate/PSTH matching):* Train per-neuron parameters (`cells.izhikevich.a` and/or trainable connectivity subsets) on training drive amplitudes/seeds; evaluate MSE on disjoint held-out drive amplitudes and fresh noise seeds (`B_test = 8`).
   - *Task T2 (Temporal response / delayed-cue matching):* Match time-binned early-vs-late E/PV population firing-rate targets at `T in {500, 1000}` on held-out probe cues and fresh noise seeds.
4. **Arms, Pre-Declared Hyperparameters & Controls:**
   - **Active arm (`SurrogateConfig`):** `beta in {1.0, 5.0, 10.0}` (`1/mV`), Optax Adam (`lr = 1e-2`), fixed step budget (`40` steps), **pre-declared global-norm gradient clip `1.0e3`** (to guard against `T = 1000` norm blow-up without changing `beta`).
   - **Baseline (a) — Hard-spike Adam (`surrogate=None`):** Identical initializer, Adam `lr`, step budget, and loss function (tests whether non-zero off-diagonal `W^T` credit assignment outperforms loss-only gradient).
   - **Baseline (b) — Frozen initialization (`0` steps):** Reference no-training loss $L_{\mathrm{held\text{-}out}}(\theta_0)$.
   - **Negative control (c) — Shuffled-target surrogate:** Optimize `sigmoid_beta` against randomly permuted neuron/time targets across the same `40` steps and evaluate on original held-out targets (verifies improvement is target-specific, not generic rate regularization).
5. **Sample Size, Inference & Negative-Result Disposition:**
   - Pre-committed fixed seed list **`seeds = [101..110]` (`n = 10`)** for parameter/noise generation, with disjoint **`heldout_seeds = [201..208]`** (`8` held-out trials per evaluation).
   - Primary paired contrast: $\Delta_{\mathrm{surr\text{-}hard}} = L^{\mathrm{hard}}_{\mathrm{held\text{-}out}} - L^{\mathrm{surr}}_{\mathrm{held\text{-}out}}$ across `n = 10` seeds using two-sided Wilcoxon signed-rank test and paired bootstrap `95% CI` (reported with effect size, `n`, and gradient norm trace).
   - **Stopping / failure rule:** If across all pre-declared `(beta, T)` cells `sigmoid_beta` fails to statistically outperform hard-spike (`surrogate=None`) or diverges at `T = 1000` despite `clip = 1e3`, record the **negative or horizon-bounded result** directly in `ISSUE_LOG.md` with **zero post-hoc retuning** of `beta` or `lr`.

---

## 4. `P-056` / `T-90` Kernel-LFP Status (`S2`)

Preserved in `0.5.12` (`D04`, `1` pt; `open_stack` `O-0512` / `v0_5_12_owner_decision_packet.md` `S2`): blocked solely on Hamm's frozen `S08` column inputs declared in `artifacts/programme/design/capabilities/p056_diagnostic_spec_v1.md:58` (Billeh-to-Hagen map, per-class `N`, baseline synaptic weights/placements, external drives, and threshold `R_l`). Zero runs authorized until `S08` lands.
