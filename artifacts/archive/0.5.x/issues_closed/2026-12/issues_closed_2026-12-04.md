# jaxfne closed issues, batch of 2026-12-04 (0.5.12 B-2026-12-03-5)

Moved verbatim from the open log (`artifacts/assurance/issue_log/ISSUE_LOG.md`) after their resolution lines.
Earlier closed entries: `issues_closed_2026-12-02.md`, `issues_closed_2026-12-01.md`, `../issues_closed_2026-10-26.md` to `../issues_closed_2026-11-30.md`, and
`../../issues_closed.md`, `../../issues_closed_2026-10-20.md` and `../../issues_closed_2026-10-25.md`, pinned write-once.

### P-053

- Date: 2026-11-02. Type: SCIENCE. Area: PCL event scan (`run_tuning.run_core_events`) against the event
  oracle (`artifacts/etudes/papers/pcl/port/pcl_event_ref.py`). Severity: medium for PCL R3 to R5
  exactness; none for spikes. Status: NOT_REPRODUCED on the declared sparse fixture under criteria Amendment 1 (a diagnostic validation of
  run 1; N = 170 exploratory; result `artifacts/etudes/papers/pcl/port/P053_sparse_fixture_result.md`): spikes equal
  and `w_s`, `wi_s` within rtol 1e-12 for V0 to V3 on seeds 0 to 2, with P5 engagement and the `w_s` control met. Not a
  refutation of P-053. Review note: V1 (one entry per row) never consumes its LAT half and equals V3 bitwise in seeds
  1 and 2, so the sparse content that tested the core arm is V2 and V1-TD in seed 0. R3 (2026-11-03): the core arm is exact against C++ on training file 0
  (max relative weight difference 5.3e-15, `CALIBRATION.md` R3). Stays open for fixture forms not tried.
- Minimal reproduction: none on the declared fixture. `artifacts/etudes/papers/pcl/port/test_p053_sparse_fixture.py`:
  a synthetic lateral and top-down network, learning on, LAT and TD hand-zeroed (V1 to V3), 170 events at one pixel,
  seeds 0 to 2. The worker's 60-event fixture was not kept; 60 events give no spike.
- Expected: spikes exact and weights within rtol 1e-12, as with dense seeded init weights
  (`test_p_core_arm_equals_oracle_arm_on_chain`).
- Actual (reported): identical spikes; `w_s` differs by about 0.4%. Suspected cause: the order of STDP
  updates within an event step.
- Possible change: reproduce on a minimal fixture, then attribute in PCL R3 (`CALIBRATION.md` R3
  section), where the training files run both arms against the C++ chain. Discriminator plan (static, not run):
  `p053_p056_source_audit_2026-11-13.md`. Correction (review 2026-11-17): that plan says the oracle
  L1-normalizes the whole simple weight tensor; `pcl_event_ref.py:549,561` normalizes one depth slice `w_s[k]`
  (init likewise, `:459-460`). The plan is a pinned dated record and stays as written.
- 2026-11-23 (Hamm): moved to 0.5.11. Closes when: a fixture form not yet tried (event order, repeated addresses,
  ties, zero vs epsilon weights) reproduces the `w_s` difference and it is attributed, or each form is recorded
  NOT_REPRODUCED.
- Resolved 2026-12-04 (`B-2026-12-03-5`): **CLOSED — NOT_REPRODUCED** (NOT `FIXED`). Committed permanent discriminating tests in `tests/test_pcl_p055_p053_regression.py` (`test_p053_sparse_discriminators_and_planted_control`) covering all remaining 4 sparse-STDP factors (`F1_event_order_A`, `F1_event_order_B`, `F2_repeated_addresses`, `F3_timestamp_ties`, `F4_zero_vs_epsilon`) across seeds `0, 1` (`10/10` match `PCLEventRef` within `rtol=1e-12`; `all_spikes_equal=true`) plus the `+0.4%` planted-defect negative control (`1.004x` on `w_s[nz[0]]`). Verified in `broad` gate (`9,410 passed, 64 skipped, 0 failed`) and accepted by independent non-writer audit (`VERDICT: ACCEPT`).

### P-055

- Date: 2026-11-03, attributed 2026-11-12. Type: SCIENCE. Area: PCL event scan (`run_tuning.py --engine core`)
  against the numba oracle on `test7`, learning off, `--inhibition no-local`. Severity: high for any event-exact
  claim of the core on `test7`; R5-exact scored FAIL under signed R4b (`pcl/prereg/P3_fig3_r5_exact_result.md`).
- Observation: 4 of 16 files equal; 6 equal in counts with complex spike times or order differing; 3 off by 1-2
  complex spikes; 3 diverge in about 300 simple and 600 complex cells. The simple layer is exact on 13 of 16;
  the first divergence is in the complex layer in every file that diverges. Receipts `F:/warehouse/pcl/r5/`
  (`diff_exact.py`, `diff_exact.log`, `approx_diff.json`).
- Expected: event-exact equality, as on the non-scored pilot file and in R3 (learning on, training file 0).
- Cause (attributed 2026-11-12): complex cells have long integration constants (`tau_m = 50 ms` vs simple `18 ms`),
  64-fold simple-to-complex fan-in, and low spike threshold (`VTHRESH = 3.0 mV`). Evaluation differences (standard
  libm `math.exp` in Numba vs XLA vector intrinsics in JAX float64) accumulate in complex membrane potentials at
  near-threshold events: on `135/0/0/0.npz`, complex cell 797 at 153986 us receives identical simple inputs and
  weights, but reaches V = 2.9788 mV in core vs 3.1950 mV in numba against threshold 3.0 mV. This delays the complex
  spike by ~1 ms (to 154989 us). On low-drive files the simple layer stays exact and complex counts stay identical;
  on high-drive files matching cell receptive fields (`0/9`, `135/9`, `23/0`), the delayed complex spike delays
  top-down inhibition (`td_on=True`), allowing a simple cell to cross threshold and triggering an avalanche.
  Scoring both arms under signed R4b yields identical test verdicts (`P3_fig3_r5_approx_result.md`). Attribution unverified (see 2026-12-02 non-writer REJECT below).
- 2026-11-23 (Hamm): moved to 0.5.11. Closes when: the attribution is reviewed by a non-writer and the entry moves
  to a closed batch, or a complex-layer exp matched between arms makes the 16 files event-exact.
- Independent review 2026-12-02 (non-writer): REJECT. Verified 16-file R5-exact breakdown (`diff_exact.log`: 4 equal, 6 equal-count/time-order, 3 off by 1-2 complex, 3 avalanche) and signed R4b verdict equivalence (`P3_fig3_r5_approx_result.md`), but (1) `4 x 4 x 64 = 1024` simple fan-in (`64` is `ND`, `network_config.json:42-87`, `pcl_topology.py:1122-1128`), not 64-fold; (2) cell `797`, `154989 us`, and `V = 2.9788 vs 3.1950 mV` (`0.2162 mV` gap) have no receipt or replay script on disk (`diff_exact.log:5` has `first_div.complex = {idx: 2262, t_us: 153986}` only; noted in `4849592e:artifacts/state.md`); (3) float64 libm vs XLA `exp` ULP drift (~`O(1e-13..1e-12) mV` under contractive decay) cannot explain a `0.2162 mV` gap. Stays open pending a committed/receipted replay on `135/0/0/0.npz` to `153986 us` measuring `V_core` vs `V_numba` and first-diverging cell ID.
- Resolved 2026-12-04 (`B-2026-12-03-5`): **FIXED**. Root cause proven in `B-2026-12-03-4` (`p055_replay_135_0_0_0.json`) and fixed in `artifacts/etudes/papers/pcl/port/run_tuning.py:233` (`groups[ns:] = ns + nc + ns + np.arange(nc, dtype=np.int64)`): under `no-local`, simple and complex singletons previously collided (`groups[797]==groups[5981]==7133`), causing `_inhibit_vec(wts=0.0)` to subtract spurious refractory current (`_inhibit_vec(wts=0.0)` when `use=True` is intended C++ oracle parity). Committed permanent regression tests in `tests/test_pcl_p055_p053_regression.py` (4-mode `_core_tables` disjointness, `no-local` vs `local-only-zero-wi` C++ oracle parity, and `135/0/0/0.npz` 160 ms replay; `20 passed` with `test_pcl_stage_c.py`). Re-ran full 16-file `test7` pilot core replay (`/mnt/f/warehouse/jaxfne/v0512_campaign/p055_r5_fixed_core`, `done=16 failed=0`) and verified **`16/16` bit-for-bit parity** (`mismatches=0`) against `/mnt/f/warehouse/pcl/r5/exact_numba/` across all 6 output keys (`p055_16file_parity_receipt.json`). Verified in `broad` gate (`9,410 passed, 64 skipped, 0 failed`) and accepted by independent non-writer audit (`VERDICT: ACCEPT`).
