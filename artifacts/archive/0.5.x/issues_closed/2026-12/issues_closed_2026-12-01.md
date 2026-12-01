# jaxfne closed issues, batch of 2026-12-01 (0.5.10)

Moved verbatim from the open log (`artifacts/assurance/issue_log/ISSUE_LOG.md`) after its resolution line.
Earlier closed entries: `../issues_closed_2026-10-26.md` to `../issues_closed_2026-11-30.md`, and
`../../issues_closed.md`, `../../issues_closed_2026-10-20.md` and `../../issues_closed_2026-10-25.md`, pinned write-once.

### P-078

- Date: 2026-11-30. Type: BUG (two baseline ports). Area: `artifacts/runs/benchmark/b1/b1_brian2.py` `_build_M1`,
  `b1_nest.py` `_build_M2`. Severity: high for T-87 (the Stage 1 validity stop at f9db7575: 39 INVALID).
- Observation: (1) Brian2 M1 checked the threshold before the step's input (`synapses` slot) with forward Euler, so each
  input was decayed once before comparison: effective threshold θ + θ·dt/τ = θ + J. (2) NEST `izhikevich` adds a spike
  weight to V; the lane and Brian2 jump by w·dt, so NEST M2 coupling was 10x.
- Evidence (session runs, seeds 1-5 unless noted; scripts not kept):
  - Independent references: Siegert rate, external drive only, 3.226 Hz; self-consistent N 100/1000 3.28/3.82 Hz.
    Numpy model of the discrete process, external only: decay-input-threshold with exact decay 3.39 Hz; Brian2's order
    with Euler 2.75 Hz, against Brian2 measured 2.72 Hz (steady state).
  - Brian2 fixed (exact, input `before_thresholds`): external only 3.36 Hz; recurrent, the validity window [0, 1 s],
    N 100/1000 3.11±0.22/3.63±0.04 Hz. Against these, jaxfne 3.23/3.35 (+3.9%/−7.6%) and NEST 3.14/3.55 (+1.0%/−2.1%)
    are within tol 0.2. Moving the input to `before_groups` changes nothing (input is still decayed before the check).
  - NEST M2 with weights x dt, seeds 1-3: N 100/1000 5.96/6.60 Hz against Brian2 6.00/6.51 Hz; unscaled 6.75/512 Hz.
  - jaxfne: decay, input, threshold (`jaxfne/emitters_lif.py:353-358`). Residual: jaxfne M1 N1000 3.35 Hz is 12% below
    the Siegert self-consistent 3.82 Hz (diffusion limit) and 7.6% below fixed Brian2. Cause unknown. Correction
    2026-11-30 (Opus and Gemini Neon reviews, checked against the code): the earlier text said jaxfne keeps
    integrating V during refractoriness; it holds V at `v_reset_mV` and discards input in the window
    (`emitters_lif.py:340-344, 364, 396`), as NEST does, so it does not explain the residual. Open check: the
    external-drive-only jaxfne rate against the numpy discrete-process model (3.39 Hz), then a one-neuron
    refractory-duration parity check against NEST and Brian2.
  - Independent review ACCEPT (session message): reproduced Siegert, fixed Brian2 M1 3.107/3.625 Hz, fixed NEST M2
    6.10/6.49 Hz (seeds 1-3, `run_cell`), and red-first on both tests.
- Fix: both builds corrected, red-first tests in `test_b1_baselines.py`. The Stage 1 receipts stay as recorded.
- Open (Hamm): a scored rerun of the 19 baseline cells and `--check-validity` with the fixed ports changes the
  reference after the outcome was seen, so it needs a declared prereg amendment. Closes when: that rerun reads VALID or
  its failures are explained.
- Ruled 2026-11-30 (Hamm: "proceed with recommendations until the full release gate"): declared as
  `PREREG_B1_0510_amendment5.md`; N = 1e4 authorized; scored run at the 0.5.10 candidate SHA.
- Resolved 2026-12-01: the scored baselines at the fixed ports read VALID; `--check-validity` 155 VALID, 0 INVALID,
  0 UNKNOWN (`artifacts/runs/benchmark/b2_0510/validity.txt`, receipts a57b714f, validation 2364fb64). The jaxfne
  M1 residual against Siegert moves to task-m1siegert. Moves with the next closed batch.

### P-075

- Date: 2026-11-25. Type: SCIENCE. Area: AT-10-N20 atlas (`artifacts/atlas/at10_n20_055.py`; tracked result
  `artifacts/atlas/results/at10_n20_055.json`; receipt `artifacts/publication/atlas/AT-10-N20/atlas_run.json`, bound to
  474c4065). Severity: medium (the 0.5.10 atlas numbers and F2 would come from a superseded default).
- Observation: at HEAD the CPU run reproduces itself (two runs equal except `wall_s`) but not the tracked file:
  baseline 9.1736 vs 9.2374 Hz, hebbian_hdp 8.9989 vs 9.0911, noisy_hdp 9.1730 vs 9.2393; `n_significant` 11, 8, 11
  unchanged. The CPU run at the tracked commit `cd4453bd` reproduces the tracked rates exactly. The tracked JSON has
  no `h_space` block (the CPU runs have 18; `ab2cd208`), and its `psd.method` is `jaxfne.vis.core.welch_psd nperseg=256`
  where the runs write `scipy.signal.welch nperseg=256`. The GPU is not reproducible: at HEAD, GPU run 1 equals the CPU
  rates; GPU run 2 gives baseline 9.1738, hebbian 9.0190, noisy 9.1800 with `n_significant` 12 (`gpu_head_run1.json`,
  `gpu_head_run2.json`).
- Cause (bisect, 19 CPU runs on baseline rate, both boundaries checked): the first commit that moves the rates is
  `b1d9dfe1` (T-R28 wave 2, Izhikevich: default `u0 = b * v0` per cell, the P-048 ruling of 2026-10-28, and an
  instantaneous receptor). The runner does not set `u0`, so the default reaches the result. Which of the two changes
  moves the rates is not separated. Monotonicity between the boundaries is assumed, not shown.
- Also: 18 `h_space.stability` verdicts (assay and replicates 0-1, 6 arms each) pool to PERSISTING 7, RETURNING 11,
  DIVERGING 0 at `cd4453bd`, and PERSISTING 4, RETURNING 9, DIVERGING 5 at HEAD. The assay seed alone goes PERSISTING
  2 to 1, RETURNING 4 to 3, DIVERGING 0 to 2. Also shifted, not previously reported: `n_significant_vs_null` 16, 11, 16
  to 15, 10, 15; `null.rate_hz` 8.8564 to 8.7568; `null.threshold_hz` 2.7245 to 3.6327. The row-level SUPPORTED
  criterion is in neither the runner, the results file, nor the atlas, plan, fact or todo files searched, so whether the
  row verdict changes is unknown.
- Expected (superseded by the ruling below): AT-10-N20 regenerated at the frozen candidate SHA into a new bundle path (the generator refuses an existing
  AT directory), with the default change and the row criterion stated, and F2 rendered to a new file. Or Hamm rules
  that the atlas pins the pre-P-048 default, which is a runner change. Closes when one is recorded with its numbers.
- Ruling (Hamm 2026-11-29): regenerate at the P-048 default (the first option). Closes when the new bundle at the
  candidate SHA records its numbers, the default change and the row criterion.
- Resolution 2026-11-30: rerun at `6a267096` (package `jaxfne/` identical to the 0.5.10 candidate `f6dff59f`; the
  only runner change is `bc882ad0`, the manifest's jaxfne version) into `artifacts/publication/atlas/v0.5.10/AT-10-N20/`;
  the superseded 474c4065 bundle is deleted (git keeps it). Numbers: the rates, `n_significant`, vs-null counts and null
  block above (Observation, HEAD values) reproduce exactly; panel shas `4074457f`, `1f4cb9f2`, `98cfef4d`; environment
  jaxfne 0.5.10, jax 0.10.2. Default change: `b1d9dfe1` (P-048 `u0 = b * v0`, instantaneous receptor). Row criterion:
  `artifacts/publication/publication_claim_ledger.json` CL-22 (spec, seed, threshold, verdict consistency; config_hash
  `d6b789521dbf3ad6`, 1000 neurons, 68620 edges, spec_digest `b4e6945a`) and CL-26 (declared assay verdicts: H0 arms
  NO_LASTING_EFFECT, kicks STABILIZED) both hold, SUPPORTED unchanged; CL-26 null numbers updated (8.757, 3.633).
  F2 rendered from the new receipt to `artifacts/publication/atlas/v0.5.10/F2/` (0 mismatches over 1000 neurons,
  1000 positions, 68620 edges, 576 classes).
- Evidence: `artifacts/_temp/p075_evidence/` (gitignored: `cpu_a.json`, `cpu_b.json`, `cpu_base_cd4453bd.json`,
  `gpu_head_run1.json`, `gpu_head_run2.json`, and the three bisect result files). The bisect driver is outside the repo.
