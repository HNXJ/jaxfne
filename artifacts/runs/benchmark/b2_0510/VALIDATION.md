# B2/B3 scored run: independent validation (2026-12-01)

Receipts: this directory at a57b714f. Run of 28c8f4d1, resumed at bba23e67 under amendment 6; `git diff 28c8f4d1 bba23e67 -- jaxfne/` is empty. Validator: independent reviewer agent (not the writer), verdict REVISE on reporting only; no receipt defect.

## Mechanical checks (observed, pass)

| Check | Result |
|---|---|
| Provenance | grid `env.sha` 91 at 28c8f4d1, 41 at bba23e67; baselines 23 at bba23e67; `jaxfne_version` 0.5.10; plan `prereg_sha256` be70c478…; seeds [1..5] in every receipt |
| Manifests (`b1_harness.py --check-manifest`) | grid cells 396, present 132, missing 132 (GPU half, deferred: T-87, task-gpunondet), not_run 132, problems 0; baselines cells 35, present 23, not_run 12, problems 0 |
| Coverage | not-run cells: N = 1e5 (amendment 4), M2 N = 1e4 and B > 1 at N = 1e4 (amendment 6); none has a receipt |
| Stop rule | every `driver.stop_threshold_s` = max(2 x estimate, 10 s) with estimates from `estimates.json`; no wall over threshold; tightest ratio 0.68 (M1 N1e3 f32 B1 full) |
| Finite, in-cell validity | no nonfinite number; no `validity.valid` false |
| Cross-tool check (`--check-validity`) | 155 VALID, 0 INVALID, 0 UNKNOWN; rerun byte-identical to `validity.txt` |

## Limits of the controls (state these with any B2/B3 claim)

1. **M3 vs Jaxley is a rate check at constant drive, not a kinetics check.** Every M3 seed fires at 67.0-67.01 Hz in jaxfne (N = 100 f64 mean 67.006) and Jaxley (float32, one rate per cell, 67.0-67.01): tonic firing with near-zero seed variance, so the 20% test passes for any kinetics near that rate. A spike-time or voltage-trace comparison would test kinetics; none was preregistered.
2. **Port deviations recorded in baseline receipts, not closed by a separate check.**
   - Brian2 M1 draws fixed in-degree partners with replacement (`b1_brian2.py:358-368`); jaxfne draws without (`jaxfne/connectivity.py:680-700`). With CE/NE = 0.1 at every N, the expected duplicate fraction is 1 - (1 - e^-0.1)/0.1 = 4.8% (derived); mean recurrent input is equal, recurrent input variance is about 10% higher in Brian2 (inferred: sum of squared multiplicities ~ CE(1 + CE/NE)). Observed jaxfne vs Brian2 M1 rate rel_diff at most 0.065.
   - NEST M2 uses a white `noise_generator` current where the lane uses OU-FIR noise (`b1_nest.py:329-333`); spectra not compared. Observed NEST vs Brian2 M2 rel_diff at most 0.016.
   These are disclosed deviations of the baseline ports; agreement within tolerance does not prove them immaterial.
3. **"self" references check only spikes > 0.** 18 rows (15 Brian2, 3 Jaxley) are their own reference. Brian2 is the reference for jaxfne M1/M2 and for NEST; NEST vs Brian2 max rel_diff 0.042.
4. **dtype is not matched.** References are float64 (Brian2, NEST) or float32 (Jaxley); jaxfne f32 and f64 cells pair with the same reference. `recording_match` false (M3 reduced/off) because Jaxley has only a `full` receipt; rates are recording-independent in every jaxfne cell.
5. **Timing is load-confounded in 22 cells** (loadavg above 4 before or after, harness process included; e.g. M1 N1e4 f64 B1 reduced before 21.84, off after 35.03). The stop rule held in all; throughput and wall figures for these cells carry this caveat (`driver` block in each receipt).
6. **The stopped cell was rerun.** `stopped/M1_N1000_float32_cpu_B1_reduced.json` stopped at 65.3 s against 60.3 s under load 14.5-20.9 (`run.log`); Hamm's O-B2STOP ruling (2026-11-30) resumed at that cell; the scored copy ran 36.0 s at load 0.26. The rerun was conditional on the stop; the stopped receipt is kept, not scored, outside both manifests.

Throughput falls with N (M1 f32: 4.6e6, 1.9e6, 4.7e5 neuron-steps/s at N = 1e2, 1e3, 1e4); f32 and f64 rates differ by about 7% at most among the rows checked (M1 N1e4 5.51 vs 5.14 Hz).

## B1 Claim Discipline: Target Declaration, `CV_ISI` & Synchrony (2026-12-02)

- **Baseline Brian2 codegen target:** `brian2-numpy` (`brian2.prefs.codegen.target = "numpy"`, `b1_brian2.py:321,334`; `0` unqualified `"faster than Brian2"` claims in `docs/`, `README.md`, or `artifacts/runs/benchmark/`).
- **Spiking statistics beside the 20% rate check (`N = 1000`, `seeds 1..5`, `[200, 1000] ms` steady window, `M1_DIAGNOSTICS_2026-12-02.md`):**
  - **M1:** `jaxfne` (`f32`) `rate = 3.585 Hz`, `CV_ISI = 0.400`, `FF(1/5 ms) = 1.155 / 2.039`, `chi = 0.0507`; `brian2-numpy` (`f64`) `rate = 3.809 Hz`, `CV_ISI = 0.396`, `FF = 1.170 / 2.108`, `chi = 0.0517`; `nest 3.10.0` (`f64`) `rate = 3.768 Hz`, `CV_ISI = 0.405`, `FF = 1.278 / 2.230`, `chi = 0.0533`.
  - **M2:** `jaxfne` (`f32`) `rate = 6.363 Hz`, `CV_ISI = 0.409`, `FF = 0.990 / 1.192`, `chi = 0.0382`; `brian2-numpy` (`f64`, build-seed noise replay `b1_brian2.py:287`) `rate = 6.463 Hz`, `CV_ISI = 0.426`, `FF = 1.076 / 1.322`, `chi = 0.0401`; `nest 3.10.0` (`f64`) `rate = 6.455 Hz`, `CV_ISI = 0.419`, `FF = 1.016 / 1.265`, `chi = 0.0393`.
- **Full diagnostics & Siegert/LIF profiling:** `artifacts/runs/benchmark/b2_0510/M1_DIAGNOSTICS_2026-12-02.md`.
