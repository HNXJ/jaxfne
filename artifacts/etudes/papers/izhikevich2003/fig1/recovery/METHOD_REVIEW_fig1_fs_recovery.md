# Independent Method Review — Izhikevich 2003 (`1 FS`)

**Reviewed revision:** `_temp_jaxfne_rec_wave@c74e40d79c2b8655fcfba9c93e8f7d6f719f665a` (independent read-only `research` subagent `01c20b2c-f956-4291-b754-d4e1547c37d9`, 2026-12-30).  
**Verdict:** `VERDICT: ACCEPT WITH CAVEATS`

## Findings

- **Adjustment (`size: "minimal"`) & onset transient:** Model parameters `(a=0.1, b=0.2, c=-65, d=2, I=10.0)`, `dt=0.1 ms`, `N_STEPS=3200`, `EVENT_ROW=100`, and `eval_c4` thresholds (`rate_hz >= 50.0`, `isi_ratio <= 1.2`) are untouched. Skipping the first 3 onset ISIs (`[4.2, 5.8, 7.2] ms`, retaining `37` tail ISIs) is a clean, minimal measurement-window adjustment; prior exposure is transparently disclosed.
- **Controls (non-vacuous & mechanistic):**
  - Mandatory `K_FS_zeroI` (`I=0.0`, `0` spikes, fails) confirms stimulus dependence.
  - Mandatory `K_FS_rs` (`a=0.02, d=8.0`, `8` spikes, `25.81 Hz`, `4` tail ISIs `< 10`, fails) confirms FS vs RS parameter specificity.
  - Diagnostics isolate the two changed parameters cleanly: `K_FS_slow_a` (`a=0.02, d=2.0`) fails `eval_c4_tail` with `tail_isi_ratio = 1.232258 > 1.2` (`19` spikes, `15` tail ISIs), whereas `K_FS_high_d` (`a=0.1, d=8.0`) passes `eval_c4_tail` with `tail_isi_ratio = 1.0` at lower rate (`74.19 Hz`, `23` spikes).
- **Boundary discrepancy note (repaired in `RESULT_fig1_fs_recovery.md`):** The actual difference between `run_fig1_fs_recovery.py` and `izh_analysis.window_rows` (`izh_analysis.py:81-82`) is the **upper bound** (`r < N_STEPS = 3200`, 310 ms -> `41` spikes vs `r < event_row + n = 3100`, 300 ms -> `40` spikes), not `r >= EVENT_ROW` vs `r > EVENT_ROW`. Benign (identical `first_four_isis_ms`, `full_isi_ratio`, `tail_isi_ratio`).
- **`float32` vs `float64` consistency:** Primary `FS` verified in both `float32` (`tail_isi_ratio = 1.026316`, `41` spikes) and `float64` (`tail_isi_ratio = 1.0`, `41` spikes), both passing. Controls/diagnostics ran in `float32` only, matching `PREREG_fig1_fs_recovery.md:20`.
- **Dashboard caveats (kept verbatim beside promoted entry):** Option A model trace only (rat motor-cortex recording unpublished and uncompared); Fig. 1 step current is unprinted (`I = 10.0` taken from Fig. 2); skipping the first 3 onset ISIs is post hoc (with prior exposure); one deterministic single cell; strict full-window `F1-FS` `fail` (`isi_ratio = 1.857`) remains beside this verdict. (`run_fig1_fs_recovery.py` integrates 310 ms / 41 spikes vs `izh_analysis.window_rows`'s 300 ms / 40 spikes, same ISI ratios.)
