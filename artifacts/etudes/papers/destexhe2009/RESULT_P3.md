# destexhe2009 P3 result under signed v3

Verdict: **FAIL**. 0 of 5 scoring seeds close E1-E3 (PASS needs 4); the Fig. 6A control holds
(`prereg/P3_v3_signed.md`, signed by Hamm 2026-11-02: E4 reported, the 4-of-5 aggregation kept). The pilots and
CALIBRATION step 6 predicted FAIL.

Runs: `run_destexhe.py fig6b_cont --seed S --tag fig6b_cont --kick-fraction 0.25 --kick-rate-hz 286 --signed` on
seeds 9-13, and the same with `--strong-adaptation --tag fig6a_cont` on seeds 9-10; N = 2000, 10 s continuous free
run, dt 0.1 ms, float32 on the CPU (`jax_devices` cpu:0), code SHA 2d17488b94d5e030f0301a420fee95000a3ff857 from a
frozen clone; 32-42 s per run, each exit 0. Receipts `F:/warehouse/destexhe2009/P3v3_signed_2d17488b/`
(`scored/manifest.json` sha256 cbd71c87…, per-run `score_seed<S>_6{a,b}.json`, verdict `p3_v3_verdict.json` sha256
9a17e59e…). The manifest carries no signed flag; the runs wrote under a `scored/` path, which `lane_kit` refuses to
unsigned runs (inferred: signed).

| seed | E1 alive | E2 CV_ISI (e) | E3 CC (\|z−y\|) | E4 rate, whole network, Hz | pass |
|---|---|---|---|---|---|
| 9 | no | 2.362 (0.044) | 0.1136 (0.1086) | 9.4 | no |
| 10 | yes | 2.606 (0.055) | 0.0069 (0.0019) | 46.2 | no |
| 11 | yes | 2.604 (0.054) | 0.0085 (0.0035) | 46.0 | no |
| 12 | no | 2.323 (0.060) | 0.0796 (0.0746) | 16.8 | no |
| 13 | no | 2.322 (0.060) | 0.1287 (0.1237) | 4.8 | no |

Criteria: E1 spikes in the last 1 s; E2 e = |z − 2.47| / 2.47 ≤ 0.05; E3 |z − 0.005| ≤ 0.01. C1 (Fig. 6A control dead
by 10 s): seeds 9 and 10 dead, 0.40 and 0.50 Hz; holds. E4 (RS < FS, RS in 1-10 Hz) is reported only; the raster stores
no RS/FS split, so the table gives the whole-network rate.

Three seeds die before 10 s, against one of four pilots. The two alive seeds close E3 and miss E2 by 0.004-0.005 in e,
at 46 Hz.

## Active-window values (proposal, not scored)

The stored CC and rate cover the whole free run, so the silence after a network dies counts as shared silence in CC
and dilutes the rate. `run_destexhe.py score` now also reports them over `active_window`: from the start of the free
run to the end of the 5 ms bin holding the last spike. The longest silence inside any of these windows is 2.3 ms.
Stored keys, the signed protocol and the verdict above are unchanged. All 13 stored rasters reproduce their stored
score; every value of both kinds is in `run/p3_v3_active_window.json`. Dead runs only (alive runs do not change):

| run | window ends, ms | CC stored / active | rate Hz stored / active |
|---|---|---|---|
| seed 9 | 2185 | 0.1136 / 0.0062 | 9.4 / 43.1 |
| seed 12 | 4155 | 0.0796 / 0.0034 | 16.8 / 40.3 |
| seed 13 | 1050 | 0.1287 / 0.0067 | 4.8 / 46.0 |
| pilot seed 1 | 2835 | 0.1109 / 0.0108 | 13.1 / 46.2 |
| 6A control, seeds 9, 10 | 110, 135 | 0.309, 0.251 / 0.081, 0.041 | 0.40, 0.50 / 35.9, 36.9 |
| 6A control, pilot seeds 0, 1 | 100, 160 | 0.299, 0.211 / 0.073, 0.042 | 0.39, 0.57 / 39.2, 35.7 |

CV_ISI is the same in both on all 13 rasters: a silent tail adds no interspike interval. In the active window seeds
9, 12 and 13 would meet E3, but each still fails E1, so no seed passes. The high CC of the dead seeds is therefore no
evidence of a synchronous state. The runs of `CALIBRATION.md` that died have the same bias in their CC. Their rasters
were not found, except that step 6 seed 1 has the same per-second counts, CV, CC and RS/FS rates as pilot seed 1
(same activity inferred): CC 0.1109 stored, 0.0108 active. The other dead runs there are not quantified. Figs. 1-4
(`RESULT_FIGS1_4.md`) are not affected: no stored dead run there has a CC.
