# Note 2026-12-24: three corrections to how the P3 and P6 results are read

Status: notes and runner options only. No recorded verdict, tolerance, signed criterion or receipt is changed
(`p6/score_p6.json`, `p6/manifest.json` and `prereg/P3_v1_prospective.md` keep their bytes).

## 1. Standards were taken from the earliest trials

`run_fig2_fig4_oddball_study` and `run_fig5_alternating_study` in `wacongne2012_api.py`, and the oddball and
alternation blocks of `p6/run_p6_public_api.py`, compared deviants (or repeats) drawn from the whole run with
standards taken from the first trials. Learning stage was therefore mixed with condition. Early standards are
less well predicted, so the likely effect is a smaller contrast, not a larger one (inferred; not measured).

`select_standards(std_idx, dev_idx, n, mode)` adds `mode="time_matched"`: each deviant in turn gets its nearest
unused standard, and the rounds repeat until `n` are taken. `mode="early"` is the old slice. The study functions
take `standard_selection` (default `"early"`, so existing calls and old receipts reproduce) and record it in
their output. The P6 runner defaults to `time_matched`; `--standard-selection early` reproduces `score_p6.json`.
The runner no longer writes `score_p6.json` or `manifest.json`; it writes
`score_p6_post_hoc_unsigned_<selection>[_declared_rule].json` and a matching manifest. No new P6 score has been
run. Receipts made before this note used early standards.

## 2. The API-FS check is looser than its preregistration

`prereg/P3_v1_prospective.md` (criteria 1 and 2) declares an exact spike-count match (`|diff| == 0`) at
dt 0.5 ms for RS and FS. The runner checked FS at dt 0.1 ms and accepted a difference of 1, and recorded
`P6-API-FS` as pass at 27 against 26 spikes (`RESULT_P6.md`, `LEDGER.md`, `p6/score_p6.json`). That verdict
stays as recorded.

`run_public_api_checks(declared_rule=True)`, or `run_p6_public_api.py --declared-rule`, applies the declared
rule. Run on 2026-12-24 (single cells, CPU, seconds):

| Check | Declared rule (dt 0.5 ms, exact) | Recorded rule (FS at dt 0.1 ms, diff <= 1) |
|---|---|---|
| P6-API-RS | 5 against 5, pass | 5 against 5, pass |
| P6-API-FS | 23 against 18, diff 5, fail | 27 against 26, pass |

Under the declared rule `P6-API-FS` fails, so `library_verdict` would be fail on that criterion as well. The
`library_verdict` is already fail (V3-ALT, V5-OMISSION), so the paper class does not move. The text "Step-converged
parity" in `RESULT_P6.md` and `LEDGER.md` describes the dt 0.1 ms check, not the declared one.

## 3. The omission response is a predictive component, not an error response

The paper (PMC6703454, section "MMN to omission") says the omission response "reflects solely a predictive
component and not a prediction error per se": early predictive currents, not late NMDA-dependent error currents.
In this tree the measured omission quantities are `P(B)` (predictive population) rate and AMPA current, which
is the right population; the error population `D(B)` stays near silent (0.279 Hz in `RESULT_P3.md`, section 1,
row V5). Read every "omission response" in `RESULT_P3.md`, `RESULT_P6.md`, `LEDGER.md` and the dashboard page as
`P(B)`, a predictive response. The criterion text "D(B) suppression" is a separate contrast on the error cells.
The search for a line that literally says "error response" found none in these files; the closest grouping is
`RESULT_P3.md` section 1, row V6, which lists "150 ms offset error" and "200 ms omission" in one contrast.
