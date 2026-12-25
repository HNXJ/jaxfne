# O-NUM ruling packet (2026-11-22; base dev 21ec8655)

Decision for Hamm: what an exactness test asserts when float32 results come from differently compiled, shaped or
segmented XLA graphs, or from chaotic runs. A ruling closes O-NUM and unblocks R06, R10 (O-76) and T-NUM. The
tolerances in force are listed below unchanged. The only change applied is the darwin skip in the 2026-11-22
ruling section.

## Evidence (observed; sources cited)

| Case | Tests | Measured difference | Source |
|---|---|---|---|
| Gaussian drive, receptor-exponential route | 1 | 43 of 4000 elements, max 3 ULP (1.5e-5 mV); bit-exact with JIT off or XLA O0 | `mac_gate_attribution.md` #1 |
| Composition, different graph shape or segmentation | 4 | V_m up to 1594 ULP (1.5e-3 mV); spikes identical; O0 and no-JIT pass | #2-5; `continuation_053.md:82`: jit vs eager exactness for stochastic runs "is not a contract" |
| izh2003 known-answer receipts | 2 | N1 mean rate 8.5853 vs 8.5936 and 8.4953 vs 8.4791 at rtol 1e-12; chaotic (weights x(1+1e-6) change spike counts by -274 and +312); receipts record no platform or jaxlib | #6-7 |
| Seed batch vs serial, AdEx and LIF | 6 (O-76) | ulp-scale V_m, max about 5e-5 mV on some WSL runs | `tests/test_adex_route.py:1060-1064` docstring |

Tolerance in force today: the strict seed-batch contract tests already assert spikes with `array_equal` and V_m (or
H, w) with `atol = V_ATOL_MV = 1e-4` mV, `rtol = 0` (`tests/test_adex_route.py:1047-1048,1142,1174`;
`tests/test_lif_tensor_route.py:691-692,793,814,853`). The six O-76 tests are `xfail(strict=False)` bitwise
diagnostics beside them: four repeat the spike check and add bitwise V_m (`test_adex_route.py:1060,1086`;
`test_lif_tensor_route.py:705,731`), two compare final state only (`test_adex_route.py:1125`: V, w;
`test_lif_tensor_route.py:776`: H, w). The spike contract is therefore enforced by the strict tests; the xfails add
only the bitwise evidence. The composition cases (#2-5, up to 1.5e-3 mV) exceed the existing 1e-4 mV bound.

## Options (ranked)

1. **Recommended: extend the existing contract pattern.** Discrete outputs exact; continuous state within a per-test bound.
   - Spikes and event times stay `array_equal`.
   - The bound is fixed by procedure, not guessed:
     - bound = 10 x the largest difference measured over the evidence matrix (Mac, CI Linux, Windows);
     - the bound is admissible only if a mutant exceeds it in the same test. The mutant's size is chosen by a
       probe that shows the break; a weight x(1+1e-6) is the starting candidate, from the #6-7 positive control;
     - where no admissible bound exists, the test asserts spikes only and says so.
   - The seed-batch tests keep 1e-4 mV unless the matrix shows that bound is inadmissible.
   - Same-graph rerun identity in one process stays bitwise.
   - izh2003 known answers: the receipts record platform and jaxlib. The check becomes a rate comparison whose
     tolerance comes from between-seed spread. Fixing that tolerance is a scientific criterion for Hamm.
2. **Bitwise, pinned to the freeze platform.** Skip elsewhere with a stated reason (as `test_equivalence_gate_v20260815.py:94`
   does). This keeps today's assertions but loses cross-platform coverage; CI Linux never runs them.
3. **x64 for exactness tests.** Rejected on evidence: x64 changes the random draws (#6-7), so it is no rounding
   control. It also changes the dtype contract.

## Ruling and measurements (2026-11-22)

Hamm approved option 1 on 2026-11-22, with conditions:
- spikes stay exact;
- zero observed difference keeps exactness;
- a bound counts only if, per test i, 10 x Delta_platform,i < Delta_mutant,i, where the mutant is a scientifically
  meaningful defect. Mutant size may not be raised until this passes;
- no xfail may mask a regression.

Hamm, 2026-11-22, after checkpoint aafbb027:
- Apply the inequality separately to each test, each observable and each mutant pairing, using the smallest
  relevant mutant deviation. The aggregate Mac maximum does not count.
- The 84-101 mV defects support the chosen mutants only. They do not show sensitivity to smaller defects or to
  other defect classes.
- The AdEx final-w xfail (`tests/test_adex_route.py:1125`) stays explicitly unresolved. R10 scopes or bounds it,
  and it is not retired without strict coverage.
- Windows/Linux agreement alone justifies no further work, and the gates are unchanged.

Hamm, 2026-11-22, later: the Mac is skipped ("wsl is enough as proof"). Per test, Delta_platform = 0 on Windows
and Linux, so exactness stays for #1-5 and no tolerance is introduced. The Mac differences recorded in
`mac_gate_attribution.md` (#1: 1.5e-5 mV; #2-5: up to 1.5e-3 mV) mean these exact tests fail on Mac.

Hamm, 2026-11-22, option 1 for Mac: the five tests carry `skipif(sys.platform == "darwin")` with a reason
citing this packet. Exact equality, dtype and tolerances are unchanged, and no xfail is added. A darwin skip is
reported as a skip, never counted as a pass, and Mac numerical equivalence is not claimed.

Verification of the skips:
- Windows and WSL Linux: the three files give 45 passed each.
- Simulated darwin: `sys.platform` is set after jax/jaxfne are imported. The five tests skip and the other 40 pass.

The 1.5e-2 mV composition bound is not approved. No Gaussian-drive bound is introduced (see the Mac ruling
below).

Measured with `scripts/internal/onum_measure.py` at base dev a1cd6e02:
- Windows: Windows 11, Python 3.14.3, jax/jaxlib 0.10.1, CPU.
- Linux: WSL2 Ubuntu (glibc 2.39), Python 3.12.3, jax/jaxlib 0.10.1, CPU.
- The two hosts give identical numbers, mutants included. The weight mutants scale one side's recurrent weights,
  or the Gaussian std, by 1 + eps.

| Comparison | Windows, Linux max abs dV (mV) | Mac (recorded) | Weight-mutant max abs dV at eps = 1e-6 / 1e-5 / 1e-4 / 1e-3 / 1e-2 (mV) | Spikes under mutants |
|---|---|---|---|---|
| Gaussian drive (#1) | 0 | 1.5e-5 | 2.1e-3 / 1.8e-2 / 0.23 / 2.4 / 81 | no spike probe |
| Continuation, member 0 vs solo (#2) | 0 | aggregate only: <= 1.5e-3 over #2-5 | 7.4e-4 / 7.0e-4 / 2.7e-3 / 2.3e-2 / 0.23 | equal at every eps |
| Continuation, segments vs full | 0 | as above | (no mutant) | n/a |
| Three-area middle member (#3) | 0 | as above | 0 / 5.0e-5 / 6.5e-4 / 1.3e-2 / 0.14 | equal at every eps |
| Slice vs solo, eager (#4) and jit (#5) | 0, both members | as above | 7.4e-4 / 7.0e-4 / 2.7e-3 / 2.3e-2 / 0.23 | equal at every eps |

Consequences:
- Windows and Linux: exactness stays (zero difference). Correction (2026-11-22): on pushes outside `main`, CI Fast
  runs `run_test_gate.py dev`, whose `DEV_PYTEST_TARGETS` include none of these tests, so CI gives no evidence on
  them. On `main`, CI Fast's `broad` step does run them (`.github/workflows/ci.yml:205-208`); no such run is
  recorded for them. CI pins jax 0.10.2
  (py3.11) and 0.11.2 (py3.14). Measured in a WSL venv with jax/jaxlib 0.11.2: all five comparisons give 0.
- On Mac, the per-test maxima are unknown. vmac answers on tailscale but refuses SSH on port 22 (2026-11-22).
- In this fixture, a weight error of up to 1% changes no spike. The composition oracle is therefore weak against
  weight errors, so the defect-class mutants below are measured.

Defect-class mutants: the faults each identity test exists to catch (`defects()` in `onum_measure.py`). Windows and
Linux give identical numbers.

| Test | Defect | max abs dV (mV) | Spikes |
|---|---|---|---|
| #1 Gaussian drive (P-045) | std applied as variance (9 for 3) | 86 | no probe |
| #1 | one cell type's std dropped | 88 | no probe |
| #1 | wrong noise seed | 101 | no probe |
| #2, #4, #5 | member seeds swapped | 84 | differ |
| #4, #5 | block offset by one neuron | 101 | differ |
| #3, #4, #5 | cross-model edge leak, p = 0.3, weight 0.05 / 0.5 | 93 / 97 | differ |
| #2 segments | continuation state dropped (second segment restarts) | 99 | n/a in that comparison |

Reading (inferred from these numbers; for Hamm to rule):
- Each defect gives Delta_mutant,i >= 84 mV. The inequality 10 x Delta_platform,i < Delta_mutant,i therefore holds
  wherever Delta_platform,i < 8.4 mV, and the largest recorded Mac difference is 1.5e-3 mV.
- Every composition defect also changes spikes, so the exact spike check alone detects them.
- The weight-scaling mutants are not defects these tests guard. On them the oracle is weak: no spike change up
  to 1% and sub-mV V_m changes. An oracle that must detect parameter errors needs a fixture that spikes more
  densely or a probe sensitive to weights (inferred).
- This does not replace the per-test Mac maxima. It only says which mutant class makes the inequality meaningful.

## Closure (Hamm 2026-11-22)

O-76 was closed at `e17d1ef9`, and O-NUM is now closed, with its scoped numerical contracts satisfied.

Verified scope and evidence:
- Windows (jax 0.10.1): broad gate at `c0a9021b`, 8407 passed, 48 skipped, 0 failed, every lane PASS.
- WSL Linux: the route files and the five O-NUM files give 289 passed on jax 0.10.1 and on jax 0.11.2. The
  five O-NUM comparisons give 0 on both.
- Independent review: ACCEPT, three rounds.
- CI: run 45086103453 is green on `e17d1ef9`. It did not execute the affected tests (CI Fast's dev gate).

Excluded: macOS is UNKNOWN and excluded from verified coverage. Its validation is the nonblocking T-MAC. The
`bitwise_diagnostic` marker is retained unchanged; cleaning it up does not block closure. Hamm ruled on the
supplied reports and did not rerun the checks.

## Effects of option 1

- R10 (O-76), applied 2026-11-22. Maximum batch-vs-serial difference per observable, measured on Windows
  (jax 0.10.1), WSL jax 0.10.1 (3 processes) and WSL jax 0.11.2. Spikes were equal in every run.

  | xfail | Observable | jax 0.10.1 (Windows, WSL) | WSL jax 0.11.2 | Action |
  |---|---|---|---|---|
  | adex `matches_serial_per_member` | V_m | 0 | 5.3e-5 mV (2302 of 90000) | retired; strict contract test, atol 1e-4 (2026-10-23 ruling), takes its seeds and fixture-spike asserts |
  | adex `without_drive` | V_m | 0 | 0 | now a strict exact test; the fixture does not spike (V_m is the oracle); a leaked drive moves V_m 25 mV |
  | adex `final_state` | final V, w | 0, 0 | 3.8e-6 mV, 0 | retired (Hamm 2026-11-22, second ruling); replaced by the strict `test_adex_seed_batch_final_state_contract` (V within 1e-4, w exact); a member keyed with its neighbour's seed moves V >= 21 mV, w >= 49 |
  | lif `per_member`, `under_hdp_rule`, `hdp_final_state` | V_m, H, w | 0 | V 0, H 0, w 2.4e-7 | retired; strict LIF contracts (atol 1e-4) cover them |

  The three jax 0.11.2 differences reproduce the v0.5.8 receipt's "CI (jax 0.11) xfailed" for the same three
  tests (known positive). Results: Windows 244 passed, 1 xpassed; WSL jax 0.11.2 244 passed, 1 xfailed (the
  final-state diagnostic, measured before its retirement). No tolerance is new.

- O-76 receipt (Hamm 2026-11-22: retire the AdEx final-state xfail and close O-76 under conditions):
  - Retired requirement: bitwise batch-vs-serial equality across jax versions for the six O-76 tests. It
    does not hold on jax 0.11.2 Linux, which differs by the amounts in the table above.
  - Original failure evidence: the v0.5.8 receipt (`artifacts/release/v0_5_8_release_receipt.json`, lines
    47-49) records "CI (jax 0.11) xfailed" for adex `final_state`, adex `per_member` and lif `hdp_final_state`.
    The three jax 0.11.2 differences above reproduce it.
  - In force instead: the strict contracts. Spikes are exact; V_m and final V are within 1e-4 mV (Hamm
    2026-10-23); LIF H and w are within 1e-4; AdEx final w and the no-drive run are exact. They pass on Windows
    (jax 0.10.1), WSL jax 0.10.1 and WSL jax 0.11.2.
  - Coverage: CI Fast does not run these tests on `dev` or `_temp_*` pushes. On `main` its `broad` step runs
    them, and no such run is recorded. The local broad gate runs them. Release CI would also run them,
    but it has been disabled since 2026-11-14.
  - macOS: UNKNOWN, recorded neither as passing nor as failing.
  - Unused after this change: the `bitwise_diagnostic` marker (`pyproject.toml`, `tests/conftest.py`
    `JUNIT_MARKERS`, the junit comparison scripts) now marks no test. It is kept, because removing it is
    outside the ruling's scope.
- R06: the composition and Gaussian-drive tests stay exact on Windows and Linux (zero observed difference) and
  skip on darwin. No bound is introduced.
- No frozen receipt or prereg changes. The izh2003 receipts gain fields: this is an S23 repin, listed for approval.
- Work: one lane, about one day including the evidence matrix runs.

## jax 0.12 (measured 2026-12-23; bounds ruled 2026-12-24)

Question: which of the four route comparisons that fail on jax 0.12.1 need a bound before the cap `jax<0.12` rises.
No assertion is relaxed here. Linux CPU, float32, one thread. AdEx: 96 drive seeds; the models of
`test_adex_route` and `test_simulate_seed_determinism` give the same numbers. MCC: 32 seeds. HH: the three rows of the
test. "No FMA" is jax 0.12.1 with `--xla_cpu_max_isa=AVX`. Spikes, `ref` and `g` differ nowhere.

| Observable | 0.10.2 | 0.11.2 | 0.12.1 | 0.12.1 no FMA | Smallest relevant defect | 10 x largest | Admissible |
|---|---|---|---|---|---|---|---|
| AdEx final `w` (pA) | 0 | 1.5e-5 | 1.5e-5 | 3.1e-5 | 5.0e-4 (`tauw_ms` x 1.0001); 3.0e-2 (one step short) | 3.1e-4 | yes |
| MCC `sources` | 0 | 4.8e-7 | 1.9e-6 | 0 | 3.2e-4 (noise scale x 1.001) | 1.9e-5 | yes |
| MCC `V_m` (mV) | 0 | 0 | 1.1e-5 | 0 | 3.0e-4 (noise scale x 1.001) | 1.1e-4 | yes |
| HH `V_mV` peak, float32 (mV) | 1.1e-2 | 4.6e-3 | 4.2e-2 | 2.4e-4 | 1.8e-2 (weight x 1.001) | 0.42 | no |
| HH `V_mV` 99th percentile, float32 (mV) | 1.8e-3 | 8.8e-4 | 8.0e-3 | 1.3e-4 | 1.3e-2 (weight x 1.001) | 8.0e-2 | no |
| HH `V_mV` peak, float64 (mV) | 4.4e-12 | 4.8e-11 | 2.5e-11 | not run | 1.8e-5 (weight x 1.000001) | 4.8e-10 | yes |

Defect columns give the smallest deviation over 12 seeds (AdEx), 32 seeds (MCC) or 3 rows (HH). The float64 HH
defect is the largest gap of each row, 1.8e-5 to 3.0e-5 mV on all three versions (`hh_x64_defect.log`); `test_batch_multi_path_matches_serial_float64` checks it
against the bound. All runs used one CPU; no bound was measured on another machine.

Reading:
- Rounding explains the HH gap: it falls by a factor of about 1e9 in float64 and the spikes agree. For AdEx and MCC
  the gap is one unit in the last place of `w` and `sources` (two for `w` without FMA or without XLA optimization). Without FMA or without XLA optimization the AdEx gap
  stays, so FMA alone does not cause it (cause in the compiled code: unknown).
- Without XLA optimization the MCC `V_m` gap is 1.26e-4 mV, above the 1.1e-4 mV proposed below, and ten times it
  exceeds the smallest defect. The proposed `V_m` bound holds for default compiler settings only.
- The exact `w` test passes on jax 0.11.2, inside the supported range, because of its three seeds: 11 of 96 seeds
  differ by one unit in the last place. The exact MCC `sources` test likewise: 12 of 32 seeds differ.
- AdEx `V_m` over all 500 steps of 192 seeds exceeds the 1e-4 mV contract on 0 seeds with jax 0.10.2, on 11 with 0.11.2
  (at most 2.3e-4 mV) and on 5 with 0.12.1 (at most 1.4e-4 mV). The excess is inside the supported range already; the
  tests' own seeds stay below the bound. In the 8 largest cases of each of 0.11.2 and 0.12.1 the cell is on its upstroke
  (V near -40 mV, slope 6 to 10 mV/ms), where the exponential term would amplify a rounding error (inferred); the gap equals a time shift of at most 3.2e-5 ms,
  and no spike moves. HN's ruling "do NOT raise on a future failure" stands, so the bound is unchanged and this is
  reported for a ruling.

Ruled (HN, 2026-12-24: "yes proceed" to these limits, to take effect only when jaxfne starts allowing jax 0.12): `w` atol 3e-4 pA; MCC `sources` atol 1.9e-5 and `V_m` atol 1.1e-4 mV; HH
float32 asserts spikes and the 0.1 mV peak, and the float64 test `test_batch_multi_path_matches_serial_float64`
(added now, a new check) carries the strict comparison. The one-ulp boundary control on `w` in
`test_simulate_seed_determinism` would change with the bound; `g` and `ref` stay bitwise.

Not ruled: the 1e-4 mV contract on AdEx `V_m`, and the six tests against stored values and the position digest, which hold on the recording CPU target only.

Measured on `bdbec1f4` (the float64 defect on `55c89f8b`). The scripts and raw numbers are archived outside the repository, in
`jax012_route_differences_2026-12-23` (ask the maintainers).
