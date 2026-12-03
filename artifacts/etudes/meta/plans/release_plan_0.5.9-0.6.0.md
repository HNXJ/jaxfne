# Release plan 0.5.9–0.6.0

Hamm 2026-10-26: 0.5.9 packages follow the arXiv plan
(`artifacts/programme/design/plans/arxiv_paper_plan.md`); 0.6.0 is the post-peer-review acceptance
release, hard and complete. Replaces §4 of `artifacts/etudes/meta/release_plan_0.5.7-0.5.10.md`; its
§5 (execution) and §6 (exit gate) stay. Tags, main and PyPI need Hamm's word per release.

| Release | Theme | Scope |
|---|---|---|
| 0.5.9 | Language, H-state, replications | F1, F3, F5–F7; S1, S2, S5, S8–S14; C3, C5, C8 |
| 0.5.10 | Geometry, compute, extras | F2, F4; S3, S4, S6, S7, S16; C4, C6, C7 |
| 0.5.11 | Submission | F8, S15; manuscript, refreeze, review, arXiv; C1, C2, C9–C12 at 100 |
| 0.6.0 | Acceptance | peer-review revisions; the exit gate below |

Re-homed: Potjans 2014 to 0.5.9; AT-10-R6, the LIF GPU kernel and Mejias 2016 to 0.5.10. Lee,
Pennartz and Mejias 2025, Mazzoni 2015 and EEG validity name no figure and wait for an amendment.

## 0.5.9 packages

| Id | Package | Work | Done when |
|---|---|---|---|
| 9A | Language (F1, S1, S2, C3) | 8 open rows of `definition_map.md` (D17, D21, D26, D28, D31, D32, D34, D35); F1, S2 generators | each row names a public symbol with a test; F1, S1, S2 regenerate in one command |
| 9B | H-state (F3, S5, C5) | typed coupling check on D34; S5 per rule; F3 | a coupling-bypass mutant fails; F3, S5 regenerate |
| 9C | Emitters (F5, S8, S9, C8) | Brunel S1 (`fixed_indegree`); Izhikevich E1: per-edge uniform weights, per-cell Gaussian noise on `construct`, then the library-path prereg | E1 finding closed; scored under signed preregs |
| 9D | Circuits (F6, S10, S11, C8) | Potjans P3; CAMINOS scored sweeps rerun on the core route | caminos S2 findings closed; Potjans scored |
| 9E | Plasticity, fit (F7, S12–S14, C8) | Vogels rerun and P3; PCL R2–R5 (R4 prereg signed first); GSDR pilot with MCDP, prereg, P3 | F7 shows passes; each failure in its S figure |
| 9F | Mechanics (C2, C9) | JUnit parity classifier; figure lock file; clean-checkout figure job | rc gate end to end on the candidate |
| 9G | Carried | jnwb dashboard schema and receipt hashes (C8); dark twins, page test, theme, docs leftovers | nothing blocks 0.5.9 |

Agent work starts now (9F, E1 core, generators, PCL design study, pilots, CAMINOS rerun); scored
runs wait for signatures. At most 3 lanes.

| Hamm | Decision | Recommendation |
|---|---|---|
| H1 | F1–F8 against frozen fig01–fig07 | Ruled 2026-10-26: F1 fig01, F3 fig06, S15 fig05; fig02–04 and fig07 stay frozen evidence outside the paper |
| H2 | 9A names | Ruled 2026-10-26: D21 maps to the existing public `resolve_edge_weight`; D34 becomes public `rbd_recurrent_gain` |
| H3 | Signatures | Open: the Potjans and Vogels preregs are templates; estimands and pilots first, then signature; GSDR, Destexhe after pilots; Izhikevich E1; PCL-R4 |
| H4 | C1 numbering CL-22 to CL-26 | Ruled 2026-10-26: the ledger keeps CL-1 to CL-26; E2 claims are CL-27 to CL-34 |
| H5 | LICENSE name, data statement, data licences | Ruled 2026-10-26: LICENSE names Hamed Nejat; third-party inputs are cited by DOI and licence and never redistributed |

## 0.5.9 checklist and score

Weights sum to 100: packages 70, exit gate (`release_plan_0.5.7-0.5.10.md` §6) 30. A row earns its
weight only when its "Done when" check holds; partial credit is the share of its named checks that hold.
Score on 2026-11-04 after publication: 100/100 (Gate 5 0 to 6: v0.5.9 tagged on main e0160dfc, Release, PyPI). 94.0 after the rc gate on bb3680d5 (9F 6 to 8, Gate 1 4 to 6, Gate 2 6 to 8); 88.0 after the candidate and its second review: Gate 3 0 to 4, Gate 4 0 to 6; 78.0 after R5-exact, S13 and F7: 9D 6 to 12, 9E 9.3 to 14, Gate 1 0 to 4; 69.0 before F7; 63.3 at ba788393, 63.3 at fd5a9c27, 58.7 at 702c1d61, 52.7 at dceb49b0, 48 at ff12072c, 40 at 8da66a42, 28 at 4ce58b4c).

| Id | Weight | Evidence 2026-10-31 | Score |
|---|---|---|---|
| 9A Language | 12 | `definition_map.md` rows all name a symbol and a test; `supplement.py` regenerates S1 (35 of 35 mapped), S2 (2 calibration rows, 0 failed) and S5 in one command; F1 re-renders RGBA-identical in `run_test_gate.py publication`. The specializer `PV[model=IZH]` (T-45) is outside the "Done when" check | 12 |
| 9B H-state | 10 | `tests/test_d34_typed_coupling.py`: the neutral reduction and the composition check fail under a bypass and a map-dropping mutant (hand-applied); S5 regenerates for 7 rules; F3 (fig06) re-renders RGBA-identical | 10 |
| 9C Emitters | 10 | `fixed_indegree` in `jaxfne/connectivity.py`; Izhikevich P6 v2 signed (Hamm 2026-10-31) and scored PASS, Q1-Q5 on seeds 2-6 (`RESULT_P6.md`, `core/p6_v2_score.json`); E1 closed in `check_replications.py` (the core runner calls `construct` and `.simulate`) | 10 |
| 9D Circuits | 12 | Potjans P3 v2 signed (Hamm 2026-11-02) and scored off on seeds 4-8 (`potjans2014/RESULT_P3.md`, 42e7f618): 1 of 2 checks. CAMINOS: the Cell Reports core port open (T-30; lanes a-d landed); equivalence E1 (TOST ±5%) at the confirmatory n 12 not equivalent, 20 of 24 cells (`caminos/RESULT_FIGURES.md`, ba788393); Hamm kept the oracle 2026-11-03 and granted permanent exceptions for the `cellrep_figures.py` and `attribute_o83.py` S2 entries, so no CAMINOS S2 finding is outside Hamm's exceptions (`check_replications.py --check`: 0 unlisted) | 12 |
| 9E Plasticity, fit | 14 | GSDR P3 fit signed (Hamm 2026-11-01) and scored FAIL, 0 of 5 seeds (`RESULT_P3_fit.md`), shown in S14 (`supplement.py write_s14`). Vogels P3 v4 signed (Hamm 2026-11-02) and scored off on R-E, 4.13 Hz against 3 Hz (`vogels2011/RESULT_P3.md`), shown in S12 (`write_s12`, fd5a9c27). PCL: R4b signed (Hamm 2026-11-03); R5-exact scored FAIL, 4 of 16 files (`pcl/prereg/P3_fig3_r5_exact_result.md`), shown in S13 with the signed v4 and v5 failures (`write_s13`); R5-approximate moved to 0.5.10 (Hamm 2026-11-03). Checks: each failure in its S figure holds (3 of 3 papers); F7 shows the passes (`fig07_validation.py`: PCL T1, T3, T4 under v5, Vogels CONV and O-DROP, 11 of 11 criteria recomputed from the score JSONs; `tests/test_fig07_validation.py`) | 14 |
| 9F Mechanics | 8 | `check_junit_parity.py` in the gate; `.github/figure_env_lock.txt`; `publication` job in `release_ci.yml`; rc gate PASS end to end at dev 5934aac1 (2026-11-02, Release CI run 41488687157 JUnit reused; attestation `F:/warehouse/jaxfne/rc_5934aac1/rc_gate_attestation.json`, sha256 715095b8…); on the 0.5.9 candidate bb3680d5: RC GATE PASS 2026-11-04 (Release CI run 41720575544 JUnit reused, tree d162c31d; wheel smoke 0.5.9; attestation `F:/warehouse/jaxfne/rc_bb3680d5/rc_gate_attestation.json`, sha256 f52bdb34…, commit bb3680d5, working tree clean) | 8 |
| 9G Carried | 4 | dashboard schema `jaxfne-replications/2` with receipt hashes, dark twins, the replications page check and the theme are in place (agy sweep, observed); changelog: each of the 55 `jaxfne/` commits since v0.5.8 maps to a fragment or changes no behavior (Muse sweep 2026-10-31; its two unmatched commits read by hand: 9c9cd3af docstring only, ac29227a gained `evidence_dirs_under_temp.changed.md`); assembled section 26 of 30 ghost hits | 4 |
| Gate 1 packages closed or moved | 6 | 9A-9G closed: 9D and 9E closed 2026-11-03 (PCL R5-approximate and P-052 moved to 0.5.10 by Hamm 2026-11-03), 9F closed 2026-11-04 (rc gate PASS on bb3680d5) | 6 |
| Gate 2 broad, CI, replications, dashboard | 8 | On the release SHA bb3680d5: Release CI run 41720575544 success (broad, slow and notebook pytest on Python 3.11 and 3.14), CI (Fast) success; `check_replications.py --check` 28 known, 0 unlisted, 0 stale; `build_dashboard_data.py --check` fresh. The local broad gate at 190432a4 failed 7 tests on 120 s example timeouts under the R5 load (passed alone) and one stale doc exemption (fixed in bb3680d5) | 8 |
| Gate 3 `release_body.py --check` | 4 | 0.5.9 candidate (2026-11-03): version 0.5.9 in `pyproject.toml` and the version files; `assemble_changelog.py --version 0.5.9 --date 2026-11-03` assembled 83 fragments; `release_body.py --tag v0.5.9 --check` PASS | 4 |
| Gate 4 second review, receipt | 6 | opencode Muse review of the 0.5.9 candidate 190432a4 (2026-11-03): NON-BLOCKING, 0 blocking, 1 should-fix (an `in_degree` refusal message, moved to 0.5.10, todo 30), 2 notes; every Changed and Fixed bullet and the first 10 Added read against `jaxfne/`, none wrong. Receipt `F:/warehouse/jaxfne/rc_190432a4/second_review_muse.md` (sha256 4d07f396…) with its packet (b6586f4d…) | 6 |
| Gate 5 tag, main, PyPI | 6 | Hamm's go 2026-11-04. Main CI failed on two missing test-gate imports (PyYAML, Markdown), each fixed with a failing-first test (PRs #121, #122); main CI green on e0160dfc (CI (Fast) 41922217570, Release CI 41922217824); tag v0.5.9 (e621eff7) on e0160dfc; GitHub Release; PyPI by publish run 41935856859, sha256 equal to the release-dist bytes (wheel 6e962c1e…, sdist 2aef7eac…); fresh-venv install imports 0.5.9. Receipt `artifacts/release/v0_5_9_release_receipt.json` | 6 |

## 0.5.10 packages and checklist (approved by Hamm 2026-11-05 on a review pass, revised the same day)

Written from the 0.5.10 scope below, the arXiv plan rows F2, F4, S3, S4, S6, S7, S16, C4, C6, C7 (each done-when is
its C row's check), and the todo rows moved to 0.5.10. Re-scoped 2026-11-28 (O-CHECKLIST option a, Hamm): the four moved rows (B5 2, C1 4, D3 2, F6 1.5 = 9.5) leave the
0.5.10 checklist; their weight is out of 0.5.10 and their score is out. Weights now sum to 90.5: packages 60.5, exit
gate 30 (Gates 1-5 with the 0.5.9 weights). The 0.5.10 ceiling is 90.5, Gate 5 included. Each item carries its own weight and scores in full when its check is cited; no partial
credit.

Score 2026-12-01 after publication: 90.5/90.5 (Gate 5 0 to 6: v0.5.10 tagged on 3e8af3bb, Release, PyPI, main e44462f8 by PR #136). Before it: 84.5/90.5, Gate 2 counted under the R04 exception (packages 60.5 of 60.5: B2 3 and B3 4 added; Gates 1-4 24 of 24). Score 2026-11-28: 49.5/90.5 (after the O-CHECKLIST re-scope above; F5 scored 1.5 at 85eaa989, AdEx 0.75 and LIF 0.75, on the evidence in its row). Score 2026-11-26: 48/100 (packages 48 of 70, gates 0 of 30; A2 scored 3: the S4 writer and six tests, with signs covered by `test_explicit_tensor_preserves_identity_geometry_sign_and_receptor` in `tests/test_neuronal_tensor_connectivity.py:283`). Score 2026-11-25: 45/100 (packages 45 of 70, gates 0 of 30). G2 counts 2 on the 2026-11-25 broad run (`check_replications` findings 28, known 28, unlisted 0); its receipt waits for the release SHA. B5 moved to 0.5.11 by the 2026-11-25 CPU-scoped ruling (applied 2026-11-28) and counts 0. C1, D3 and F6 are moved to 0.5.11 (Hamm 2026-11-23) and count 0. Reachable without Gate 5: 84.5 of 100; with Gate 5: 90.5 of 100 (Gate 5 weighs 6). The 9.5 points in moved rows (C1 4, D3 2, F6 1.5, B5 2) cannot score unless Hamm re-scopes the checklist (O-CHECKLIST; superseded: re-scoped 2026-11-28, ceiling 90.5). Score 2026-11-19: 43/100 (packages 43 of 70, gates 0 of 30; 10G G1 scored 3; the 10B, 10F and 10G subtotals had not followed the 2026-11-12 items and now sum them). Score 2026-11-12: 40/100 (packages 40 of 70, gates 0 of 30; 10B B4 scored 2, 10D D4 scored 2, 10E E1 scored 7, E2 scored 3, 10F F4 scored 1, 10G G3 scored 1). Score 2026-11-08: 24/100 (packages 24 of 70; A3 4 on O-91 option 1, recommended and taken on Hamm's standing go; D2 4 on O-94 option 1, Hamm 2026-11-08 in the session chat: "yes proceed with the recommendations"). Score 2026-11-07: 16/100 (packages 16 of 70, gates 0 of 30; C2 done). Score 2026-11-06: 14/100 (D1 landed, B1 signed). Score 2026-11-05: 7/100. The 8.5 of the draft counted items implicitly and gave
T-31 half credit; with items enumerated, T-31 splits into two items, one done.

| Item | Weight | What | Done when (cited check) | State (dated per row; checked 2026-11-25) | Score |
|---|---|---|---|---|---|
| **10A Geometry** (F2, S3, S4, C4) | **14** | | | | **14** |
| A1 | 4 | Atlas AT-10-N20, F2 rendered from it | F2 renders from the AT-10-N20 receipt | done (2026-11-30): AT-10-N20 rerun at `6a267096` (package identical to the candidate `f6dff59f`) into `artifacts/publication/atlas/v0.5.10/AT-10-N20/`, superseded 474c4065 bundle deleted; F2 rendered from its receipt by `scripts/publication_figures/fig_f2_geometry_containment.py` to `artifacts/publication/atlas/v0.5.10/F2/`, 0 mismatches on 4 checks (`tests/test_fig_f2_geometry_containment.py`); P-075 resolved | 4 |
| A2 | 3 | S4 NeuronalTensor schema and flattening | S4 written from the schema; identity, topology, signs and positions kept through flattening, each by a test | open (2026-11-25): schema tag and `to_dict` exist (`jaxfne/neuronal_tensor.py`); the S4 writer and six tests exist (94d54e25; the tests since 898137c0); signs by `test_explicit_tensor_preserves_identity_geometry_sign_and_receptor`; scored 2026-11-26 | 3 |
| A3 | 4 | S3 geometry property tests: round trip, permutation, rigid transform | each test fails on a planted broken invariant | the radius sampler's tests cover rotation, translation, permutation and save-load (`tests/test_geometry_radius_rotation.py`); 2026-11-06: 5 tests each killed by a planted break (`artifacts/etudes/core_checks/geometry_mutation_receipt_0510.md`, bf26a4c6); the neuron-relabelling permutation test could not fail and was dropped: spec-level permutation needs order-independent construction, moved to 0.5.11 (O-91 option 1, Hamm's standing go 2026-11-07); scored on the 5 killed tests | 4 |
| A4 | 3 | C4 Euclidean radius cutoff with its rotation test (T-R28) | `tests/test_geometry_radius_rotation.py` | done (de86aa67) | 3 |
| **10B Compute** (F4, S6, C6) | **12** | | | | **12** |
| B1 | 3 | benchmark prereg | signed before any scored run | done: `artifacts/runs/benchmark/prereg/PREREG_B1_0510.md` signed by Hamm 2026-11-06, hash pinned (3c008063) | 3 |
| B2 | 3 | CPU and GPU receipts: neuron-steps/s against N, compile against run, vmap, float32/64 | receipts hash-pinned | done 2026-12-01: 132 jaxfne CPU receipts (91 at 28c8f4d1, 41 at bba23e67 under amendment 6; `git diff 28c8f4d1 bba23e67 -- jaxfne/` empty), committed a57b714f in `artifacts/runs/benchmark/b2_0510/grid/`, pinned by `manifest.json` (`--check-manifest`: present 132, not_run 132 by amendments 4 and 6, GPU half 132 deferred to task-b2gpu, problems 0); neuron-steps/s, compile, run, vmap (B) and float32/64 per cell; independent validation `VALIDATION.md` there (2364fb64) | 3 |
| B3 | 4 | Brian2, NEST and Jaxley baselines where the model class applies | each baseline's receipt pinned, or its class mismatch recorded | done 2026-12-01: 23 baseline receipts at bba23e67 (Brian2, NEST at the P-078-fixed ports; Jaxley), pinned by `b2_0510/baselines/manifest.json` (problems 0; 12 not run by amendments 4 and 6); `--check-validity` 155 VALID, 0 INVALID; class mismatches recorded in the prereg's matched-class table (Jaxley M3 only, Brian2/NEST M1/M2) | 4 |
| B4 | 2 | `build_config` repair | its failing-first test | done 2026-11-12: `scripts/cortical_column_localized_workflow.py` builds with `geometry='laminar'`, `tests/test_build_config_declared_layers.py` (failing-first confirmed) | 2 |
| B5 | out | LIF edge kernel on GPU (T-32) | GPU receipt equal to CPU within the declared tolerance | met 2026-11-23 (receipt 8414e390; counts at the candidate SHA only). Moved to 0.5.11 by the 2026-11-25 CPU-scoped ruling (applied 2026-11-28, Hamm): GPU-specific acceptance moves; closing check kept; weight out of 0.5.10 (O-CHECKLIST, 2026-11-28); not counted as passed | out |
| **10C Augmentation** (F4, S7, C7) | **2** | | | | **2** |
| C1 | out | ensemble study with provenance; S7 panel | S7 renders from pinned receipts | moved to 0.5.11 (Hamm 2026-11-23; T-C1) | out |
| C2 | 2 | determinism | two seeds change output; the same seed reproduces (C7 check) | done 2026-11-07: `tests/test_simulate_seed_determinism.py` (44b847f5, e9e570e8) holds for Izhikevich, homeostatic_ei, LIF, rate, AdEx; HH has no noise and refuses a nonzero seed (tested, killed by a planted removal); dev 1e7ee1e5 | 2 |
| **10D Extras** (S16) | **10** | | | | **10** |
| D1 | 4 | kernel LFP: `6eb3c6b8`, `44cd0111`, `ff45364b` from `_temp_kernel-lfp`, then the iSTDP out-degree check and `coherence_radius_um` with its two limit tests (T-47) | each on dev with its tests | done 2026-11-06: kernel LFP 616c8756, bc83f4eb; iSTDP check already on dev (85199ade); coherence radius f2f63b1c (`coherence_limited_lfp_power`, `tests/test_kernel_lfp.py`); dev f96c91e6, broad gate 8206 passed | 4 |
| D2 | 4 | Jansen-Rit 1995 neural-mass emitter and its P1 (T-48) | emitter tests on dev; P3 scored (amended from "P1 scored", O-94, Hamm 2026-11-08) | emitter `jaxfne/emitters_jansen_rit.py` with 19 tests on dev (cf706780); P1 source record with paper constants (6409608c); P3 v1 signed (7ef8ff99, keeper on Hamm's standing go) and scored PASS 5 of 5 (`jansenrit1995/RESULT_P3.md`, score sha256 ca0c9d75); `SOURCE_P1.md` still lists unknowns (P1's own gap list stays open) | 4 |
| D3 | out | Mejias 2016 G6 (T-32) | G6 scored | moved to 0.5.11 (Hamm 2026-11-23; T-D3) | out |
| D4 | 2 | S16 regenerated, Destexhe 2009 panel from its scored P3 receipts | S16 renders from pinned receipts | done 2026-11-12: `scripts/publication_figures/supplement.py::write_s16` renders from `destexhe2009/run/p3_v3_verdict.json`, tested in `tests/test_supplement_generators.py` (17 passed) | 2 |
| **10E PCL Fig 3** | **10** | | | | **10** |
| E1 | 7 | R5-approximate under signed R4b, scored in `pcl/prereg/` | result file and score JSON pinned | done 2026-11-12: all 3168 tasks scored FAIL (`pcl/prereg/P3_fig3_r5_approx_result.md`, `scores/fig3_r5_approx.json`); oracle check compared (1246 equal, 1922 differing; `approx_diff.json`) | 7 |
| E2 | 3 | P-055 attributed (R5-exact, 4 of 16 files equal) | the cause named with its receipt in the issue log | done 2026-11-12: attributed in `ISSUE_LOG.md` P-055 (complex long tau_m and 64x fan-in accumulate sub-millivolt float differences, delaying near-threshold complex spikes and top-down feedback) | 3 |
| **10F Carried** | **6.5** | | | | **6.5** |
| F1 | 1 | the `in_degree` refusal message (0.5.9 Gate 4 should-fix) | its test | done (9e7c2044) | 1 |
| F2 | 2 | P-BALANCED: `BackgroundNoise`, `baseline_drive`, the balanced-1000n preset | `tests/test_balanced_preset_acceptance.py` | done (e179a2d0..9dd1c111; Hamm 2026-11-05: retune under the unchanged bounds; seeds 0-4 CV 0.742-0.755, shift 0.236-0.257) | 2 |
| F3 | 1 | AGSDR log-scale bounds (T-31) | `tests/test_agsdr_log_scale.py`, linear bounds bit-identical | done (733b3960) | 1 |
| F4 | 1 | the GSDR lane names its log-scale parameters (T-31) | named in the GSDR lane with a new prereg for any new fit | done 2026-11-12: named in `artifacts/etudes/papers/gsdr2026/PORT_SPEC.md` §10.1 (`ou_sigma`/`noise_gain`, `gAMPA`, `gGABAa`), tested in `tests/test_agsdr_log_scale.py` (16 passed) | 1 |
| F5 | 1.5 | T-32: GSDR on `simulate_hh_batch`; seed and candidate batching for AdEx, LIF and `Model.tune`; core homes for lane analysis | AdEx 0.75 and LIF 0.75, each on its own independent equivalence test PASS under five conditions (T-F5-adex, T-F5-lif); `Model.tune` deferred to 0.5.11 with no implied equivalence (T-F5-tune). Split authorized by Hamm 2026-11-28 (O-F5SPLIT); a failure in one of AdEx or LIF is not compensated by the other | GSDR `--batch` opt-in within rel 1e-2 (117396a6, Hamm 2026-11-06); `jaxfne.analysis.isi_ratio` (51c86dab); the `Model.tune` half moved 2026-11-23 and is deferred to 0.5.11. Spikes and V_m checker verified at dev 009e7a5f (broad gate 8513 passed; reviewer ACCEPT); output scope closed at 85eaa989 by Hamm's rulings O-F5G and O-F5H (2026-11-28): AdEx final V, w, ref, g checked against the raw kernel; LIF H_final under a test-only dH != 0 rule with planted controls; broad gate 8519 passed, 0 failed; CI (Fast) run 46197828215 success on 85eaa989 (3.11, 3.14, fast-build; the 3.15 leg was added later); reviewer ACCEPT on the F5 commits; SHA-bound re-run at 85eaa989 by an independent reviewer agent (2026-11-28): the 15 F5 tests pass, and mutations of the expected V (AdEx) and of the drift rule (LIF) make the positive, boundary and fixture-live checks fail. Scored 2026-11-28 under Hamm's "resolve all" (2026-11-28), reading T-32c as covered by the two sub-rows | 1.5 |
| F6 | out | T-R28: dashboard P1 then P2; the jitter reader on larger sets | each with its commit and receipt | moved to 0.5.11 (Hamm 2026-11-23; S11: the P1/P2 text is unrecovered) | out |
| **10G Replication coverage** | **6** | | | | **6** |
| G1 | 3 | CAMINOS panels not yet run, added to the Notebooks tab: PLoS Fig 5, Fig 3 and 4A mean-field rows (Cell Reports 1A, 2A/2B bottom, 6A top, 6B stay excluded per `caminos/RESULT_FIGURES.md:198-199`; O-88, Hamm's standing go 2026-11-07) | each panel in its exported notebook from pinned runs | done 2026-11-19: `plos_suite.ipynb` exported to `dashboard/notebooks/caminos-plos-2026.html` with Fig 5A (`plos_text/fig5a_sweep_8516c721.json`), Fig 4A mean field (`plos_text/fig4a_sweep_b0ea3f66.json`, `RESULT_MEANFIELD.md` Fig 4A) and the Fig 3C-F mean-field rows (`plosr_mf_e7a2ab7c/`, `RESULT_PLOS_FIGS.md` last section), each run with its SHA and hashes | 3 |
| G2 | 2 | T-30 conformance | `check_replications.py --check` lists no violation without Hamm's exception (2026-11-05: 28 known, 0 unlisted) | met; re-verified 2026-11-25 on the broad run (findings 28, known 28, unlisted 0); the receipt counts at the release SHA | 2 |
| G3 | 1 | T-46 reproducibility audit section 7, the gaps touching 0.5.10 | section 7 cites each closed gap | done 2026-11-12: `artifacts/programme/paper/reproducibility_audit.md` §7 updated retiring Jansen-Rit, kernel-LFP, NEST/Jaxley rows | 1 |
| **Gates** | **30** | | | | **24** |
| Gate 1 | 6 | every package closed or moved with Hamm's dated ruling | the checklist | met 2026-12-01: every package row is at its weight or out with a dated ruling (B5, C1, D3, F6: Hamm 2026-11-23 and 2026-11-25; A3 permutation and F5 `Model.tune`: O-91 2026-11-07, O-F5SPLIT 2026-11-28) | 6 |
| Gate 2 | 8 | broad gate, CI, replications audit, dashboard fresh on the release SHA | each command exits 0 | met 2026-12-01 on the release SHA 3e8af3bb, R04 by acceptance exception: release CI run 46667175374 success (static-docs, release-test 3.11 on Linux jax 0.10.2: 8662 passed, 0 failed (plain pytest, not `run_test_gate.py broad`); release-test 3.15 on jax 0.11.2: 8674 passed, 0 failed; paper-lanes, publication, release-build, release-gate); local broad gate in a clone 8610 passed, 49 skipped, 0 failed, 9 lanes PASS; RC gate PASS (R53: environment parity, CI reuse of the broad, slow and notebook sweeps, examples, build, twine check, clean wheel install); `check_replications.py --check` 28 known, 0 unlisted, 0 stale; `build_dashboard_data.py --check` fresh; record integrity 272 pinned, 0 violations. R04 not met as written: S21 option (a) (solmind plan §10.3 item 6, ruled 2026-11-23) defines the matching host as Linux, jax 0.10.2 and the CI py3.11 pin, and R04 needs a `run_test_gate.py broad --no-stamp` receipt there; the broad gate ran on Linux jax 0.10.2 under Python 3.14 and the CI 3.11 leg ran plain pytest (no local 3.11). Ruled (Hamm 2026-12-01, O-R04: "Exception + go (Recommended)"): acceptance exception on this evidence; the go for tag, main, Release and PyPI at 3e8af3bb in the same answer. Release CI 46585946381 at 515f4bb0 failed one 3.11 test (operator inventory reprs), fixed in 3e8af3bb | 8 |
| Gate 3 | 4 | version, changelog, `release_body.py --check` | PASS on the release SHA | met 2026-12-01 at 3e8af3bb: version 0.5.10 in pyproject and the version files (import probe 0.5.10, wheel smoke 0.5.10); changelog v0.5.10 section; `release_body.py --tag v0.5.10 --check` PASS | 4 |
| Gate 4 | 6 | second review with its receipt | receipt committed | met 2026-12-01: Gemini Neon review of the candidate b936ebbc, NON-BLOCKING (0 blocking, 3 should-fix, 3 notes; 19 of 20 Changed/Removed/Fixed bullets hold; the partial one, the `in_degree` refusal, rescoped in f2be9e6a; the cache bullet scoped to its key in 515f4bb0); should-fix items held for 0.5.11 (task-reviewfu (g)-(k)). Receipt `/mnt/f/warehouse/jaxfne/rc_b936ebbc/second_review_neon.md` (sha256 0b90ca88…) with its packet (7da8a82d…). Delta b936ebbc..3e8af3bb (release SHA; `jaxfne/` unchanged) reviewed by Gemini Neon 2026-12-01: NON-BLOCKING, 0 should-fix, 2 notes (task-reviewfu (l), task-annrecurse); receipt `/mnt/f/warehouse/jaxfne/rc_3e8af3bb/delta_review_neon.md` (sha256 8a9a6b47…) with its packet (b0e2bd43…) | 6 |
| Gate 5 | 6 | Hamm's go: tag, main, Release, PyPI | 0.5.10 on PyPI from the tagged SHA | met 2026-12-01 (Hamm 2026-12-01: "Tag+PyPI at 3e8af3bb, PR main (Recommended)", since protect-main admits main updates only through a PR): tag v0.5.10 (364e24d4) on 3e8af3bb; GitHub Release; PyPI by publish run 46725870692, sha256 equal to the release-dist bytes of release CI 46667175374 (wheel fa2a2a3d…, sdist 000b8349…); fresh Python 3.14.4 venv installs from PyPI and imports 0.5.10, pip check clean; main e44462f8 = merge of PR #136 (head 3e8af3bb, PR release CI 46725999373 success), tree 76ac5c12 equal to the tagged tree. Receipt `artifacts/release/v0_5_10_release_receipt.json` | 6 |
| Owner | 0 | P-052 surrogate fitness (O-85); T-62 Fig 1D raw data (O-86); a named figure for Lee 2025 and Mazzoni 2015 (O-87); each yes adds an item (O-88 ruled 2026-11-08: the Cell Reports panels stay out of G1) | Hamm rules on each | open | - |

## Later releases

Unified roadmap through `0.5.15` (synchronized `2026-12-01` with `artifacts/programme/design/plans/ocma/ocma_jaxfne_0.5.10-0.5.15.md`; prerequisites before dependents, minimizing rework). `0.5.11` follows Hamm's `O-0511` split ruling (`2026-12-01`); `0.5.12–0.5.15` are **proposed pre-0.6.0 milestones** subject to Hamm's release-sequence authority (`0.6.0` remains post-review acceptance):

- `0.5.10` (published `2026-12-01` at `3e8af3bb` / PyPI, `main` `e44462f8`, `90.5/90.5`, Gate 2 R04 by acceptance exception): F2 with AT-10-N20 and C4 turn-invariance wording; F4 with B1/B2/B3 CPU receipts (155 VALID), `build_config` repair; S16 (Destexhe, kernel LFP, Jansen-Rit); PCL R5-approximate FAIL + P-055 attribution; CAMINOS PLoS panels; conformance and dashboard freshness (`B5`, `C1`, `D3`, `F6` moved out).
- `0.5.11` — **Correctness, Semantics & Evidence Hygiene** (ruled `O-0511` option 1): Package 11A (`O-LAYERS` `1a/2a/3a` approved `2026-12-01` in parallel Lane 1, `task-reviewfu` (a),(c),(d),(h),(i),(k),(l),(q),(r),(s), `task-p076parity`, `task-annrecurse`, `task-crlfwriters`), bounded cross-project `task-adex-source-feedback` (`simulate_adex` / `Simulation.source_feedback` / `Signals.q`, distinct from `0.5.12` `task-ephaptic`), Package 11B (`task-filebudget` class 7 name search + cut 2 after preconditions, stack organization), fast independent 11E diagnostics (`task-m1siegert`, `task-m1prof`, `task-reviewfu` (e)), and `task-pbtransfer` cleanup on jomission acceptance.
- `0.5.12` *(proposed)* — **Core Theory Scope, GPU Qualification & Model Fidelity**: Package 11F (`task-gpunondet` -> `task-b2gpu`), Package 11D Stage-2 theory gaps (`task-ephaptic`, `T-94`, `task-source-scope`, `task-hinv`, `task-dmap`, `task-n2-plant`, `task-repl-tfne`), and remaining 11E (`T-F5-tune`, `T-90`/P-056 pending owner inputs, `T-R28` core checks). Closes theory/GPU evidence before manuscript freeze.
- `0.5.13` *(proposed)* — **Paper Mechanics, OCMA Refresh & arXiv Submission**: Package 11C (C1/C2/C9–C12 to 100/100, F8 & S15 from dashboard, `task-receipts`, `task-reviewfu` (b),(f) claim-ledger v2), OCMA 24-factor refresh + second-model-family sensitivity, Package 11G (`T-C1` S7 augmentation, `T-R49-FIX` visual audit, `T-AI-DOC`, `T-FIG05`/`T-MAC`/`T-MATCH`, stages 13–15, arXiv submission on Hamm's go).
- `0.5.14` *(proposed)* — **Thinning, Slop Removal & New Replication Lanes**: Deduplicate pathways/stored-only params/dead shims, `T-D3` Mejias 2016 G6, `T-32` Lee 2025 Fig 6 & Mazzoni 2015 Fig 5, PCL Fig 4–6, `task-mixfam`, P-052 surrogate training prereg, `T-54` awesome-jax PR.
- `0.5.15` *(proposed)* — **Integration, Observation-Specific Reduction & Pre-0.6.0 Qualification**: Full Atlas observation-specific reduction matrix, source-field approximation validation, cross-backend performance, fresh-clone reproducibility, dashboard/OCMA evidence closure ahead of `0.6.0` post-review acceptance.
- `0.6.0` exit gate (proposed, Hamm amends): every review point answered; C1–C12 rechecked on the
  accepted text; 0 open issues; no replication finding outside Hamm's exceptions; every skip and
  xfail with a reason; rc gate end to end; figures, docs and dashboard rebuilt from a clean tag.

One Haiku 5.5 subagent per lane in its own clone; the dispatcher keeps science, verdicts and pushes.
Heavy runs on Colab. Main figures carry no negative results. Missed work moves on with its reason.

## 0.5.11 packages (proposed 2026-12-01; ruled in part the same day, see the ruling paragraph)

Plan stage of block B-2026-12-01-3 (PREE). Written at dev fe3540e0 after the 0.5.10 publication, revised the same
day after the plan review by a second model family (verdict REVISE; each adopted point below was checked against
the code or run), and after a non-writer's recount of the survey. Ruling 2026-12-01 (open stack, O-0511): the set is approved as one decision: scope option 1, cuts 1-3 within
their reviewed scope, the jomission transfer, unknown selector keys refused on both compilers. Conditions: the
broad gate complete and every failure classified before integration; 97 files is an upper bound, exact counts
come from the survey; destination ownership confirmed before a transferred row is removed here; both compilers
tested on valid and invalid selectors with valid behaviour preserved; the candidate verified independently,
integrated into `dev`, the temporary branch retired. Not ruled: the goal-stack edits (ratification pending),
cut 2's preconditions, the `Net`/`Config` text. No release is authorized by it.

### Scope question (O-0511 a)

The scope line above makes 0.5.11 the submission release: fifteen manuscript stages, C1-C12 at 100, about a
dozen owner decisions. The stacks also hold 0.5.11 engineering rows that need no decision. Options:
1. Split (recommended): 0.5.11 = correctness (11A) and evidence hygiene (11B, cuts as ruled), with the 11E rows
   that close on their own; submission (11C, 11D, 11G: C1-C12, stages 1-15) = the release after. C1, C2 and C9
   cannot close before the stage 2 theory rows and the figure rows, so paper mechanics goes with submission.
2. Keep 0.5.11 = submission and carry 11A-11B inside it; the release then waits for every owner decision.

### Packages

Every row of `todo_stack.md`, `open_stack.md` and the issue log's Open section is in one package, except three bookkeeping rows: O-0511 and task-0511plan (this proposal) and P-047 (resolved, moves with the next closed batch).

| Id | Package | Rows | Done when | Needs Hamm |
|---|---|---|---|---|
| 11A | Correctness: a public parameter is realized or refused | task-reviewfu (a), (c), (d), (h), (i), (k), (l), (m)-(r); task-selectors (P-079); task-p076parity (P-076); task-annrecurse; task-crlfwriters; task-adex-source-feedback (bounded `0.5.11` dependency, separate from `0.5.12` `task-ephaptic`) | each item has a red-first test or its grep check; broad gate 0 failed; outside review | (c): `Net`/`Config` text; P-079: which contract |
| 11B | Evidence hygiene: shrink and order `artifacts/` | task-filebudget (O-BUDGET); the cuts below; todo and open stacks regrouped by version | tracked files at most `budget_files` - 160; record integrity 0 violations; every reader of a moved path resolves | yes: cuts 1-3 |
| 11C | Paper mechanics | task-0511plan rows for C1 (0 orphan claims), C2 (one command per figure, fresh-clone build), C9 (lock file, licence, data and code statement), F8 and S15 from the dashboard data; task-receipts; task-reviewfu (b), (f) | each checklist item's registered check runs and is recorded with its SHA | (b), (f) |
| 11D | Theory scope (stage 2 gaps) | task-ephaptic, T-94, task-source-scope, task-hinv, task-dmap, task-n2-plant, task-repl-tfne, task-mixfam | each row's test or reviewed text | S06 (ephaptic claims) |
| 11E | Model fidelity, speed, benchmark claims | task-m1siegert, task-m1prof, T-F5-tune, T-90 (P-056), task-reviewfu (e) | each row's receipt or test | T-90 inputs |
| 11F | GPU acceptance | task-gpunondet, then task-b2gpu | the 116 GPU failures classified; GPU receipts pinned | O-GPU (4), the live-check bound |
| 11G | Submission | stages 13-15; C10-C12; T-AI-DOC (O-AIDOC); T-C1, T-D3, T-R28, T-R49-FIX visual half; T-FIG05 (O-FIG05) and T-MAC (Mac); T-MATCH (Python 3.11); T-32 (no figure without an amendment) | C1-C12 = 100; Hamm authorizes submission | yes, throughout |
| 11H | Not jaxfne's | CS-3 to CS-9, EX-9 to EX-31 except EX-29 (24 todo rows) and O-1 to O-9 (7 of 12 open rows): Crazy Sailor and Plasticity Boat, whose files moved to jomission `_temp_plasticity_boat` (2026-11-19); T-11 (jnwb) and T-RG (komposer), moved by ruling 2026-11-25 | the rows live in the owning repo's stacks and are deleted here | yes: O-0511 (c) |
| 11O | Owner queue and standing rows | OCMA round 4; T-72 with EX-29 (NeuroAI 2027, deadline lapsed); T-25; T-54; P-052; P-053 and P-055 (PCL event exactness) with the P-053 follow-up; the `experiment_a` re-record trigger; standing T-8, T-10b, T-42, T-49 | each has Hamm's ruling or its trigger fires | yes |

### Goal stack, proposed edits (O-0511 b; the stack is Hamm's)

- G-0 stays the focus; its check stays C1-C12 = 100. Its text says "at most 80 references"; the paper plan says
  no cap (Hamm 2026-10-28, `programme/design/plans/arxiv_paper_plan.md:4`): one of the two is stale.
- G-1: "script not yet ported" is stale; `release_body.py --tag v0.5.10 --check` passed at Gate 3 (its row above; the release receipt records the command without `--check`). Reword the
  "Held by" line to that command for the next tag.
- G-2: its check reads PASS in the paper plan's replication inventory (CAMINOS P6 PASS, registry "mixed",
  `arxiv_paper_plan.md:350`); not re-run at this SHA.
- G-3: the fixture work moved to jnwb (T-11, 2026-11-25). Retire it here or point its check at jnwb.
- G-4: "published on dev push" no longer holds; `dashboard.yml` publishes on a `main` push (Hamm 2026-11-28).
- New for 0.5.11, with a check that can fail: "be able to reuse one jit Model across any two calls and get a
  fresh Model's result", held by a test that walks every field of `Simulation` and `RuntimeConfig` (a field with
  no case fails); "be able to add a release's records without a budget ruling", held by tracked files at most
  `budget_files` - 160 (the GPU half of B2 alone is 132 receipts).
- New for the submission release: "be able to show the core claim on the `jaxfne.tfne` route", held by two
  replication lanes run through `jaxfne.tfne` with parity to the public API and a planted illegal mutation
  refused (task-repl-tfne), and by 0 SUPPORTED ledger rows without a reproduced-at SHA (task-reviewfu (b), (f)).

### `artifacts/` survey (match-consolidation, survey mode; no edit made)

Baseline at fe3540e0: 2987 tracked files, 84.9 MB; `artifacts/` 1610 files (54%), 59.8 MB (70%);
`budget_files` 2988. 265 records are pinned in `scripts/record_hashes.json`, 258 of them here.

| # | Class | Measured | Cut | Saving | Guard and risk |
|---|---|---|---|---|---|
| 1 | Atlas view pages, bundles AT-01 to AT-10 (generated 2026-09-25 by `scripts/generate_atlas_figures.py`) | 281 files, 10.7 MB, 0 pinned; no file named by path outside the folder | drop the 240 HTML pages (10.6 MB); keep each `atlas_run.json` and arm `manifest.json` (it lists each panel with its byte count and one short digest, no per-page hash; its page names then point at the tag), add one pinned sha256 list of the dropped pages, point to tag v0.5.10 | 239 files, about 10.6 MB | fact "Atlas manuscript, write-once": Hamm. First cut. Planted defects: each listed hash equals `git show v0.5.10:<path>`; one altered hash fails the verifier; one altered byte of the list fails `check_record_integrity.py --check`; then tree size, tree degree and the claim-ledger tests |
| 2 | Atlas view pages, v0.5.10 AT-10-N20 | 24 HTML, 13.8 MB, in a bundle of 30 files; CL-22 and CL-26 cite `atlas_run.json`, not the pages | same cut, with the three `lfp.html` entries removed from `scripts/tree_size_allowlist.json` in the same commit (else `stale-allowlist-entry`) | 24 files, 13.8 MB | current paper evidence (F2): Hamm. It reverses O-66 (Hamm 2026-10-25, `release/budget_amendment_2026-10-23.md:79`: the three AT-10-N20 `lfp.html` stay); the `lfp.html` time-axis audit item (held for Hamm since 2026-11-21) is settled first |
| 3 | `programme/receipts/` series (0.4.23, 0.4.24, tfne, engine 0.5.3-0.5.4, investigations) | 74 files, 0.24 MB, 0 pinned. A reader survey and a name search (2026-12-01) found 24 named by a tracked file outside the folder (basename search at 5ebcbe8c): 13 only by files under `artifacts/archive/`, 10 by another document, 1 by `release/current_release_authorities.json`. The survey had found 14 of the 24; the cut's own name search caught the other 10 | done 2026-12-01: the 46 unnamed receipts of `v0_4_23`, `v0_4_24` and `engine_053_054` are in one pinned batch file per series (each member's text, sha256 and path); the series `tfne` and `investigations` stay whole | 43 files; 3 tree-degree exemptions retired | ruled 2026-12-01; each series folder still exists for `test_artifacts_root_layout.py` |
| 4 | B2/B3 receipts, one JSON per cell | 159 files, 0.9 MB; the GPU half adds 132 | none as a live format: the signed prereg says "receipt JSON per cell, hash-pinned in a manifest" (`runs/benchmark/prereg/PREREG_B1_0510.md:71`) and `b1_harness.py` resumes, checks and validates per file. A one-file archive is possible only after task-b2gpu, with an amendment | - | the 132 GPU receipts need room in the budget (goal above) |
| 5 | E2 replicate files tracked twice (E2b `v2_runs`, E2d `runs`) | 24 redundant files, 0.28 MB, both copies pinned | none proposed | - | pinned preregistered records cite their own paths |
| 6 | Old-paper figure renders `figures/publication/final/` | 29 files, 7.2 MB, each cited by a publication receipt | none before the C2 refreeze | - | fact "Figure 1-7 snapshot stays untouched" |
| 7 | Reader survey 2026-12-01 of the five further classes (exact counts; "no reader" = none outside the class by path, basename, folder glob or registry): `etudes/bundles/` 54 files, 24 with no reader, 22 read, written or registered (20 of the unread are in `hdp_balance/`, a preregistered stage record); `runs/perf/` 39, 27 with no reader (21 in `matrices_055/`), 8 read or registered; `publication/polish/` 22, all written by `run_polish.py`, 7 read by `build_manuscript.py`; the 2 `.gz` files in `etudes/papers/pcl/port/`, both read by a test there; `viewers/` 7 HTML, 5 with no reader or writer | 124 files, 5.7 MB, 0 pinned | none ruled. Candidates for a ruling: the 21 `matrices_055` cells and the 5 unread viewer pages (26 files); `hdp_balance` is Hamm's as a preregistered record | 56 files have no reader; 26 are proposed | task-filebudget; the survey's limits: 121 code files with generic-name hits were not opened, notebooks were scanned for named hits only |

Cuts 1-3 together: 306 files (239 + 24 + 43; 10% of the 2987) and 24.6 MB (29%). Cuts 1 and 3 are done (2026-12-01): the tree is 2706 files, 74.4 MB. Cut 2 waits on its preconditions. The class 7 counts are upper bounds: the same survey missed 10 readers in class 3. Not candidates: `legacy/` and `archive/`
(pinned), `tutorials/` (docs and tests read them), `protocol_*` (package runtime paths), open replication lanes.
The root layout stays: 16 of the extra root folders are addressed by frozen records or the package, so a move
costs more than it returns. Each accepted cut runs as one class with its coverage map and a gate between classes.

## Proposed OCMA / quality continuation through 0.5.15 (refreshed 2026-12-01)

Planning note: `artifacts/programme/design/plans/ocma/ocma_jaxfne_0.5.10-0.5.15.md` (synchronized `2026-12-01` with `## Later releases` above). Its `0.5.12–0.5.15` milestones are proposed pre-0.6.0 development milestones, not approved release gates, and remain subject to Hamm's release-sequence authority. This release plan's historical `0.5.9`/`0.5.10` checklists, `0.5.11` `O-0511` rulings, and `0.6.0` post-review acceptance authority remain unchanged. OCMA agreement is evidence-classification consistency, not biological or numerical validation. Release-sequence changes require Hamm's decision.
