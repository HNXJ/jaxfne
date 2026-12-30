# Rulings (HN, 2026-12-25)

HN answered these one at a time. No score, class or receipt is changed by this file; each ruling takes effect when
the change named in its row lands. The rows for Mejias, Mazzoni, Lee and Wacongne were not independently
reviewed; HN read them and let them stand as written.

## Verdict scale

HN's words:

> if a paper is open source and open access, it should never fail by definition, instead could worst case pass with recovery, explained with what minimal or considerable adjustment it passed. that said, it is a logical approach to appreciate open science as openness considers transparent feedback on issues that might have been missed

| State | Meaning |
|---|---|
| pass | the criteria close as written |
| conditional pass | the main lesson holds, with listed conditions |
| recovery pass (minimal or considerable) | an explained adjustment recovers the result, the paper's mechanism is kept, and removing that mechanism breaks the result |
| recovery open | an open paper whose first strict run failed and that has no working recovery yet (HN chose this name) |
| missing | data or settings needed for a run are not available |
| fail | left for panels that are not open: the article is not free, or we found no public code of the panel's model |

A panel counts as open when the article is free to read and the code of the model behind that panel is public; a
public script that draws the panel is not needed (HN, 2026-12-25, three answers). Effect: GSDR 2026 6E-6G, Potjans
2014 6C and Soplata 2017 Fig. 5 read "recovery open". CAMINOS 2B, 2C, 3B, 3F (spiking network) and Destexhe 2009 2, 3,
4 (thalamic networks) read "fail" until code of those models is found. The CAMINOS notebook runs Fig. 1D only, but it
holds the mean-field model of 4B, 5A and 5B, so those stay open; Destexhe 1D and 6B use cell types of the public code.

The first strict result stays readable beside the state. A panel becomes a recovery pass only after the recovery works.

## Papers and panels

| Item | Ruling |
|---|---|
| Mejias 2016, P3 v2 | signed for the two-area model only, after the runs. The 30-area model stays not run. Known weak point: gamma effect -0.0443 at seed 101 |
| Mazzoni 2015, P3 v2 | signed after the runs as a check of our method, not as a replication |
| Lee 2025, P3 v2 | signed after the runs for the toy version only, with about 45 % of the input unexplained as a condition |
| CAMINOS 4B, 5A, 5B | the printed formula sets the strict verdict; the result with the authors' code form stands beside it and may carry a conditional lesson pass. Conditions to name: the code-form passes are post hoc on unsigned criteria, 5A left is partial in both forms, and the spiking raster of 5B top is not run. Panel 1D gets a similar note. Recovery run (`caminos/mf45/recovery_tvcode/RESULT_recovery_tvcode.md`) passed independent method review (`METHOD_REVIEW_recovery_tvcode.md`, 2026-12-30, `VERDICT: ACCEPT WITH CAVEATS`): `4B bottom`, `5A right`, `5B bottom left`, and `5B bottom right` read `recovery pass (considerable)` beside strict `fail` with all 6 mechanism-removal controls breaking and the dimensional-inconsistency caveat visible; `5A left` stays `partial` and `5B top` stays `recovery open` |
| Destexhe 2009, Figs. 1-4 | primary (text) readings: 1A, 1B, 1C, 1E, 1F partial; first run of 1D, 2, 3, 4 failed. The ISI-ratio limit of 1D stays 1.2 (value 1.19; the spike count is also off, 29 against 10, and D1, D2, D3 and H1 fail). The paper is open (arXiv:0809.0654, code on ModelDB 126466), so by the scale above 1D reads "recovery open"; 2, 3 and 4 read "fail", because that code has no thalamic cells. Not part of the ruling: in one preregistered sensitivity run, `counts` wiring with a 30 nS kick, both 3 and 4 are partial (5 of 5 and 13 of 15 networks stay active, 0 of 5 and 3 of 15 meet the criteria). HN has not ruled on that reading; the "fail" above stands and the partial result is shown beside it |
| GSDR 2026, Fig. 2 | HN: "score with best guess, rescale or adjust to recover ; conditional pass with recovery". The recovery run (`gsdr2026/fig2/recovery/RESULT_recovery.md`) passed independent method review (`METHOD_REVIEW_fig2.md`, 2026-12-30, `VERDICT: ACCEPT WITH CAVEATS`): 2A and 2B read `recovery pass (considerable)` beside strict `fail` with caveats (SGD step 0.01 vs 0.05 reaching 0.90/30, `K_nodesel=0.93` with `checkpoint_n=5` still active, shifted-minimum reach 0.233/0.167, seed 101 `K_nostoch=9.63e-4`, `lambda_schedule="constant"`, `optax.sgd` inner step); 2C stays `recovery open` |
| Izhikevich 2003, 3 v1(t) | partial, confirmed after the evidence was put to HN again correctly. The evidence: spike count of cell 1 only, 5 of 5 seeds, 7 to 10 spikes against 10 in the figure; voltage shape not scorable |
| Izhikevich 2003, Fig. 1 | option A: the three panels stay, the model trace alone is scored, criteria before the run. Recovery run for `1 FS` (`izhikevich2003/fig1/recovery/RESULT_fig1_fs_recovery.md`, skipping first 3 onset ISIs with exact same parameters) passed independent method review (`METHOD_REVIEW_fig1_fs_recovery.md`, 2026-12-30, `VERDICT: ACCEPT WITH CAVEATS`): `1 FS` reads `recovery pass (minimal)` beside strict `fail` with Option A caveats |
| Brunel 2000, Fig. 8 | reproduced (conditional); 8A, 8B pass, 8C, 8D partial |
| Wacongne 2012, P6-API-FS | the pass stays, on the condition of the 0.1 ms step (27 against 26 spikes), with the fail under the signed rule (23 against 18 at 0.5 ms) shown beside it |
| hh-at01 | moves to a "method checks" group, outside the replication score |
| qlearning | moves to `HNXJ/jaxfne-research` as a study of its own, outside the replication score |

## Library and project

| Item | Ruling |
|---|---|
| AdEx seed batch | restate the promise: 1e-4 mV away from spikes; identical spikes and a time shift below 1e-4 ms on the upstroke. Existing test limits stay |
| Tests against stored values (jax 0.12) | split: exact on the CPU type and jax version that recorded them; elsewhere exact spikes and a limit from measured rounding, shown to catch planted errors |
| 0.5.20 | posture `active`; focus on recoveries, the verdict scale and the interactive dashboard |
| Paper `source_to_field` | move to the latest release: rebuild every figure on 0.5.19 and list what changes. The upload stays with HN |
| Hub names | a species or area name is earned by passing written tests against data of that species and area; until then a neutral name |
| task-aaai27-kit | closed: HN says it is done and became the arXiv work |

## Settled without a ruling

- Destexhe 2009 Fig. 6B: reading E3 up to the last spike changes no verdict, so the signed result stands and the panel reads
  "recovery open". Recovery v2 (`destexhe2009/recovery/RESULT_recovery_6b_v2.md`, `gi 67->78 nS`, fresh seeds `30..34`) gives `3/5` alive and `2/5` pass (`< 4/5` bar), so `6B` remains "recovery open".
- Soplata 2017 Fig. 5: matching the authors' deterministic Fig. 5 spindling runscript (`soplata2017/recovery_fig5/RESULT_recovery_fig5.md`, `use_poisson=False, N=50+50, 8000 ms`, first-spindle window `[0..1]` vs `[1..4] s`) passed independent method review (`METHOD_REVIEW_recovery_fig5.md`, 2026-12-30, `VERDICT: ACCEPT WITH CAVEATS`) on `3/3` held-out seeds (`201-203`) with `K_no_iH` and `K_no_gabaa` breaking: `Fig5` reads `recovery pass (minimal)` beside strict `S-FIG5-BASE-NEG: fail`.
- Wave-2 honest non-promotions (2026-12-30, independently reviewed `ACCEPT`): `caminos 5B top` (`mf45/raster_5b/DIAG_5b_raster.md`), `pcl-fig3 3c/3d frequency` (`diag/DIAG_fig3_sf.md`), and `potjans2014 6C` (`notes/DIAG_6c_duration.md`) stay `recovery open`.
