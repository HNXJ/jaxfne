# Paper figures on 0.5.19: what changes

HN ruled on 2026-12-25 that `paper/source_to_field` moves to the latest release, with a list of what changes
([VERDICT_SCALE.md](VERDICT_SCALE.md)). This is that list. It is partial: only panels that call `jaxfne` when the figure is
built were run. This comparison did not edit the paper.

Method: the same scripts in clean clones of the tags `v0.5.15` and `v0.5.19`, and at `v0.5.18` for Fig. 10C and Example 5
only, on one CPU, jax 0.10.2. A second agent checked the results and repeated most of the runs. It did not repeat
Fig. 2B, Fig. 9B, the CPU inputs of Fig. S17 or the Poisson gradient of Example 5.

Figure numbers here follow the file names: `fig10.pdf` is Figure 11 in the compiled `main.pdf`.

## Changes

| Item | 0.5.15 | 0.5.18 and 0.5.19 |
|---|---|---|
| Fig. 10C and Example 5, loss of `Model.tune()` over 12 steps | 198.05 to 114.75 | 0.2466 to 0.2425, lowest 0.2414 at step 4 |

Cause: commit `c8d5ee01` changed `_evaluate_soft_rate_targets`. With the old function put back into 0.5.19, all 12 old
losses return. On `dev`, commit `14ddd241` already rebuilt the figure with 0.5.18 and corrected the text and caption in
`main.tex`, and 0.5.19 gives the same numbers. The tag `v0.5.19` still holds the old figure and text.

Figs. 10 and S19 were rebuilt with 0.5.19 on 2026-12-25. Since 2026-12-27 `main.tex` and
`supplement.tex` name 0.5.19 as the release; the stored data are older (see the check below).

## Corrected statements (HN, 2026-12-25)

These were wrong or unclear on 0.5.15 and 0.5.19 alike; no solver result changed.

| Place | Before | Now |
|---|---|---|
| Fig. 10A, 10D and main text | at most 9.21e-7 over all faces, while the 10D bar showed 3.6e-6 | 9.21e-7 over 39 of 40 faces; the derivative at face 0 is zero, so a relative error has no meaning there. The bar follows the same rule |
| Fig. 10B | maximum 3.39e-7 | 2.73e-7, recomputed; the reason for the old number is unknown |
| Fig. S19 | below 2e-7 at all grid indices | below 2e-7 at 20 of the 21 sampled indices; the derivative at index 20 is zero |

`verify_manuscript_parity.py` now compares these numbers, counts and left-out points with a fresh run.

## No change between 0.5.15 and 0.5.19

Examples 1, 2, 3, 4 and 6; the Poisson gradient norm of Example 5 (38.30); Figs. 2B, 9B, 9C, S14B, S15 and S16B. Example 4
prints no value, so only its outputs were compared.

## Check of the stored data on 0.5.19 (2026-12-27)

On another machine: CPU only (Xeon, 2.8 GHz), jax 0.11.2, clean clones of the two tags. No stored file was replaced.

| Item | Result |
|---|---|
| R01-R13, `run_foundational_suite.py` | 13 of 13 confirmed on 0.5.19. Between 0.5.15 and 0.5.19 every stored array is bit-identical |
| R01-R13 against the stored traces (recorded on a GPU) | Bit-identical: R07, R09. R04: the FS and LTS voltage traces drift apart in spike timing with the same spike counts (34 and 24), and network rates differ by up to 3.7 %. R06 differs sample by sample, with regime mean rates within 1.5 %. R01 differs by up to 3.6e-4 of its largest absolute value, the others by 1e-4 or less. The two releases agree, so the cause is the machine or the jax version |
| `flagship_closed_loop.py`, one seed | every number within 0.1 % except wall time and the size of the AD-against-FD error (at most 1.8e-8; stored 2.9e-8) |
| Five-seed inverse study (seeds 42-46, Figs. 12E-F and S20A, the inverse summary table and its text), rerun 2026-12-29 | The result file agrees with the stored one to 2.1e-4 relative at worst (smallest Protocol 1 error of `g_c`, 0.0026 %) and to 1.9e-5 elsewhere, wall time aside; no number printed in the paper changes. Two runs on 0.5.19, one on 0.5.15 and one on `dev` at `d2bdc0ad` give identical numbers. The stored file stays |
| `worked_examples.py` with `jaxfne[opt]==0.5.19` from PyPI | 6 of 6 pass |
| Rebuilt figures against the committed ones | 32 of 35 compared as images at 110 dpi. Left out: Fig. S17 (needs a GPU), `fig13_multiscale_propofol` and `fig_5model_ablation` (propofol, held below). The rounding panels 9B, 9C and S16B move; 9B stays below its 1e-3 mV bound. The rest differ by line smoothing only, apart from the new label of Fig. 11A |

Fig. 11A called its fast bar "JaxFNE 0.5.15"; it now reads "Optimized". Its file names commit `4383937a` (2026-12-09,
package 0.5.13), which still has the slow solvers; the fast ones entered 16 minutes later in `877246a7`, so the run was
probably made on uncommitted code. 0.5.14 is the first release with them.

Package version when the stored files were last written: `scorecard.json` 0.5.13; the R01-R13 traces, both benchmark files, both
HH-tree files, `flagship_closed_loop.json` and the phase B, multiseed and Brunel files 0.5.14 (`77afe849`); the propofol files 0.5.15. The benchmark files of the HH trees and of phase B name no commit themselves.

`main.tex` said that a computed potential is never fed back. In 0.5.19 AdEx networks can do so: `source_feedback` applies a
delayed linear operator, which `planar_ephaptic_coupling_matrix` builds. The text now says so, and that the paper does
not use it.

## Not covered

- Fig. S17 compares CPU with GPU. Only its CPU inputs were compared in the 2026-12-27 pass; a read-only GPU parity check was run on 2026-12-30 (see below).
- Panels drawn from stored data: Figs. 2C-E, 3B-E, 4B-D, 5A-F, 6B-F, 7B-E, 8B-D, 9A, 9D, 11A-D, 11F, 12B, 12C, 12E, 12F,
  S1-S13, S14A, S16A, S18A and S20, and the typed benchmark tables of the supplement. A new release does not change them
  until their data are recorded again.
- Decided by HN on 2026-12-29: the paper keeps the stored R01-R13 traces, recorded on a GPU.
- Held until HN decides: the derivative comparison of Fig. 12D, and the propofol values with
  `fig_5model_ablation.pdf` (built by `propofol_macaque_multiscale/run_propofol_macaque_suite.py`). No number is given for
  them here.

## Verification on `dev` (2026-12-30)

Read-only checks on `jaxfne 0.5.19` (`jax 0.10.2`), no manuscript PDFs or owner-held figures modified:

| Check | Result |
|---|---|
| `paper/source_to_field/verify_manuscript_parity.py` (CPU) | `VERIFY_MANUSCRIPT_PARITY_OK`: style clean (`figS01..figS20` order valid); 35 referenced PDFs `< 500 KB`; worked examples `ex1 spikes=2`, `ex2 soma_depol=37.58 mV`, `ex3 rate=14.6 Hz`; tuning losses `0.247, 0.242, 0.241` (lowest at step `4`, surrogate `7.6 Hz`, spikes `21.25 Hz`); AD errors `10A 9.21e-07`, `10B 2.73e-07`, `AdEx 4.12e-08`, `S19 1.47e-07`; `pdffonts` `0` Type 3 fonts across 37 PDFs; clean checkout (no `.log` files) |
| Fig. S17 read-only CPU vs GPU parity (`build_supp_figures.py` logic, `JAX_DEFAULT_MATMUL_PRECISION=highest`, `cpu:0` vs `cuda:0`) | Laminar CSD proxy (`project_laminar_sources`, float32, max `|CPU| = 396.56`): max `|GPU - CPU| = 7.25e-05` (max rel `5.20e-05`). Poisson 1D (`experimental_poisson_1d`, float32, max `|CPU| = 0.0500`): max `|GPU - CPU| = 7.45e-09` mV (mean `3.82e-09` mV, max rel `1.49e-07`, inside Panel B's `[5e-11, 1e-7]` axis range) |
| `paper/source_to_field/verify_manuscript_parity.py` (`jaxfne 0.5.20`, `dev@4c19582b`, 2026-12-31, exit 0) | `VERIFY_MANUSCRIPT_PARITY_OK`: style clean (`figS01..figS20` order valid); 35 referenced PDFs `< 500 KB`; worked examples `ex1 spikes=2`, `ex2 soma_depol=37.58 mV`, `ex3 rate=14.6 Hz`; tuning losses `0.247, 0.242, 0.241` (lowest at step `4`, surrogate `7.6 Hz`, spikes `21.25 Hz`); AD errors `10A 9.21e-07`, `10B 2.73e-07`, `AdEx 4.12e-08`, `S19 1.47e-07`; `pdffonts` `0` Type 3 fonts across 37 PDFs; clean checkout (no `.log` files) |

## Check on 0.5.20 (2027-01-01)

The paper still names 0.5.19. Clean clones of the tags `v0.5.19` and `v0.5.20`, CPU only, jax 0.11.2. Nothing here asks for
a change of its numbers or figures.

| Item | Result |
|---|---|
| R01-R13, `run_foundational_suite.py` | 13 of 13 confirmed on 0.5.20. Every stored array is bit-identical to 0.5.19 at the same number of CPU threads; `seg_errs` of R10 changes by about 1e-13 between 1 and 4 threads, in both releases |
| Five-seed inverse study | identical to 0.5.19, wall time aside |
| `worked_examples.py` with `jaxfne[opt]==0.5.20` from PyPI | 6 of 6 pass |
| Figures | the 32 that need no GPU and are not held were rebuilt. At 110 dpi, 31 are pixel-identical to the 0.5.19 rebuild, so they differ from the committed ones only as described above; Fig. 11 matches the committed one, whose label was corrected since |

## Stored benchmark data (2027-01-01)

- **Producers.** `paper/source_to_field/data/` holds seven benchmark files; no script that wrote them is in this repository. The
  session on the GPU host reports that it found the scripts of five there: `run_adex2comp_phase_b_bench.py`
  (`phase_b_gpu.json`, `phase_b_cpu.json`) and `run_adex2comp_phase_b_closure_qual.py` (`phase_b_closure_qual.json`) as originals,
  `_baseline_v0514.py` (`phase2_benchmarks.json`) and `_bench_hh_multi.py` (`phase2_hh_multi.json`) recovered from session
  transcripts. None was rerun, and the link from script to file is inferred from names, paths and transcripts. The producer of
  `baseline_0b5a5556.json` and `baseline_hh_multi.json`, the "before" side of the comparisons with `phase2_benchmarks.json` and
  `phase2_hh_multi.json`, is unknown; it has not been looked for on the GPU host.
- **Waiting for the GPU.** The same session reports that `jansen_rit_1000` and `rate_N32_2000` were timed without `block_until_ready`.
  If the keys mean `simulate_jansen_rit` and `simulate_rate_edge`, as their names say, this does not shorten them: at `0b5a5556`,
  `4383937a`, `877246a7` and `v0.5.14` the first converts its result with `np.asarray`, which waits for the computation, and the
  second is a NumPy loop on the CPU. The uncommitted code of the optimized run (see above) cannot be checked; the commits on both
  sides of it agree. So this is no reason to doubt the 17.65x of the text and Fig. 11A or the 1.45x of the rate network.
- **Repeats.** `phase_b_cpu.json` and `phase_b_gpu.json` store three runs and their median. `phase2_benchmarks.json` and
  `baseline_0b5a5556.json` store a warm median without the number of runs (three in the first, as the same session reports).
  `phase2_hh_multi.json` and `baseline_hh_multi.json` store one warm value per case, `phase_b_closure_qual.json` single measurements.
