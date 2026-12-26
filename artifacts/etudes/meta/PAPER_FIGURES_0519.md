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

Figs. 10 and S19 were rebuilt with 0.5.19 on 2026-12-25. Still to do for the move: `main.tex` names `jaxfne==0.5.15` as the
software release, and the stored data are older.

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

## Not covered

- Fig. S17 compares CPU with GPU. Only its CPU inputs were compared; they are identical.
- Panels drawn from stored data: Figs. 2C-E, 3B-E, 4B-D, 5A-F, 6B-F, 7B-E, 8B-D, 9A, 9D, 11A-D, 11F, 12B, 12C, 12E, 12F,
  S1-S13, S14A, S16A, S18A and S20, and the typed benchmark tables of the supplement. A new release does not change them
  until their data are recorded again.
- Held until HN decides: the derivative comparison of Fig. 12D, the R01-R13 traces, and the propofol values with
  `fig_5model_ablation.pdf` (built by `propofol_macaque_multiscale/run_propofol_macaque_suite.py`). No number is given for
  them here.
