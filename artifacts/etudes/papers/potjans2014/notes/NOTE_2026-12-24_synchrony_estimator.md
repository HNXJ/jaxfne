# Note 2026-12-24: the SYN row measured the wrong statistic

Status: correction of reading. The signed verdict (`off`, `RESULT_P3.md`, `run/p3_v2_score.json`) is unchanged.

**What was wrong.** `prereg/P3_v2_signed.md` line 46 asks for the Fano factor of the summed spike count of
100 cells per population (3 ms bins, 5 s). The run called the library `fano_factor`, which averages
per-neuron Fano factors. That value sits near 1 whether or not cells fire together. A synthetic check
(`test_syn_row_uses_summed_count_of_100_cells`) gives 0.974 for 100 cells in lockstep and 0.982 for 100
independent cells at the same rate, with the old statistic. The old row (`SYN_fano_3ms`, all 0.97-1.00) is
therefore not a synchrony measure. The line in `RESULT_P3.md` that reads it as "L5E lowest, L6E highest" and the
same note on panel 6D must not be read as a synchrony result.

**Rescore (post hoc, unsigned).** The five signed rasters (seeds 4-8) were still saved. The estimand the
prereg names, rescored with `rescore_syn_post_hoc.py`, is in
`run/p3_v2_rescore_syn_post_hoc_unsigned_2026-12-24.json`. Each population's rate was checked against the signed
manifest before scoring. Seed means, low to high:

| L6E | L6PV | L4PV | L5PV | L4E | L23PV | L23E | L5E |
|---|---|---|---|---|---|---|---|
| 1.34 | 1.36 | 1.58 | 1.59 | 2.08 | 3.36 | 4.52 | 6.68 |

L5E is highest and L6 lowest, the order the paper reports. This row was reported, never scored, and the
rescore is not a verdict. At this scale (0.1) shared input is stronger than in the full model; the
rescore does not test that.

**New runs.** `p3v2_estimands` now also writes `SYN_popfano_3ms` (the prereg estimand). `SYN_fano_3ms` is
kept unchanged so old receipts reproduce.
