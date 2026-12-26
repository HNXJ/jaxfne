# Note 2026-12-24: which oddball sites took early standards (addendum)

Addendum to `NOTE_2026-12-24_standards_fs_rule_omission.md`, section 1, which names only two study functions and the
P6 runner. The same first-n slice of standards sat in more places.

Now taking `standard_selection` (library default `"early"`, so old receipts reproduce):
- the 10 % probes in `run_diag1_scaling_identifiability` and `run_diag2_physiological_mg_qualification`;
- the 2000-tone oddball in `run_full_1to1_investigation` (the source of the "sMMN 0.551 > 0.484 > 0.374" line in
  `RESULT_P3.md`; its pool is the standards from trial 200 on);
- `run_canonical_single_config_audit`, `run_ablations_study` and `run_lineage_investigation`, which pass the option
  to `run_fig2_fig4_oddball_study` and `run_fig5_alternating_study`.

`run/run_wacongne2012_suite.py` (full suite, `--diagnostics-only`, `--full-1to1`, `--lineages`, `--canonical`) has
`--standard-selection`, default `time_matched`. It writes `<name>_post_hoc_<selection>.json` and an
`atlas_post_hoc_<selection>` folder, marks the output "post hoc, unsigned", and never writes the recorded receipt
names. The pass-through is tested with a stubbed simulator; no new long run was made.

Unchanged and still using the first standards (or a first-n slice of standard onsets): the standard trials of
`run_fig7_omission_study`, `run_fig8_duration_and_irregularity_study` and `run_diag5_generalization`. Every receipt
from any of these made before this note used early standards.

The size of the mismatch depends on the deviant probability. On the 2000-tone schedules (trials from 200 on) the
mean trial index of deviants is about 1073-1106. For early standards it is 305, 441, 819 and 1119 at 5, 10, 20 and
30 % deviants; for time-matched standards about 1105 at 10 % (computed in review, not stored in a receipt). The
comparison across probabilities (sMMN grading) is therefore confounded by learning stage as well as the contrast
within one probability.
