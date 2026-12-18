# zhang2025_spatial_predictive replication (paper lane)

Paper: Zhang Q, Grødem S, Gracias A, Lensjø KK, Fyhn M, Stringer C, Pachitariu M (2025), "Spatial predictive coding in visual cortical neurons", bioRxiv, doi:10.1101/2025.09.17.676794 (preprint, not peer reviewed).

Tier: paper lane. Stage: P1 (source record) with PORT_SPEC and PREREG drafted. Not scored.

Standard: figure-by-figure replica (memory `replication-standard-figure-by-figure`). Replicable result panels: 31, listed in `PREREG.md` §3. Exempt panels: behavior (running, pupil), field-of-view imaging, retinotopy, schematics, all of S1; listed in `SOURCE_P1.md` §6.

| File | Role | Status |
|---|---|---|
| `SOURCE_P1.md` | conditions, timing, sample sizes, reported statistics, unavailable parameters | draft; statistic-to-panel mapping needs owner check |
| `PORT_SPEC.md` | AdEx sheet, four mechanisms + baseline, calcium observation model, routes and gaps | draft; GAP-1 (synaptic depression) and GAP-2 (H state) have no verified route |
| `PREREG.md` | panel metrics, tolerances, held-out seeds, resource bounds, scoring | DRAFT v1 for owner review; not pinned |

Preliminary evidence (not a replication): `scripts/replications/spatial_predictive_zhang2025.py` (LIF sheet, summary metric, four conditions) and its output `artifacts/runs/replications/zhang2025_spatial_predictive/results.json`. Its summary metric is not a figure replica and is not scored. An alpha sweep was run on the same model (ephaptic strength 0 to 0.5), results in the session log.

Blockers before any scored run (see `PREREG.md` §8): panel-to-p-value mapping, tile and null thresholds, exemption confirmation, size and bounds, approval to pin PREREG v1.

Not started: scored execution, the pinned `PREREG_P3.md`, dashboard row, CALIBRATION.md.
