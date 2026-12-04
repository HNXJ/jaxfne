# Class 7 File-Budget Removal Provenance — 2026-12-02

Approved under `O-0511` (`B-2026-12-02-5`, `task-filebudget`).
All `26` removed files (`775,822` bytes) are recoverable verbatim from Git at commit `b22c470bd6f97c955b9759ae26dad90658c533be`:

```bash
git show b22c470bd6f97c955b9759ae26dad90658c533be:<path>
```

## Pre-Removal Checks

- **Internal tracked-file references (`git ls-files` scan across all other tracked files, `2026-12-02`):** `0` references to any of these `26` paths (`matrix_055.json`, `matrix_055_spec.json`, `column_viewer_canonical_1000n.html`, and `pseudogenome_development_viewer.html` kept in place).
- **Record pins (`scripts/record_hashes.json`):** `0` of these `26` paths pinned.
- **External repo grep (`jarness`, `jomission`, `jnwb`):** `0` consumer hits across `matrices_055` and the `5` removed viewer filenames.

## Removed Files (`21` `matrices_055/{quiet,rerun}` + `5` `viewers` = `26`)

| Path | Bytes | SHA-256 |
|---|---:|---|
| `artifacts/runs/perf/matrices_055/quiet/matrix_055_quiet_at10_20area.json` | 2619 | `6f0284e6a0663428ee5daa977f8bd02ebab72a66d3dea47158eabd63c73b4bf5` |
| `artifacts/runs/perf/matrices_055/quiet/matrix_055_quiet_base.json` | 2148 | `cf1be84528c0db3368a0681bc485ac92acb6717b8359e83ce81cc025b2241aed` |
| `artifacts/runs/perf/matrices_055/quiet/matrix_055_quiet_chunk_k4.json` | 2318 | `b3abfb28f8e323f9aa7616e08cdaaac34aa392441890a8e77adc11fc081196cc` |
| `artifacts/runs/perf/matrices_055/quiet/matrix_055_quiet_chunk_ref.json` | 1885 | `ee2ea67a92ec230682af3131e169e8e32fe563851e3b5f42097150b8a8904062` |
| `artifacts/runs/perf/matrices_055/quiet/matrix_055_quiet_field_n2.json` | 1812 | `7cfb4ac8a90e7950dc819a3b72744e3fad61e65d1c82d687f9863b46be85da49` |
| `artifacts/runs/perf/matrices_055/quiet/matrix_055_quiet_n1.json` | 1541 | `e4ebad8427bcfdfff2f34b84b5766502ff0ebe633f8e7b2c5cf38ddf0b50839c` |
| `artifacts/runs/perf/matrices_055/rerun/matrix_055_rerun_at10_20area.json` | 2651 | `85069ac60574f044b7edf3398d558cdb5af830770cf3365693cac429d6f4c171` |
| `artifacts/runs/perf/matrices_055/rerun/matrix_055_rerun_chunk_k4.json` | 2351 | `7aee5fea779f9d74829bb055584db653373528350ae6168ddb81fea7ab52eef2` |
| `artifacts/runs/perf/matrices_055/rerun/matrix_055_rerun_chunk_ref.json` | 1913 | `d1be4310b093246fb594637298e2cd0be7e116778cfbaed271346781acbd41a1` |
| `artifacts/runs/perf/matrices_055/rerun/matrix_055_rerun_dt0025.json` | 1856 | `4aa89c56f3bead652475baa7b592fb9868845a8bc0d4efd890234c85ade5fffd` |
| `artifacts/runs/perf/matrices_055/rerun/matrix_055_rerun_dt05.json` | 1841 | `d3b90464cb66e654b20daf125d5b83c671e46cda487f32e608716da885ef241e` |
| `artifacts/runs/perf/matrices_055/rerun/matrix_055_rerun_field_n1.json` | 1506 | `20a4ee889bb2f01be87b27e3380ca40b27ad8e0fe7694aa47fcbc28daf56d277` |
| `artifacts/runs/perf/matrices_055/rerun/matrix_055_rerun_field_n1000.json` | 1866 | `e7509ac8466ccc1943d56b590fe5719710bc2305e65a98976ab42bf26d95979e` |
| `artifacts/runs/perf/matrices_055/rerun/matrix_055_rerun_field_n2.json` | 1844 | `2553385d4df813f79c9e3543f128b670a9b3c715d0383e2772f29e9ca1b1367f` |
| `artifacts/runs/perf/matrices_055/rerun/matrix_055_rerun_mech_hdp.json` | 2214 | `eb118e7f02c8f8b96af362d33d08c160cb1eeb5eebbfedf716cd21a6d500ca5e` |
| `artifacts/runs/perf/matrices_055/rerun/matrix_055_rerun_n10.json` | 1837 | `25a0b6e48c3663b3f1085c8ce6963e3a4e58d1e276a17a977dc72b8d1fabe370` |
| `artifacts/runs/perf/matrices_055/rerun/matrix_055_rerun_n1000.json` | 1853 | `e8701436a14011fbf9e5bd61515519fcefd45035141e68cd3a30ab58b9bcd1ea` |
| `artifacts/runs/perf/matrices_055/rerun/matrix_055_rerun_n10000.json` | 2350 | `91f4c7bc56a6cf6b84da1f0412c6b7e143dd6fc09921382e0e0d3fd613c936a2` |
| `artifacts/runs/perf/matrices_055/rerun/matrix_055_rerun_rec_full.json` | 1849 | `74424afc9f368293f796043dca8e323b5584ba10f60e330fbd61eefb54481f54` |
| `artifacts/runs/perf/matrices_055/rerun/matrix_055_rerun_rec_off.json` | 1837 | `66821b76b76c5bc618366630cc190b458d0f65b75fee4e4641befbc7ed918791` |
| `artifacts/runs/perf/matrices_055/rerun/matrix_055_rerun_t10x.json` | 1850 | `abfc3c1d5ec60250411f415d0c404e20fc4b2e8a72380d3584d4ed04ac262c82` |
| `artifacts/viewers/column_viewer_H_ownership.html` | 152387 | `0286107c727b6c54928f298a53221b98a7076ead7091dd874349e3adcec4a129` |
| `artifacts/viewers/column_viewer_canonical_1000n_summary.json` | 3579 | `0f54bbec8e290e98996cbbe6bf708c788b6f874da0c1b097414136911a02e205` |
| `artifacts/viewers/column_viewer_multi_V1V4.html` | 555925 | `477f8f86ad01ded6257fd9d2063c9fc8971d6341377a9d2b74b5464f205f60e4` |
| `artifacts/viewers/pseudogenome_development_findings.md` | 14151 | `df1e5fe7470e3a7aee2756813cfcfaff5272f47634a19329abc024e52ac810c9` |
| `artifacts/viewers/pseudogenome_development_summary.json` | 7839 | `6b23b849954a309fd97f86ca7ce6cba149651f629eb07b5b4ada9e1eede61090` |
