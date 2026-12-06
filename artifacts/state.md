# state

Stamp: jaxfne@dev@ba73db5f (`v0.5.13` **PUBLISHED & CLOSED** `2026-12-06`; release-cycle stopped per Hamm `2026-12-06` — handoff to LANSA/`jomission` `4dd1d101` & `ocma` operational case study) · 2026-12-06
Target milestone: release-cycle stopped (`v0.5.13` published at `64531e43` / PyPI; `v0_5_13_release_receipt.json`; no `0.5.14` campaign without evidenced downstream requirement)

Overwritten each session; git and the gates win over this file. Exact `0.5.13` record: `artifacts/release/v0_5_13_release_receipt.json`.

## Works (with evidence)

- **`v0.5.13` Gate 5 Publication (`2026-12-06` UTC, `RC_SHA = 64531e43`, tree `100790a8`, tag `v0.5.13` `3ecdf83f`, `main` PR `#141` `688268b6`, PyPI `0.5.13` via `publish.yml #47605799002` then disabled):** PyPI SHA-256s verified equal to `release_ci.yml #47595404057` (`7/7 PASS`) `release-dist` artifact `15966707943` (`whl`: `dfa7d9f9...`, `1,129,882` B; `sdist`: `f8417681...`, `38,799,785` B); fresh Python `3.14` venv `pip install jaxfne==0.5.13` + `pip check` + `VIP C_pF=52.9` + `pynwb_compat` `DeprecationWarning` + izhikevich manifest smoke OK (`/mnt/f/warehouse/jaxfne/rc_64531e43/pypi_fresh_venv.log`). `jomission` Herrera transfer reconciled at `_temp_herrera_transfer_20261205` (`4dd1d101`) with simulation hold preserved; `P-056` preserved `BOUNDED — DEEP_POWER_PRESENT_NO_RHYTHMIC_PEAK`.

- **`0.5.13` Block `B-2026-12-05-4/5` (`100/100`, `RC_SHA = 64531e43`, `RC_TREE = 100790a8`, `broad` `9,509 passed / 67 skipped / 0 failed`, `examples` PASS, `release_ci.yml #47595404057` `7/7 PASS`, `twine check` + `.whl`/`.tar.gz` smokes OK):**
  - **`D02` (`+4`):** `jaxfne/pynwb_compat.py` emits `DeprecationWarning` (`0.5.13 -> 0.6.0`, guiding migration to `jaxfne.jnwb_view`), preserving 100% `0.5.x` behavior (`tests/test_pynwb_compat.py` `4 passed`, `jnwb` `12 passed`).
  - **`A03` (`+18`, `p056_s08_column_receipt.json`, `v0513/p056_s08_column_study.md`, `ISSUE_LOG.md`):** Added Prönneke et al. (2015) Table 1 `VIP` defaults to `ADEX_CELL_TYPE_DEFAULTS` (preserving `E/PV/SOM` bit-identically). Executed 5-seed `N=4,000` `12 s` CUDA study (`wall_s = 1840.81 s`, `nvidia-smi` clean): apical `R_L5 = 5.399 ± 0.521`, `R_L6 = 3.231 ± 0.214`, cellular `VIP->SOM` `R_L6` `p_holm = 0.0418` (`n=5`), `8–25 Hz` prominence (`1.676/1.582`) below 99th-percentile shuffle null (`L5 2.322–2.522` / `L6 2.970–3.336`) -> `BOUNDED — DEEP_POWER_PRESENT_NO_RHYTHMIC_PEAK`.
  - **`Herrera: A` (`jomission ee5f9a78`):** Transferred full-scale `N=66,552, 20 s` configuration, dependencies, and `C1–C4` acceptance criteria to `HNXJ/jomission` branch `_temp_herrera_transfer_20261205` (`12 passed in 23.89 s`).
  - **`F01` (`+10`):** Synced `0.5.13` metadata (`sync_release_metadata.py` OK, `references.md` Prönneke row, `install.md` RC label), passed `broad`, `examples`, hosted `release_ci.yml #47595404057` (`7/7 PASS`), and `SHA256SUMS.txt` (`6/6 OK`).
- **`0.5.13` Block `B-2026-12-05-3` (`68/100`, `jaxfne@e6d24bff` source untouched, `Sonnet` + non-writer `research` `ACCEPT`):**
  - **`D03` (`+5`, `b05_full_hi_receipt.json`, `GPU_B05_SUMMARY.md §6`):** Executed all `132 / 132` GPU cells under `Regime HI` (`highest`, deterministic ops off): `132/132` `MEASURED` (`0 TIMEOUT/ERROR`), `155 VALID / 0 INVALID / 0 UNKNOWN` vs `b2_0510/baselines`, `max_rate_diff_vs_D_hz = 0.0`, `median(HI/D) = 0.8357`, `peak_vram = 6,257.61 MiB` (`38.2%` of `16 GiB`), `tree-size` `2,868 <= 2,988`.
  - **`B02` (`+15`, `b02_herrera_scaled_column_receipt.json`, `herrera_b02_enablers_audit.md`, `tests/test_herrera_v1_column_enablers.py`):** 19-pop Herrera (`N=6,656`, `2,386,493` edges, `scale=0.1`) `353` active blocks (`z_max=3.1475`, `0` failed, `0` self-loops), CUDA `warm_exec_s = 3.1261 s` (`14.58x` vs CPU `45.58 s`, `690.0 MiB` VRAM), `pv_silenced_spikes=0`, `L4_Exc > L6_Exc` (`64.57 > 46.52 Hz`), `record_v=False` bitwise spike parity (`-80%` output), finite 1 ms rfft PSD (`10.0 Hz` peak); `4 passed` CPU (`83.48 s`) & live CUDA (`56.00 s`, `GPU_CLEAN_NO_JAXFNE_PROCS`).
  - **`D04` (`+3`, `compat_and_publication_audit.md §3`):** Downstream `jnwb` `12 passed` (`17.44 s`), `jomission` `12 passed` (`26.20 s`), internal symbols `IMPORTS_OK`; `task-pbtransfer` preserved verbatim.
- **`0.5.13` Block `B-2026-12-05-2` (`45/100`, clean-clone broad `8,961 passed / 53 skipped / 0 failed`, live CUDA `24 passed`, `gdss_c01_c02_large_n_receipt.json`, `check_manuscript_claims.py --strict` `34/34` cited, `paper/paper.md` + `paper/paper.bib`, Neon v2 `ACCEPT`):**
  - **`C01` (`+10`) & `C02` (`+10`):** Vectorized `*_arrays` connectivity samplers in `jaxfne/connectivity.py`, vectorized `_delay_steps_from_ms_array` + LUT `_adex_edge_step_split` + compact `int32`/`float32` (`float64` `delay_ms` & `x64=True` `float64` preserved) `static["adex"]` in `jaxfne/_construct_adex.py`. At `N=20,000` (`7,038,000` edges): `edge_bytes` `-41.67%` (`337.8 -> 197.1 MB`), `construct_s` `17.36 -> 8.57 s` (CPU) / `17.86 -> 9.45 s` (CUDA), CUDA `warm_exec_s` `3.25 -> 1.12 s`, `gpu_mem` `1,407 -> 432 MiB`; at `N=66,552` (`23,419,727` edges, CUDA): quiescent `2.95 s` and driven (`238,715` spikes, `71.7 Hz`) `3.81 s` at `1,204 MiB` GPU memory (`4,209 MiB` RSS; CPU `N=66,552` `TIMEOUT_90S` preserved).
  - **`A02` (`+4`):** Added optional `target_layers` on AdEx `Simulation(poisson_drive=...)` (single dict + multi-entry list + `XSource` round-trip in `_construct_adex.py`, `inputs.py`, `_model_simulate.py`) using shared `_filter_positions_by_area_layers` and preserving `_construct_adex` signatures (`tests/test_adex_poisson_target_layers.py`, `24 passed` CUDA).
  - **`E02` (`+6`):** Mapped all `13` uncited ledger IDs (`CL-22..CL-34`) in `artifacts/programme/paper/publication/manuscript/{methods,discussion,supplement}.md` (`check_manuscript_claims.py --strict`: `34/34` cited, `0` uncited, `0` orphans; `record-integrity` `293/293`), and drafted `paper/paper.md` + `paper/paper.bib` (`Tahvili2026` verified against `PMC13286281`).
- **`0.5.13` Block `B-2026-12-05-1` (`15/100`, `7a3c4366`, `large_n_herrera_feasibility_a03e2e8b.json`, `jnwb` `12` passed, `CONTRIBUTING.md` + `memory.md` GPU lesson added):**
  - **`B01` (`+5`):** Profiled `N=1k..66.5k` CPU/CUDA (`90 s` timeout, `nvidia-smi` reclamation verified): `adex_edge_list` runs cleanly up to `N=20k` (`7.038M` edges, `3.25 s` CUDA warm exec, `1,407 MiB` = `1.37 GiB` VRAM), while `construct_s` (`17.86 s`, `5.5x` warm exec) + `int64`/`float64` arrays hit `TIMEOUT_90S` at `N=66,552` (`[inferred]` `~57–60 s` construct + compile/exec); `izhi_connections_nonsparse` appends `connections()` onto dense all-to-all `W` (`_construct_core.py:1032`, `1,031,197` edges at `N=1k`, `1.98 GiB` RSS at `N=4k`) and hits `13.8x` slower CUDA scatter execution (`25.91 s` vs `1.87 s` CPU at `N=1k`, `TIMEOUT_90S` at `N>=4k` CUDA).
  - **`A01` (`+3`):** Documented `Htr3a`/`VIP`/`L1` (`50–169 um`) & `target_layers` `poisson_drive` options for revised `S08` (`v0513/p056_s08_anatomy_reconsideration.md`).
  - **`D01` (`+3`) & `E01` (`+4`):** Confirmed `0` `pynwb_compat` callers in `jnwb` (`ad611ea3`, `12 passed`) and `jomission` (`228936e3`); verified `3,935` public commits, `13` uncited ledger IDs (`CL-22..CL-34`), JOSS criteria mapping, and added minimal `CONTRIBUTING.md` (`v0513/compat_and_publication_audit.md`).
- **`v0.5.12` Gate 5 Publication (`2026-12-05`, `RC_SHA = 9acdebe6`, tree `ab15703a`, tag `v0.5.12` `1ba1ba41`, `main` PR `#140` `c818896c`, PyPI `0.5.12` via `publish.yml` `#47495478891` then disabled):** PyPI SHA-256s verified equal to `release_ci.yml` `#47485007670` (`7/7 PASS`) `release-dist` (`whl`: `6ecb5938...`, `1,126,845` B; `sdist`: `2426767b...`, `38,758,418` B); fresh Python `3.14.4` venv `pip install jaxfne==0.5.12` + `pip check` + izhikevich manifest smoke OK (`/mnt/f/warehouse/jaxfne/rc_9acdebe6/pypi_fresh_venv.log`). Owner rulings: `E5-NWB` preserve `pynwb_compat.py` (deprecation -> `0.5.13`); `G4-REC` accept `132 D + 26 HF + 3 HI` as revised `B05` scope reduction; `S2`/`P-056` deferred to `0.5.13` without ratifying `S08` table; PR `#139` preserved separately.
- **`H01–H04` RC Closeout (`2026-12-05`, `RC_SHA = 9acdebe6a605addcf45f35efb45e26f8697b01a6`, tree `ab15703ab10520ddfaf046bab67afb3fccba329e`, hosted `release_ci.yml` `#47485007670` `7/7 PASS`, `broad` `9,475` on `2223866c` + `caminos` `300` on `9acdebe6`, `examples` PASS, `wheel`/`sdist` smokes `0.5.12` OK, GPU `20` passed, Neon/Cursor/`research` `ACCEPT`):** **`99/100`** (`H01=4, H02=2, H03=2, H04=2 -> H: 10/10`; `D04=1` `S2`-gated).
- **Block `B-2026-12-03-9` (`89/100` verified, `CODE_SHA = 963d84fd`, Sonnet + Neon + `research` `ACCEPT`, `broad` `9,474` passed / `67` skipped / `0` failed in shared clone, live GPU `HF` `39` passed + `93` passed):**
  - **`D03` (`+2 -> D: 9/10`, `p052_surrogate_heldout_receipt.json`):** Executed `N=100` E/PV (`n=10` seeds) held-out training across `T in {250, 500, 1000}` (`D`, `Regime HI` `highest`, CPU `f64` spotcheck): `T<=500` beats `hard_spike` (`p=0.001953`, `p_adj=0.0293`) & `shuffled_null`; `T=1000` fails (`gmax<=3.0674`). Logged `BOUNDED — HORIZON_LIMITED` in `ISSUE_LOG.md`.
  - **`A06` (`+2 -> A: 18/20`, `t94_r20_r21_ephaptic_receipt.json`):** LIF R20 `endog` spike corr `+0.1689` vs `<=+0.0304` controls; LIF R21 `B_near=0.925` (`p=1.95e-8`) vs `C_far=0.375`, `exog=0.550`, `alpha0=0.500`, `shuffle=0.514`; Izhikevich subthreshold null logged (`ephaptic_unified_contract.md §5`, `test_hdp_rules_ephaptic.py`).
  - **`A07` (`+2 -> A: 20/20`, `t_r28_fidelity_receipt.json`):** Jitter `N=240`, 2D/3D Euler rotation (`test_geometry_radius_rotation.py`), `geometry="laminar"` + Jaxley + paired Brian2 (`34.0/42.0 Hz`) vs JaxFNE (`32.0/40.0 Hz`, `rel_diff 5.88%/4.76%`).
  - **`E03`/`E05` (`+3 -> E: 10/10`):** `_runtime_config.py` alias conflict refusal, `_construct_core.py` `runtime=None` / `seed=0` / `dtype_primary=None` fixes (`test_runtime_config_consistency_e03.py`), `solvers.py` error pointer, `pynwb_compat.py` preserved & audited (`§6.1`).
  - **`F02–F05` (`+8 -> F: 10/10`) & `G03` (`+1 -> G: 10/10`):** `core.md`, `runtime.md`, `emitters.md`, `solvers.md`, `tutorials/index.md`, `faq.md`, `test_api_docs_parity_f02.py`, `mkdocs --strict` (`2.97s`), `351` hygiene/parity tests; `test_emitters_hh.py` CPU profile (`5.77s`), neutral Étude #4/#7 retained.
- **Prior `B-2026-12-03-8` (`71/100`, `0a2f0438`):** `B05` (`132` GPU cells), `C04`, `G03`, `E01`/`E02`/`E04`, `F01`; **`B-2026-12-03-7` (`53/100`):** `B03`/`B04`/`C03`/`G04`; **`B-2026-12-03-6` (`44/100`):** `A01–A05`; `v0.5.11` `b6af88d5` (`main` `f76c9e00`).

## Latest block receipt

- **`v0.5.13` Gate 5 Publication (`2026-12-06` UTC, `RC_SHA = 64531e43` / PyPI `0.5.13` / `main` `688268b6` PR `#141`, `release_ci.yml #47595404057 7/7 PASS`, `publish.yml #47605799002`, `v0_5_13_release_receipt.json`):** Published; `100/100` checklist complete (`P-056` `BOUNDED — DEEP_POWER_PRESENT_NO_RHYTHMIC_PEAK`, `67` CPU skips, tested GPU scope, Herrera reconciled to `jomission` `_temp_herrera_transfer_20261205` `4dd1d101` with simulation hold preserved).
- **`0.5.13` Block `B-2026-12-05-4/5` (`2026-12-05`, `RC_SHA = 64531e43`, `broad` `9,509 passed / 0 failed`, `release_ci.yml #47595404057` `7/7 PASS`, `v0_5_13_owner_decision_packet.md`):** `D02` (`+4`), `A03` (`+18`), `Herrera: A`, `F01` (`+10`); **`100/100` RC QUALIFIED**.
- **`0.5.13` Block `B-2026-12-05-3` (`2026-12-05`, `132/132` `Regime HI`, `b02_herrera_scaled_column_receipt.json`, `4 passed` CPU+CUDA, `jnwb` `12` + `jomission` `12`, `Sonnet` + `research` `ACCEPT`):** `D03` (`+5`), `B02` (`+15`), `D04` (`+3`); **`68/100`**.
- **`0.5.13` Block `B-2026-12-05-2` (`2026-12-05`, `8,961 passed / 0 failed`, live CUDA `24 passed`, `gdss_c01_c02_large_n_receipt.json`, Neon v2 `ACCEPT`):** `C01` (`+10`), `C02` (`+10`), `A02` (`+4`), `E02` (`+6`); **`45/100`**.
- **`0.5.13` Block `B-2026-12-05-1` (`2026-12-05`, `7a3c4366`, `large_n_herrera_feasibility_a03e2e8b.json`, `jnwb` `12` passed, `CONTRIBUTING.md` added):** `A01` (`+3`), `B01` (`+5`), `D01` (`+3`), `E01` (`+4`); **`15/100`**.
- **`v0.5.12` Gate 5 Publication (`2026-12-05`, `9acdebe6` / PyPI `0.5.12` / `main` `c818896c`, `release_ci.yml #47485007670 7/7 PASS`, `publish.yml #47495478891`, `v0_5_12_release_receipt.json`):** Published; `0.5.12` scientific campaign `99/100` (`D04=1` `S2`/`P-056` deferred to `0.5.13`).

## Broken or in flight

- **PR `#139`:** Merged into `dev` at `b78af18b` (`2026-12-05`); remote branch `_temp_joss_fast_track_20261204` (`3c0d2817`) remains on `origin`.
- **Deferred / remaining post-`0.5.13`:** `task-pbtransfer` (`11H`, `HNXJ/jomission` `HEAD=6aab7f4e`, `dev=6daf52fe`, unmerged -> `24 CS/EX` + `O-1..O-9` preserved verbatim); `Cut 2`, `(b),(f)`, `11C`, `11G`, `T-FIG05`/`T-MAC` (`vmac`).

## Open decisions for the owner

Queue: `open_stack.md` (`O-FIG05`, `O-1..O-4, O-6, O-8, O-9`).

## Next

1. **Release-cycle stopped (`2026-12-06`):** `v0.5.13` closed; initiate further JaxFNE development only on an evidenced scientific/engineering requirement (handoff to LANSA/`jomission` & `ocma`).
2. Code pushes to `dev`: `python scripts/run_test_gate.py broad` in `git clone --shared` (CPU) + outside review. No tag, `main`, or PyPI without Hamm's exact-SHA go.

## Generated files and their checks

| File | Generator | Check |
|---|---|---|
| `dashboard/notebooks/*.html`, `index.json` | `scripts/export_dashboard_notebook.py` | `tests/test_export_dashboard_notebook.py` |
| `dashboard/data/replications.json` | `scripts/build_dashboard_data.py` | `--check` (`Dashboard`) |
| `dashboard/figures/*.png`, `manifest.json` | `scripts/build_dashboard_figures.py` | `--check` (`Dashboard`) |
| `docs/start/replications.md` | `scripts/generate_replications_page.py` | `--check` (`Dashboard`) |
| `docs/_static/atlas*/**.html` (untracked) | `scripts/build_docs_assets.py --build` | `--check`, `tests/test_build_docs_assets.py` |
| `docs/start/gallery.md` | `scripts/generate_gallery.py` | `--check`, `tests/test_generate_gallery.py` |
| `docs/reference/errors.md` | `scripts/generate_errors_index.py` | `--check`, `tests/test_generate_errors_index.py` |
| `artifacts/assurance/api_contracts/public_surface_contract_v0413.json` | `scripts/generate_public_surface_contract.py` | `tests/test_public_surface_contract_v0413.py` |

## Environment

- vlix (`/mnt/e/repos/jaxfne`): `~/.venvs/jaxfne` (Py 3.14.4, jax 0.10.2 GPU), `~/.venvs/py315`, `~/.venvs/b3`. Suites: `JAX_PLATFORMS=cpu`, `TMPDIR` off `/tmp`. Remote `git@github.com:HNXJ/jaxfne.git`: `dev`, `gh-pages`, `main`, plus merged PR `#139` branch `_temp_joss_fast_track_20261204`.
