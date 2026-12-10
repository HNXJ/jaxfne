# JaxFNE `v0.5.13` Release Candidate & Owner-Decision Packet (`100/100`)

Status: **PUBLISHED (`v0.5.13`, `100/100` release checklist)** — Stage B (`R8`) executed `2026-12-06` UTC (`RC_SHA = 64531e431037413531bc7a63cb2da4b482c87b4a`, `RC_TREE = 100790a85e92df83d63a1c7f47cfea51564e179c`, tag `v0.5.13` `3ecdf83f`, `main` `688268b6` PR `#141`, PyPI `0.5.13` via `publish.yml #47605799002`, receipt `artifacts/release/v0_5_13_release_receipt.json`). Preserved boundaries: `P-056` `BOUNDED — DEEP_POWER_PRESENT_NO_RHYTHMIC_PEAK`, `67` CPU skips, tested GPU scope only, and `jomission` Herrera simulation hold (`_temp_herrera_transfer_20261205` `4dd1d101`).

---

## 1. Owner Rulings Executed (`2026-12-05`)

| Decision | Ruling | Verified Outcome |
|---|---|---|
| **`A03` / `S08`** | **Option A** (4-class AdEx `VIP` + explicit `L1`) | Added Prönneke et al. (2015) Table 1 `VIP` (`C_pF=52.9, gL_nS=2.47, EL_mV=Vreset_mV=-66.3, VT_mV=-38.2`) to `ADEX_CELL_TYPE_DEFAULTS` preserving `E/PV/SOM` bit-identically. Executed 5-seed `N=4,000` `12 s` Billeh/Hagen `P-056` study (`p056_s08_column_receipt.json`, `v0513/p056_s08_column_study.md`): apical `R_L5 = 5.399 ± 0.521`, `R_L6 = 3.231 ± 0.214`, cellular `VIP->SOM` `R_L6` `p_holm = 0.0418` (`n=5`), `8–25 Hz` prominence (`1.676 / 1.582`) below 99th-percentile shuffle null (`L5 2.322–2.522` / `L6 2.970–3.336`) -> `BOUNDED — DEEP_POWER_PRESENT_NO_RHYTHMIC_PEAK`. |
| **`D02` / `E5-NWB`** | **Option A** (Deprecate `pynwb_compat`) | `write_nwb()` & `read_nwb()` emit `DeprecationWarning` (`0.5.13 -> 0.6.0`, guiding migration to `jaxfne.jnwb_view`), preserving 100% `0.5.x` behavior (`tests/test_pynwb_compat.py` `4 passed`, `jnwb` `12 passed`). |
| **`Herrera`** | **Option A** (Transfer full-scale sweep to `jomission`) | Transferred `N=66,552, 20 s` configuration, dependencies, and `C1–C4` acceptance criteria to `HNXJ/jomission` branch `_temp_herrera_transfer_20261205` (`SHA = ee5f9a785b73d3c4d997ca4dd46cf5cb86c3c577`), `jomission` `12 passed in 23.89 s`. |

---

## 2. Exact-SHA Qualification Receipts (`F01`)

- **`RC_SHA`:** `64531e431037413531bc7a63cb2da4b482c87b4a` (`RC_TREE`: `100790a85e92df83d63a1c7f47cfea51564e179c`). *(Follow-up doc-stamp commit on `dev` updates only `v0_5_13_owner_decision_packet.md`, `state.md`, `open_stack.md`, and `campaign_0513_plan.md`.)*
- **Local clean shared-clone CPU `broad` gate (`scripts/run_test_gate.py broad --no-stamp` on `64531e43`):** **`9,509 passed, 67 skipped, 0 failed`** (`8,971` `pytest_broad` + `538` across all `9` `paper-lanes`: `brunel2000=25, caminos=300, gsdr2026=15, jansenrit1995=19, mejias2016=10, pcl=89, potjans2014=36, qlearning=9, vogels2011=35`).
- **Local `examples` gate (`scripts/run_test_gate.py examples` on `64531e43`):** **`PASS` (`rc=0`)**.
- **Live RTX A4000 CUDA (`XLA_PYTHON_CLIENT_PREALLOCATE=false`):** **`124 passed, 0 skipped, 0 failed`** (`119 passed, 0 skipped` across the 6 `0.5.13` test files `test_pynwb_compat.py`, `test_emitters_adex.py`, `test_adex_vip_and_p056_controls.py`, `test_adex_poisson_target_layers.py`, `test_large_n_construct_gdss.py`, `test_herrera_v1_column_enablers.py` under `JAX_PLATFORMS=cuda` + `5 passed, 0 skipped` on `test_gpu_qualification_g1_g3.py` under `JAX_PLATFORMS=cuda,cpu`), `nvidia-smi` clean (`GPU_CLEAN_NO_JAXFNE_PROCS`).
- **Hosted `CI (Release)` (`release_ci.yml`, Run [`47595404057`](https://github.com/HNXJ/jaxfne/actions/runs/47595404057) on `64531e43`):** **`7/7 PASS`** (`static-docs`, `publication`, `paper-lanes`, `release-test (3.11)`, `release-test (3.15)`, `release-build`, `release-gate`).
- **Packaging (`python -m build`, `twine check`, fresh-venv `.whl` & `.tar.gz` smokes on `64531e43`):**
  - **Authoritative CI `release-dist` (`release_ci.yml` Run `47595404057`, artifact `15966707943`, used by `publish.yml`):**
    - `jaxfne-0.5.13-py3-none-any.whl`: `sha256`: `dfa7d9f9b522569a74b56ff2ab01816571a2d4cce1976e77bfb7c8b972d60006` (`1,129,882` B).
    - `jaxfne-0.5.13.tar.gz`: `sha256`: `f84176818047060a773594482a94498de256d2b0978a38e4dea4d96e1f6125cc` (`38,799,785` B).
  - **Local `dist_0513` build & fresh-venv install smokes:**
    - `jaxfne-0.5.13-py3-none-any.whl`: `twine check PASSED`, `sha256`: `0223fd07a09f843d56921da49b5bc2a5a63bfe1c3856cc91ee93562ba8948054`, fresh-venv smoke `PKG_SMOKE_OK version=0.5.13 vip_C=52.9`.
    - `jaxfne-0.5.13.tar.gz`: `twine check PASSED`, `sha256`: `b3d3cf58bd688fed079bf16c8ac5fb1c3b17fb4b4fe17a9ced55388b2f4c0403`, fresh-venv smoke `PKG_SMOKE_OK version=0.5.13 vip_C=52.9`.
- **Warehouse checksums:** `/mnt/f/warehouse/jaxfne/v0513_campaign/SHA256SUMS.txt` (`sha256sum -c` OK).
- **OCMA Execution Trace:** `/mnt/f/warehouse/jaxfne/v0513_campaign/ocma_0513_execution_trace.json` (`0 -> 15 -> 45 -> 68 -> 100`, `1` owner intervention, `4` failed external dispatches logged).

---

## 3. Stage B (`R8`) Owner-Authorization Template (Owner-Reserved)

```text
Stage B GO for JaxFNE v0.5.13.
Authorized RC_SHA: 64531e431037413531bc7a63cb2da4b482c87b4a
Authorized release tree: 100790a85e92df83d63a1c7f47cfea51564e179c
Proceed with Gate 5: integrate release tree into main, tag v0.5.13 at RC_SHA, create GitHub Release, publish wheel/sdist to PyPI, and run post-publish doc alignment (`PUBLISHED_PYPI_VERSION = "0.5.13"`).
```
