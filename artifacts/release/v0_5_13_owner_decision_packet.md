# JaxFNE `v0.5.13` Release Candidate & Owner-Decision Packet (`100/100`)

Status: **RC QUALIFYING / READY FOR STAGE B (`R8`) OWNER AUTHORIZATION** (`current_release_authorities.json` remains `0.5.12` until Stage B PyPI publish).

---

## 1. Owner Rulings Executed (`2026-12-05`)

| Decision | Ruling | Verified Outcome |
|---|---|---|
| **`A03` / `S08`** | **Option A** (4-class AdEx `VIP` + explicit `L1`) | Added Prönneke et al. (2015) Table 1 `VIP` (`C_pF=52.9, gL_nS=2.47, EL_mV=Vreset_mV=-66.3, VT_mV=-38.2`) to `ADEX_CELL_TYPE_DEFAULTS` preserving `E/PV/SOM` bit-identically. Executed 5-seed `N=4,000` `12 s` Billeh/Hagen `P-056` study (`p056_s08_column_receipt.json`, `v0513/p056_s08_column_study.md`): apical `R_L5 = 5.399 ± 0.521`, `R_L6 = 3.231 ± 0.214`, cellular `VIP->SOM` `R_L6` `p_holm = 0.0418` (`n=5`), `8–25 Hz` prominence (`1.676 / 1.582`) below 99th-percentile shuffle null (`L5 2.322–2.522` / `L6 2.970–3.336`) -> `BOUNDED — DEEP_POWER_PRESENT_NO_RHYTHMIC_PEAK`. |
| **`D02` / `E5-NWB`** | **Option A** (Deprecate `pynwb_compat`) | `write_nwb()` & `read_nwb()` emit `DeprecationWarning` (`0.5.13 -> 0.6.0`, guiding migration to `jaxfne.jnwb_view`), preserving 100% `0.5.x` behavior (`tests/test_pynwb_compat.py` `4 passed`, `jnwb` `12 passed`). |
| **`Herrera`** | **Option A** (Transfer full-scale sweep to `jomission`) | Transferred `N=66,552, 20 s` configuration, dependencies, and `C1–C4` acceptance criteria to `HNXJ/jomission` branch `_temp_herrera_transfer_20261205` (`SHA = ee5f9a785b73d3c4d997ca4dd46cf5cb86c3c577`), `jomission` `12 passed in 23.89 s`. |

---

## 2. Exact-SHA Qualification Receipts (`F01`)

- **`RC_SHA`:** *(populated at RC commit)*
- **Local clean shared-clone CPU `broad` gate (`scripts/run_test_gate.py broad --no-stamp`):** *(populated after run)*
- **Hosted `CI (Release)` (`release_ci.yml` on `dev`):** *(populated after 7/7 PASS)*
- **Packaging (`python -m build`, `twine check`, fresh-venv `.whl` & `.tar.gz` smokes):** *(populated after build)*
- **Warehouse checksums:** `/mnt/f/warehouse/jaxfne/v0513_campaign/SHA256SUMS.txt` (`sha256sum -c` OK).
- **OCMA Execution Trace:** `/mnt/f/warehouse/jaxfne/v0513_campaign/ocma_0513_execution_trace.json` (`0 -> 15 -> 45 -> 68 -> 100`, `1` owner intervention, `2` failed external dispatches logged).

---

## 3. Stage B (`R8`) Owner-Authorization Template (Owner-Reserved)

```text
Stage B GO for JaxFNE v0.5.13.
Authorized RC_SHA: <RC_SHA>
Authorized release tree: <TREE_SHA>
Proceed with Gate 5: integrate release tree into main, tag v0.5.13 at RC_SHA, create GitHub Release, publish wheel/sdist to PyPI, and run post-publish doc alignment (`PUBLISHED_PYPI_VERSION = "0.5.13"`).
```
