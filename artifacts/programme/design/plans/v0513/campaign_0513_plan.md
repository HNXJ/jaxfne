# JaxFNE `0.5.13` — Comprehensive Campaign Plan (PREE + GDSS)

Status: **PUBLISHED & CLOSED (`100/100` release-checklist completion: `A=25/25, B=20/20, C=20/20, D=15/15, E=10/10, F=10/10`; Stage B `R8` complete `2026-12-06` UTC: `RC_SHA=64531e43`, `RC_TREE=100790a8`, tag `v0.5.13` `3ecdf83f`, `main` `688268b6` PR `#141`, PyPI `0.5.13` via `publish.yml #47605799002`, receipt `artifacts/release/v0_5_13_release_receipt.json`). Preserved boundaries: `P-056` `BOUNDED — DEEP_POWER_PRESENT_NO_RHYTHMIC_PEAK`, `67` CPU skips, tested GPU scope, and `jomission` Herrera simulation hold (`4dd1d101`).**
Priorities follow Hamm's `2026-12-05` `0.5.13` rulings: **P0** `P-056` / `S08` & remaining defects (`E5-NWB`, `G4-REC`), **P1** Herrera et al. (2026) feasibility audit + large-`N` compile/construction GDSS + `jomission`/`jnwb` compatibility, **P2** `G-0` paper mechanics & PR `#139` fast-track preprint/JOSS prep.

---

## 1. Hard Gates (`R1–R8`, Preserved)
- `R1–R8` remain non-compensable binary gates: exact-SHA local `broad` + hosted `release_ci.yml` (`3.11`/`3.15`), `SHA256SUMS.txt` warehouse receipts, numerical honesty (preserving existing numerical acceptance thresholds and CPU-scoped vs bounded RTX A4000 `D`/`HI`/`HF` GPU coverage distinctions), zero dropped obligations (`task-pbtransfer` `24 CS/EX` + `O-1..O-9`, `Cut 2`, `(b),(f)`, `11C`, `11G`, `O-FIG05`; PR `#139` merged into `dev` at `b78af18b`), `tree-size` (`<= 2,988`), `record-integrity`, alternating **Neon**/**Sonnet** (plus `research`/`Pro` when external quota exhausted) reviews, and Hamm owner rulings (`S08`/`P-056`, `E5-NWB` removal/deprecation, Herrera full-scale commit, `main`/tag/Release/PyPI).

---

## 2. Executable Campaign Matrix (`A–F`: `25/20/20/15/10/10 = 100`)

**Score accounting:** Post-`F01` (`D02` + `A03` + `Herrera: A` + `0.5.13` RC gates): **`100/100`** (`B1=15`, `B2=30`, `B3=23`, `B4=22` [`D02=4, A03=18`], `B5=10` [`F01=10`]).

| ID | Wt | Scope | Deps / Gate | Closing Command & Evidence | Status |
|---|---:|---|---|---|---|
| **`A01`** | 3 | `P-056`/`S08` anatomical reconsideration (Billeh/Hagen/Potjans vs Herrera `VIP`/`L1 Htr3a`, LGN targeting) | None | `v0513/p056_s08_anatomy_reconsideration.md` + owner options | **3/3** |
| **`A02`** | 4 | AdEx `target_layers` `poisson_drive` (shared by Option A, B, Herrera; preserves `_construct_adex` sigs) | None | `tests/test_adex_poisson_target_layers.py` + `XSource` round-trip (`73 passed` CPU, `24 passed` CUDA) | **4/4** |
| **`A03`** | 18 | `P-056` revised `S08` (`VIP`/`Htr3a` defaults Option A) & 5-seed causal column sweep (`iSTDP-off` vs fixed-weight, shuffle null) | Hamm `S08` ruling, `A02` | `p056_s08_column_receipt.json` + `v0513/p056_s08_column_study.md` + `ISSUE_LOG.md` (`BOUNDED`) | **18/18** |
| **`B01`** | 5 | Herrera et al. (2026) 66.5k-neuron / 24M-edge feasibility audit & scaled-column benchmark | None | `large_n_herrera_feasibility_a03e2e8b.json` + `herrera_feasibility_and_large_n_audit.md` | **5/5** |
| **`B02`** | 15 | Herrera circuit replication enablers (19-pop `allen_v1_replica` scaffold, scaled column `p_eff`/block wiring parity) | `A02`, `C01` | `tests/test_herrera_v1_column_enablers.py` (`4 passed` CPU/CUDA) + `b02_herrera_scaled_column_receipt.json` (`N=6,656`, `353` blocks `z_max=3.1475`, `14.58x` CUDA) | **15/15** |
| **`C01`** | 10 | Large-`N` `construct()` & `compile_connection_rules()` GDSS (vectorized `*_arrays` samplers, `_delay_steps_from_ms_array`, `P-046` preserved) | `B01` | `tests/test_large_n_construct_gdss.py` parity + `gdss_c01_c02_large_n_receipt.json` (`N=20k` `construct_s` `17.36->8.57 s` CPU, `17.86->9.45 s` CUDA) | **10/10** |
| **`C02`** | 10 | Large-`N` memory & compile/exec GDSS (`int32` indices, `float32`/`x64`-preserving weights, `float64` delays, driven `N=66,552` CUDA) | `B01`, `C01` | `edge_bytes` `-41.67%` (`48->28 B/edge`), `N=20k` CUDA `warm_exec_s` `3.25->1.12 s` / `432 MiB`, `N=66,552` driven `3.81 s` / `1,204 MiB` | **10/10** |
| **`D01`** | 3 | Downstream `jnwb` (`12` passed) & `jomission` (`0` `pynwb_compat` callers) compatibility + `E5-NWB` audit | None | `v0513/compat_and_publication_audit.md` + `jnwb` pytest receipt | **3/3** |
| **`D02`** | 4 | Execute `E5-NWB` (`pynwb_compat.py` deprecation warning `0.5.13->0.6.0`) & `jnwb` fixture check | Hamm `E5-NWB` | `tests/test_pynwb_compat.py` (`4 passed`) + `jnwb` (`12 passed`) | **4/4** |
| **`D03`** | 5 | `G4-REC` remaining `B05` full-grid `Regime HI` closure (`132` cells, `~15 min`) & `G-6` file-budget headroom | None | `b05_full_hi_receipt.json` (`132/132` MEASURED, `155 VALID`, `max_rate_diff=0.0`) + `GPU_B05_SUMMARY.md §6` + `tree-size` (`2,871 <= 2,988` at `64531e43`) | **5/5** |
| **`D04`** | 3 | `task-pbtransfer` (`HNXJ/jomission`) coordination & `_construct_adex` / `G-3` downstream compatibility checks | Remote `jomission` | `jnwb` `12 passed`, `jomission` `12 passed`, `IMPORTS_OK`, `task-pbtransfer` preserved verbatim (`compat_and_publication_audit.md §3`) | **3/3** |
| **`E01`** | 4 | `G-0` / PR `#139` Day 1 publication, claim-ledger (`13` uncited), JOSS criteria mapping, & `CONTRIBUTING.md` | None | `v0513/compat_and_publication_audit.md` + `CONTRIBUTING.md` + `check_manuscript_claims.py` | **4/4** |
| **`E02`** | 6 | Local `dev` JOSS `paper/paper.md` + `paper/paper.bib` + AI disclosure draft & map `C1` `13` uncited claims (PR `#139` later merged `b78af18b`) | `E01` | `check_manuscript_claims.py --strict` (`34/34` cited, `0` uncited) + `paper/paper.md`/`paper.bib` + `303 passed` hygiene | **6/6** |
| **`F01`** | 10 | `0.5.13` exact-SHA local `broad`, hosted `release_ci.yml` (`3.11`/`3.15`), & independent (`research`/`Pro`) RC closeout | `A–E`, `R1–R8` | `artifacts/release/v0_5_13_owner_decision_packet.md` + `SHA256SUMS.txt` OK | **10/10** |

---

## 3. Execution Sequence
- **Block `B-2026-12-05-1` (done):** `A01`, `B01`, `D01`, `E01` (`0 -> 15/100`).
- **Block `B-2026-12-05-2` (done):** `C01` + `C02` + `A02` + `E02` (`15 -> 45/100`).
- **Block `B-2026-12-05-3` (done):** `D03` (132-cell `Regime HI` GPU grid closure) + `B02` (Herrera scaled-column enablers) + `D04` (`task-pbtransfer` / `jomission` coordination) (`45 -> 68/100`).
- **Block `B-2026-12-05-4/5` (done):** `D02` + `A03` + `Herrera: A` transfer + `F01` `RC_SHA=64531e43` (`68 -> 100/100`).
- **Owner-gated Stage B (`R8`):** `main` merge, tag `v0.5.13`, GitHub Release, and PyPI publish.
