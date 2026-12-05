# JaxFNE `0.5.13` — Comprehensive Campaign Plan (PREE + GDSS)

Status: **Active autonomous campaign (`Block B-2026-12-05-3` complete -> `68/100`: `A=7/25, B=20/20, C=20/20, D=11/15, E=10/10, F=0/10`; `D03` `132/132` `Regime HI` `155 VALID`, `B02` Herrera `scale=0.1` `N=6,656` `353` blocks `z_max=3.1475` CPU+CUDA + `4` live CUDA/CPU tests, `D04` `jnwb` `12` + `jomission` `12` passed, `Sonnet` + non-writer `research` `ACCEPT`)**.
Priorities follow Hamm's `2026-12-05` `0.5.13` rulings: **P0** `P-056` / `S08` & remaining defects (`E5-NWB`, `G4-REC`), **P1** Herrera et al. (2026) feasibility audit + large-`N` compile/construction GDSS + `jomission`/`jnwb` compatibility, **P2** `G-0` paper mechanics & PR `#139` fast-track preprint/JOSS prep.

---

## 1. Hard Gates (`R1–R8`, Preserved)
- `R1–R8` remain non-compensable binary gates: exact-SHA local `broad` + hosted `release_ci.yml` (`3.11`/`3.15`), `SHA256SUMS.txt` warehouse receipts, numerical honesty (preserving existing numerical acceptance thresholds and CPU-scoped vs bounded RTX A4000 `D`/`HI`/`HF` GPU coverage distinctions), zero dropped obligations (`task-pbtransfer` `24 CS/EX` + `O-1..O-9`, `Cut 2`, `(b),(f)`, `11C`, `11G`, `O-FIG05`, draft PR `#139` kept separate and untouched), `tree-size` (`<= 2,988`), `record-integrity`, alternating **Neon**/**Sonnet** reviews, and Hamm owner rulings (`S08`/`P-056`, `E5-NWB` removal/deprecation, Herrera full-scale commit, `main`/tag/Release/PyPI).

---

## 2. Executable Campaign Matrix (`A–F`: `25/20/20/15/10/10 = 100`)

**Score accounting:** Post-`B-2026-12-05-3` (`132/132` `Regime HI`, `b02_herrera_scaled_column_receipt.json`, `4 passed` CUDA+CPU `test_herrera_v1_column_enablers.py`, `jnwb` `12` + `jomission` `12`, `Sonnet` + `research` `ACCEPT`): **`68/100`** (`B1=15`, `B2=30`, `B3=23`: `B02=15, D03=5, D04=3`).

| ID | Wt | Scope | Deps / Gate | Closing Command & Evidence | Status |
|---|---:|---|---|---|---|
| **`A01`** | 3 | `P-056`/`S08` anatomical reconsideration (Billeh/Hagen/Potjans vs Herrera `VIP`/`L1 Htr3a`, LGN targeting) | None | `v0513/p056_s08_anatomy_reconsideration.md` + owner options | **3/3** |
| **`A02`** | 4 | AdEx `target_layers` `poisson_drive` (shared by Option A, B, Herrera; preserves `_construct_adex` sigs) | None | `tests/test_adex_poisson_target_layers.py` + `XSource` round-trip (`73 passed` CPU, `24 passed` CUDA) | **4/4** |
| **`A03`** | 18 | `P-056` revised `S08` (`VIP`/`Htr3a` defaults if Option A) & 5-seed causal column sweep (`iSTDP-off` vs fixed-weight, shuffle null) | Hamm `S08` ruling, `A02` | Committed receipt + `P-056` disposition in `ISSUE_LOG.md` | 0 |
| **`B01`** | 5 | Herrera et al. (2026) 66.5k-neuron / 24M-edge feasibility audit & scaled-column benchmark | None | `large_n_herrera_feasibility_a03e2e8b.json` + `herrera_feasibility_and_large_n_audit.md` | **5/5** |
| **`B02`** | 15 | Herrera circuit replication enablers (19-pop `allen_v1_replica` scaffold, scaled column `p_eff`/block wiring parity) | `A02`, `C01` | `tests/test_herrera_v1_column_enablers.py` (`4 passed` CPU/CUDA) + `b02_herrera_scaled_column_receipt.json` (`N=6,656`, `353` blocks `z_max=3.1475`, `14.58x` CUDA) | **15/15** |
| **`C01`** | 10 | Large-`N` `construct()` & `compile_connection_rules()` GDSS (vectorized `*_arrays` samplers, `_delay_steps_from_ms_array`, `P-046` preserved) | `B01` | `tests/test_large_n_construct_gdss.py` parity + `gdss_c01_c02_large_n_receipt.json` (`N=20k` `construct_s` `17.36->8.57 s` CPU, `17.86->9.45 s` CUDA) | **10/10** |
| **`C02`** | 10 | Large-`N` memory & compile/exec GDSS (`int32` indices, `float32`/`x64`-preserving weights, `float64` delays, driven `N=66,552` CUDA) | `B01`, `C01` | `edge_bytes` `-41.67%` (`48->28 B/edge`), `N=20k` CUDA `warm_exec_s` `3.25->1.12 s` / `432 MiB`, `N=66,552` driven `3.81 s` / `1,204 MiB` | **10/10** |
| **`D01`** | 3 | Downstream `jnwb` (`12` passed) & `jomission` (`0` `pynwb_compat` callers) compatibility + `E5-NWB` audit | None | `v0513/compat_and_publication_audit.md` + `jnwb` pytest receipt | **3/3** |
| **`D02`** | 4 | Execute `E5-NWB` (`pynwb_compat.py` deprecation decision if Hamm approves) & `jnwb` `0.5.12`/`0.5.13` fixture check | Hamm `E5-NWB` | `test_pynwb_compat.py` + `jnwb` ground-truth tests PASS | 0 |
| **`D03`** | 5 | `G4-REC` remaining `B05` full-grid `Regime HI` closure (`132` cells, `~15 min`) & `G-6` file-budget headroom | None | `b05_full_hi_receipt.json` (`132/132` MEASURED, `155 VALID`, `max_rate_diff=0.0`) + `GPU_B05_SUMMARY.md §6` + `tree-size` (`2,868 <= 2,988`) | **5/5** |
| **`D04`** | 3 | `task-pbtransfer` (`HNXJ/jomission`) coordination & `_construct_adex` / `G-3` downstream compatibility checks | Remote `jomission` | `jnwb` `12 passed`, `jomission` `12 passed`, `IMPORTS_OK`, `task-pbtransfer` preserved verbatim (`compat_and_publication_audit.md §3`) | **3/3** |
| **`E01`** | 4 | `G-0` / PR `#139` Day 1 publication, claim-ledger (`13` uncited), JOSS criteria mapping, & `CONTRIBUTING.md` | None | `v0513/compat_and_publication_audit.md` + `CONTRIBUTING.md` + `check_manuscript_claims.py` | **4/4** |
| **`E02`** | 6 | Local `dev` JOSS `paper/paper.md` + `paper/paper.bib` + AI disclosure draft & map `C1` `13` uncited claims (PR `#139` kept untouched) | `E01` | `check_manuscript_claims.py --strict` (`34/34` cited, `0` uncited) + `paper/paper.md`/`paper.bib` + `303 passed` hygiene | **6/6** |
| **`F01`** | 10 | `0.5.13` exact-SHA local `broad`, hosted `release_ci.yml` (`3.11`/`3.15`), & dual-model (`Neon`/`Sonnet`) RC closeout | `A–E`, `R1–R8` | `0` failed, `ACCEPT` verdicts, `SHA256SUMS.txt` OK | 0 |

---

## 3. Execution Sequence
- **Block `B-2026-12-05-1` (done):** `A01`, `B01`, `D01`, `E01` (`0 -> 15/100`).
- **Block `B-2026-12-05-2` (done):** `C01` + `C02` + `A02` + `E02` (`15 -> 45/100`).
- **Block `B-2026-12-05-3` (done):** `D03` (132-cell `Regime HI` GPU grid closure) + `B02` (Herrera scaled-column enablers) + `D04` (`task-pbtransfer` / `jomission` coordination) (`45 -> 68/100`).
- **Owner-gated (`0.5.13`):** `A03` (`S08` ruling), `D02` (`E5-NWB` deprecation), Herrera full 66.5k commit, and `F01` / `0.5.13` release.
