# JaxFNE `0.5.13` — Comprehensive Campaign Plan (PREE + GDSS)

Status: **Active autonomous campaign (`Block B-2026-12-05-1` baseline audits complete -> `15/100` audited against `dev@a03e2e8b`; Neon & `research` `ACCEPT` in `/mnt/f/warehouse/jaxfne/v0513_campaign/`)**.
Priorities follow Hamm's `2026-12-05` `0.5.13` rulings: **P0** `P-056` / `S08` & remaining defects (`E5-NWB`, `G4-REC`), **P1** Herrera et al. (2026) feasibility audit + large-`N` compile/construction GDSS + `jomission`/`jnwb` compatibility, **P2** `G-0` paper mechanics & PR `#139` fast-track preprint/JOSS prep.

---

## 1. Hard Gates (`R1–R8`, Preserved)
- `R1–R8` remain non-compensable binary gates: exact-SHA local `broad` + hosted `release_ci.yml` (`3.11`/`3.15`), `SHA256SUMS.txt` warehouse receipts, numerical honesty (preserving existing numerical acceptance thresholds and CPU-scoped vs bounded RTX A4000 `D`/`HI`/`HF` GPU coverage distinctions), zero dropped obligations (`task-pbtransfer` `24 CS/EX` + `O-1..O-9`, `Cut 2`, `(b),(f)`, `11C`, `11G`, `O-FIG05`, draft PR `#139` kept separate and untouched), `tree-size` (`<= 2,988`), `record-integrity`, alternating **Neon**/**Sonnet** reviews, and Hamm owner rulings (`S08`/`P-056`, `E5-NWB` removal/deprecation, Herrera full-scale commit, `main`/tag/Release/PyPI).

---

## 2. Executable Campaign Matrix (`A–F`: `25/20/20/15/10/10 = 100`)

**Score accounting:** Baseline `B-2026-12-05-1` (audited against `dev@a03e2e8b`, `large_n_herrera_feasibility_a03e2e8b.json`, `jnwb` `12` passed, `CONTRIBUTING.md`, Neon `neon_b1_review_v3.md` & `research` `ACCEPT`): **`15/100`** (`A01=3`, `B01=5`, `D01=3`, `E01=4`).

| ID | Wt | Scope | Deps / Gate | Closing Command & Evidence | Post-B1 |
|---|---:|---|---|---|---|
| **`A01`** | 3 | `P-056`/`S08` anatomical reconsideration (Billeh/Hagen/Potjans vs Herrera `VIP`/`L1 Htr3a`, LGN targeting) | None | `v0513/p056_s08_anatomy_reconsideration.md` + owner options | **0 -> 3** |
| **`A02`** | 4 | AdEx `target_layers` `poisson_drive` (shared by Option A, B, Herrera; preserves `_construct_adex` sigs) | None | TDD unit + refusal + `ADEX_CONSUMED` + `2–10 Hz` rate parity PASS | 0 |
| **`A03`** | 18 | `P-056` revised `S08` (`VIP`/`Htr3a` defaults if Option A) & 5-seed causal column sweep (`iSTDP-off` vs fixed-weight, shuffle null) | Hamm `S08` ruling, `A02` | Committed receipt + `P-056` disposition in `ISSUE_LOG.md` | 0 |
| **`B01`** | 5 | Herrera et al. (2026) 66.5k-neuron / 24M-edge feasibility audit & scaled-column benchmark | None | `large_n_herrera_feasibility_a03e2e8b.json` + `herrera_feasibility_and_large_n_audit.md` | **0 -> 5** |
| **`B02`** | 15 | Herrera circuit replication enablers (19-pop `allen_v1_replica` scaffold, scaled column `p_eff`/block wiring parity) | `A02`, `C01` | Parity + spectrum/rate tests vs `ALLEN_V1_REPLICA_SPEC.md` | 0 |
| **`C01`** | 10 | Large-`N` `construct()` & `compile_connection_rules()` GDSS (vectorize row/selector loops, fix `connections()` + `edge_list` concat; dense `>=1M`-edge GPU `segment_sum` scatter out of scope) | `B01` | `tests/` parity + before/after GDSS JSON receipt (`N=1k..20k, 66.5k`) | 0 |
| **`C02`** | 10 | Large-`N` memory & compile/exec GDSS (`int32` edge indices, `x64`-preserving `float32`/`float64` weights/delays, `2–10 Hz` warm check) | `B01`, `C01` | Bitwise/bound parity (`x64` on/off) + RSS/VRAM GDSS receipt | 0 |
| **`D01`** | 3 | Downstream `jnwb` (`12` passed) & `jomission` (`0` `pynwb_compat` callers) compatibility + `E5-NWB` audit | None | `v0513/compat_and_publication_audit.md` + `jnwb` pytest receipt | **0 -> 3** |
| **`D02`** | 4 | Execute `E5-NWB` (`pynwb_compat.py` deprecation decision if Hamm approves) & `jnwb` `0.5.12`/`0.5.13` fixture check | Hamm `E5-NWB` | `test_pynwb_compat.py` + `jnwb` ground-truth tests PASS | 0 |
| **`D03`** | 5 | `G4-REC` remaining `B05` full-grid `Regime HI` closure (`132` cells, `~15 min`) & `G-6` file-budget headroom | None | `b05_full_hi_receipt.json` + `tree-size` headroom | 0 |
| **`D04`** | 3 | `task-pbtransfer` (`HNXJ/jomission`) coordination & `_construct_adex` / `G-3` downstream compatibility checks | Remote `jomission` | Preserved verbatim or merged + verified | 0 |
| **`E01`** | 4 | `G-0` / PR `#139` Day 1 publication, claim-ledger (`13` uncited), JOSS criteria mapping, & `CONTRIBUTING.md` | None | `v0513/compat_and_publication_audit.md` + `CONTRIBUTING.md` + `check_manuscript_claims.py` | **0 -> 4** |
| **`E02`** | 6 | Local `dev` JOSS `paper.md` + `paper.bib` + AI disclosure draft & map `C1` `13` uncited claims (PR `#139` kept untouched) | `E01` | `check_manuscript_claims.py` (`0` uncited) + JOSS checklist PASS | 0 |
| **`F01`** | 10 | `0.5.13` exact-SHA local `broad`, hosted `release_ci.yml` (`3.11`/`3.15`), & dual-model (`Neon`/`Sonnet`) RC closeout | `A–E`, `R1–R8` | `0` failed, `ACCEPT` verdicts, `SHA256SUMS.txt` OK | 0 |

---

## 3. Execution Sequence
- **Block `B-2026-12-05-1` (done):** `A01`, `B01`, `D01`, `E01` (`0 -> 15/100`).
- **Block `B-2026-12-05-2` (next autonomous):** `C01` + `C02` (large-`N` `construct()` / `compile_connection_rules()` / `x64`-preserving `int32`/`float32` edge arrays) + `A02` (`target_layers` `poisson_drive` preserving `_construct_adex` signatures) + `E02` (local `dev` `C1` `13` uncited claims & JOSS `paper.md`/`paper.bib` draft, PR `#139` untouched).
- **Block `B-2026-12-05-3`:** `D03` (132-cell `Regime HI` GPU grid closure) + `B02` (Herrera scaled-column enablers) + `D04` (`task-pbtransfer` / `jomission` coordination, remote-gated).
- **Owner-gated (`0.5.13`):** `A03` (`S08` ruling), `D02` (`E5-NWB` deprecation), Herrera full 66.5k commit, and `0.5.13` release.
