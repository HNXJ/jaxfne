# `G-0` Claim Qualifications, Linux-CI Figure Disposition, and `H1` Stage-12 Audit (`2026-12-06`)

> **Scope:** Implements `D-G0-1` (`CL-09`, `CL-18`, `CL-20`, `CL-22`, `CL-24`, `CL-26`), `D-G0-2` (`O-FIG05` Linux-CI disposition), and `D-G0-3` (`H1` Stage-12 audit, deferring `T-R28` `P1`/`P2` and `Cut 2`) while preserving the `2026-12-06` release-cycle stop (`0.5.14+` and Paper #4 held).

---

## 1. `D-G0-1` — Qualified Claim Ledger Rows (`artifacts/publication/publication_claim_ledger.json`)

| Claim ID | Status (Preserved) | `reproduced_at` / `at_head` | Qualification & Preserved Boundary |
|---|---|---|---|
| `CL-09` | `SUPPORTED` (machinery `P1`/`P2`) | `8f01ae7 / 90cf246` (`at_head: false`) | Certified via frozen `H4` receipt + `85/85` H-protocol tests; no standalone frozen `H1–H3` receipts. All four `H4` `M_X_area` values (`0.0, 0.0, 0.0521, 0.0`) fall below `0.08` `ABOVE_CHANCE`; `H4 P3` remains `NEGATIVE`. |
| `CL-18` | `SUPPORTED` | `e5_interpretation_receipt` (`at_head: false`) | Protocol E is deterministic by construction (`noise_scale = 0.0`); seeds `11, 12, 13` are nominal run metadata producing identical trajectories, not independent stochastic replicates. |
| `CL-20` | `SUPPORTED` | `c6f6aaf` (`at_head: false`) | `28/28` frozen SHA provenance at `c6f6aaf` holds, but frozen `fig05` PNG is stale on `darwin` after disclosed noise-stream change `865e74bb` (`O-FIG05`, `artifacts/assurance/mac_gate_attribution.md`). `G-0` proceeds under Linux-CI qualification (`D-G0-2`). |
| `CL-22` | `SUPPORTED` | `at10_n20_055` (`2026-10-04`, `at_head: false`) | Single realized `N_20` network (`seed 7`, `1,000` neurons, `68,620` edges), pre-`P-048` default flip, no `W(t)` trajectory (`CL-23`). |
| `CL-24` | `NEGATIVE` | `v0.5.5 P-BALANCED probe amp-80 FAIL` (`at_head: false`) | Historical `v0.5.5` single-knob negative (pre-`P-048` canonical `CV_ISI 0.036, r_sc 0.61`). On `HEAD`, `v0.5.10` (`1680659e`) added `canonical-v1-column-1000n-balanced` passing CPU acceptance bounds (`tests/test_balanced_preset_acceptance.py`: `6/6` CPU pass; post-`P-048` unbalanced canonical `CV_ISI = 0.0585`). `v0.5.13` `P-056` remains `BOUNDED`. |
| `CL-26` | `SUPPORTED` | `at10_n20_055` (`2026-10-04`, `at_head: false`) | Co-scoped with `CL-22`; no-stimulus null block (`null_rate_hz = 8.757`, `null_threshold_hz = 3.633`) must remain attached beside any evoked/return claim. |

### Preserved `tfne/2` Nonconformant Clauses & Stage-2 Biophysical/Numerical Limitations

- **`tfne/2` syntactic/compiler conformance gaps** (`docs/theory/doctrine/tfne_algebra.md:163-174`): `S6` (prefix rule `O[k](SEG^8)`), `S8` (`{A O B} O C` group sensitivity), `S9` (`in`/`out` interface frontiers), `S11` (ungrouped `X[k]` cross-associativity), `S12` (`$L`/`$R` binding tails), `S13` (redundant projection identity), `S14`/`S25` (`;` atomicity and `TFNEError` parser boundary).
- **Stage-2 biophysical & factorization boundaries** (`arxiv_paper_plan.md:153-173`): `AdEx` refuses `field`/`probe` (`refuse_adex_configuration`); `Q_t` reads drive/noise without transmembrane current balance; lateral voltage coupling `alpha` (renamed from ephaptic) is not gap-junction / not `F`-derived and has route-dependent units; `HDP` continuous-time barrier vs discrete clamp (`W3b` `S=0, X=1944`).
- **Numerical & platform limitations:** `P-052` (no validated `Model.tune` differentiable route), `P-056` (`BOUNDED — DEEP_POWER_PRESENT_NO_RHYTHMIC_PEAK`, `8–25 Hz` prominence `1.676/1.582` below 99th-percentile shuffle null), `67` CPU skips in `broad` suite (`9,509 passed / 67 skipped / 0 failed`), and bounded CUDA scope (`124 passed / 0 skipped`, RTX A4000 `66,552`-neuron `50 ms` smoke).

---

## 2. `D-G0-2` — Linux-CI Figure Qualification Disposition (`O-FIG05`)

- **Disposition:** `G-0` arXiv proceeds using **Linux-CI figure qualification** (and `reportlab` deterministic manuscript assembly with frozen `fig01–fig07` PNGs verified against polish receipts) while retaining `O-FIG05` / `T-FIG05` / `T-MAC` explicitly open as a **macOS (`darwin`) platform limitation** (`artifacts/assurance/mac_gate_attribution.md`: `fig05` `panel C` live-simulation PNG diverged on `darwin` after disclosed `865e74bb` `P-010` chain-noise fix). Note that `.github/workflows/release_ci.yml:239,262` checks figure dimensions only off macOS (`fig05` Panel C pixel identity is not re-verified by Linux CI, whereas `C3` `60/60` and `A-1b` `45/45` outcomes are verified).
- **Scientific sufficiency:** The frozen `C3` `60/60 NO_WAVE` negative outcome and `A-1b` `45/45` `NO_POSITIVE_DOMAIN_IN_TESTED_RANGE` are unchanged and verified on Linux CI (`release_ci.yml` `7/7 PASS` at `64531e43`). Frozen PNG bytes in `artifacts/figures/publication/final/` are untouched.

---

## 3. `D-G0-3` — `H1` Stage-12 Figure Audit (`arxiv_paper_plan.md` `2026-11-19` 8-Figure Mapping)

| 2026-11-19 Main Figure | Target Content | Current Frozen / Dashboard Source | Stage-12 Audit Status |
|---|---|---|---|
| **Fig. 1** | TFNE theory & architecture | `fig01_tfne_grammar.png` (`H1: F1`) | **READY (frozen)** — `CL-01` representational grammar |
| **Fig. 2** | Heterogeneous emitter composition | `ADEX_CELL_TYPE_DEFAULTS` + Izh/AdEx/HH routes (`neuronal_tensor.py` refuses mixed-family in one tensor) | **GAP (`task-mixfam` held)** — separate per-family routes only; no mixed-family tensor figure |
| **Fig. 3** | Geometry & source-field mapping | `fig02_emitter_source.png` + `F2` containment (`P-066` mm/um/m audit) | **PARTIAL** — `fig02` frozen (`CL-02`); `F2` containment receipted |
| **Fig. 4** | Lateral/ephaptic ablations (outside core) | `hdp_rules_ephaptic.py` (`alpha=0` identity) | **OUTSIDE CORE** — renamed lateral voltage coupling in `v0.5.12` |
| **Fig. 5** | H-state / RBS / RBD / HDP | `fig06_rbs_hdp_ladder.png` (`H1: F3`) + `fig07_e_integration.png` | **READY (frozen)** — `CL-07..CL-19` (`W3b` `UNRESOLVED` preserved) |
| **Fig. 6** | Multiscale observation operators | `fig03_local_observation.png` + `fig04_multiscale_boundary.png` + `kernel_lfp` | **READY (frozen)** — `CL-03, CL-04` (`physical_amplitude_calibrated=false`) |
| **Fig. 7** | Published-model replications, failures & alignment | `dashboard/data/replications.json` (`22` papers / `59` studies) + `dashboard/figures/*.png` (`12` PNGs / `6` figures) + `publication_claim_ledger.json` (`scripts/replication_known_violations.json`: `28` allowlisted violations) | **PARTIAL** — dashboard data/PNGs fresh; composite `Fig. 7` / `F8` panel assembly remains in `task-f8-alignment` |
| **Fig. 8** | Scaling & validity boundaries | `v0.5.13` `N=66,552` CUDA scaling + `B1` scaling receipts | **PARTIAL** — `v0.5.13` CUDA & `B1` receipts exist; composite `Fig. 8` panel not yet assembled |
| **Supp. S15** | Negative & unresolved registered results | `fig05_traveling_wave_no_wave.png` (`H1: S15`) + `D3` + `H4` + `W3b` + `V1/V2` + `P-056` | **READY (evidence) / STALE MAC PNG (`O-FIG05`)** — Linux-CI qualified |

- **Deferred per `2026-12-06` directive:** `T-R28` dashboard `P1`/`P2` expansion and `task-filebudget` `Cut 2` (`AT-10-N20` `24` HTML / `13.8 MB`) remain deferred (`scripts/check_tree_size.py` headroom checked separately).
