# JaxFNE v0.5.17 — Stage A Owner Decision Packet (`O-V0517`)

- **Date:** 2026-12-16
- **Branch:** `dev`
- **Qualified Release Candidate (`CAND_SHA_S_STAR`):** `13d516db48f2b29fd886c0168dadeb2fc92865e3`
- **Qualified Payload Tree (`CAND_TREE_S_STAR`):** `fedb018932cc5d7f03a0d749b433392dc189a1fb`
- **Publishable CI Artifact:** `release-dist` (Artifact ID `17062746799`, `41,445,137` bytes) from `CI (Release)` run `49920414863` on `13d516db48f2b29fd886c0168dadeb2fc92865e3`
- **Receipt Separation:** `13d516db48f2b29fd886c0168dadeb2fc92865e3` (`tree fedb018932cc5d7f03a0d749b433392dc189a1fb`) is the exact-SHA tested & publishable code/distribution payload. The subsequent commit adding this packet (`PACK_SHA`) is a metadata-only stamp on `dev` (`artifacts/release/`, `artifacts/state.md`, `artifacts/todo_stack.md`, `scripts/tree_size_allowlist.json`) so there is no receipt self-reference.
- **Stage B Gate (`O-V0517`):** **HELD** — awaiting explicit owner authorization for `main` promotion, tag `v0.5.17`, and PyPI publication of `release-dist` (`17062746799`).

---

## 1. Candidate Progression (`S_0` -> `S*`)

1. **Pre-Tournament Baseline ($S_0$ = `cf862d2ef53f1acca7a81fa69f659fa4e17b25ab`):**
   - `v0.5.17` Batch 1 + Batch 2 + P3 v2 held-out execution (`seeds 20–24`, frozen SHA `e512514e` / runner `eb04756c`) + `float64` repair audit (`3cb3e259` preserved + post-hoc true-`float64` addendum) + LIF consumer audit + `examples/09_lif_timestep_drive_diagnostic.py` + `v0_5_17_consumer_capability_transfer.md`.
   - $S_0$ checks: targeted CUDA GPU `154 passed, 0 failed` (`836.44s`), local wheel dual-profile `PASS` (`base` `399/406`, `viz` `406/406`), non-writer audit `149d2327` `VERDICT: ACCEPT`, broad CPU `9,172 passed, 55 skipped, 0 failed` + 14 paper lanes `PASS`. Superseded CI run `49871422156` cancelled.
2. **OCMA Enhancement Tournament (`6e3a41c3604df69e9c01a7295d01c58d4ac6048b`):**
   - 3 read-only observers (`2c5ab446`, `90cd825d`, `7f371592`) produced `28` raw findings -> deduplicated/merged into `9` actionable `O-T1..O-T9` clusters (`artifacts/release/v0_5_17_enhancement_tournament.md`) + `8` preserved `OWNER_HELD`/`DEFER` items.
   - Waves 1–3 executed and verified; non-writer auditor `3bd2fb34` caught an `O-T4` gap in `simulate_edge_recurrent_izhikevich` (`noise_scale == 0.0` RNG draw), repaired at `eb05a88d` (`VERDICT: ACCEPT`), merged at `6e3a41c3`.
   - Local broad CPU (`9,176 passed, 55 skipped, 343 warnings, 0 failed`; warnings cut from `2,367` -> `343`), GPU (`156 passed, 2 warnings`), and local wheel (`PASS`) succeeded on `6e3a41c3`.
   - Hosted CI run `49893766132` on `6e3a41c3` passed `paper-lanes`, `static-docs`, and `publication`, and caught a latent `EdgeList.tree_flatten` array-in-`aux` bug in `AT-10-N20` (`release-test (3.11)` & `release-test (3.15)` `2 failed`) uncovered once `O-T1` enabled `from_mechanism_table` compaction for `AT-10-N20`.
3. **Final Qualified Candidate ($S^*$ = `13d516db48f2b29fd886c0168dadeb2fc92865e3`):**
   - Red-first test `test_edge_list_pytree_jit_with_multi_element_mechanism_tables` (`tests/test_edge_backend_v009.py`) + `EdgeList.tree_flatten`/`tree_unflatten` fix (`jaxfne/emitters.py`: moved `mechanism_tau_table`, `weight_magnitude`, `mechanism_weight_magnitude_table` from `aux` to `children`, preserving 5/6/9-child compatibility) committed at `35c52dcc`, audited `VERDICT: ACCEPT` by `3bd2fb34`, and merged at `13d516db`.

---

## 2. Exact-SHA Qualification Receipts (`13d516db48f2b29fd886c0168dadeb2fc92865e3`)

| Gate / Surface | Scope & Environment | Result | Evidence / Identifier |
|---|---|---|---|
| **Hosted `CI (Release)`** | GitHub Actions (`7` jobs: `static-docs`, `release-test (3.11)`, `release-test (3.15)`, `paper-lanes`, `publication`, `release-build`, `release-gate`) | **7/7 PASS** | Run `49920414863`, artifact `release-dist` (`17062746799`, `41,445,137` B) |
| **Artifact Reproducibility** | Local `python -m build` vs CI `release-dist` (`17062746799`) | **BIT-IDENTICAL** | Wheel SHA-256 `8990b5ea239d62d300169a96c07cba49d95677fbb3c7bf61ebd067ef1193cbaa`; sdist SHA-256 `52a6f7d05f2f5b9a9b66cad7e6a9529e45b3fd3710677d559b5b99826220eaea`; `twine check` PASSED |
| **Isolated Wheel (`base`)** | Python 3.15 venv, `--install-profile base --require-site-packages --forbid-repo-root`, `PYTHONPATH=""` (both local & CI wheel) | **PASS** | `399/406` available, `7/406` `[viz]` declared unavailable (`viz_available=False`), `obs_vm_units=mV`, `obs_lfp_cal_units=uV`, Poisson `converged`/`incompatible_source` |
| **Isolated Wheel (`viz`)** | Python 3.15 venv, `--install-profile viz --require-site-packages --forbid-repo-root`, `PYTHONPATH=""` (both local & CI wheel) | **PASS** | `406/406` available (`viz_available=True`), `0` skipped optional modules |
| **Broad CPU Gate** | Clean `--shared` clone (`JAX_PLATFORMS=cpu`, `scripts/run_test_gate.py broad --no-stamp`) | **PASS** (`47m1s`) | Main pytest: `9,177 passed, 55 skipped, 343 warnings, 0 failed`; all `16` paper lanes: `605 passed, 14 skipped, 0 failed`; `record-integrity`: `312/312`, `0` violations; `tree-size`: `3116` files, `0` violations; `check_replications.py --check`: PASS |
| **Targeted CUDA GPU** | Clean `--shared` clone (`XLA_PYTHON_CLIENT_PREALLOCATE=false`, `9` GPU/core/paper suites) | **PASS** (`10m12s`) | `156 passed, 2 warnings, 0 failed` |
| **Non-Writer Audits** | Independent `research` reviewers | **ACCEPT** | `149d2327` ($S_0$), `3bd2fb34` (`eb05a88d` & `35c52dcc`) |

---

## 3. Scientific, Cross-Project & Tournament Summary

- **P3 v2 Held-Out Results (`seeds 20–24` consumed; `seeds_consumed: true`):**
  - `mejias2016`: `local-two-area PASS; 30-area BLOCKED` (`5/5` finite, `mean_DAI_gamma=+0.3565`, `mean_DAI_alpha=-0.4712`, `mean_mDAI=+0.4139`).
  - `mazzoni2015`: `surrogate-cable PASS; Dryad physical reference BLOCKED` (`5/5` seed pass, `R^2`: `0.9822` `S-GT1a`, `0.8088` `S-GT1b`, `0.9819` `M-GT1`, `lif_dt_rate_ratio=1.0064`).
  - `lee2025`: `Track1+Track2 PASS; full-scale MNIST/Fig7 DEFERRED` (`disagreements=0`, `5/5` Stage-1 pass, `mean_hebbian=0.02618 vs 0.03599 shuffled and 0.03432 null`).
- **`float64` Audit Addendum:** Preserved `eb04756c` receipts at `3cb3e2596870d72b2964b308334a1efbd1347298`, disclosed `float64_seed20` ran in default `float32`, and added post-hoc true-`float64` (`dtype="float64"`) addenda in `artifacts/etudes/papers/{mejias2016,mazzoni2015}/p3_v2/float64_audit_addendum.json` (`realized_dtype == "float64"`, Mejias `seed 100` `3.278e-9` / `seed 20` `3.068e-9`; Mazzoni `seed 100` `3.122e-3` / `seed 20` `1.748e-3`).
- **LIF Timestep-Drive Consolidation:** Confirmed `mazzoni2015` was the sole non-test paper consumer with nonzero constant `drive=` on `emitter="lif"`, documented `LIF_DEFAULT_DRIVE_MV = 3.0 mV/step`, updated `artifacts/control/skills/jaxfne-science/SKILL.md`, added `examples/09_lif_timestep_drive_diagnostic.py`, and recorded `artifacts/release/v0_5_17_consumer_capability_transfer.md`.
- **Enhancement Tournament (`O-T1..O-T9`):** All `9` `SAFE_IN_V0517` clusters closed (`artifacts/release/v0_5_17_enhancement_tournament.md`); `8` `OWNER_HELD`/`DEFER` items (`O1-05`, `OBS3-06` JOSS, `O1-04` registry, `O2-02`, `O2-03`, `O2-09`, `O2-11`, `OBS3-09`) preserved untouched; `PUBLIC_EXPORTS == 209` and `312/312` frozen records preserved.
- **Cross-Project & Harness Consolidations (Observational):**
  - Fixation GLO / LANSA consumer transfer sent via `jchat` to `agy.bc34388d` (`8cb47062b3bb412bae13bbd187a1fda9`).
  - Jynx (`HNXJ/jynx@ed03af14cf6780f42c124fb26932afa3387e00c1`): `367 passed`, `artifacts_check` `ACCEPT`, `skills_aligned` `0` findings.
  - OCMA (`HNXJ/ocma@efba967cb8189d394a736651e891bafffc91bea7`): `196 passed`.
- **Preserved Holds & Boundaries:** `O-V0517` (`main`/tag/PyPI), `O-FIG05`, `O-ARXIV`, `G-0`, Paper #4, Phase C; blocked `Mejias` 30-area, blocked `Mazzoni` Dryad physical reference, deferred `Lee` full MNIST/Fig. 7; zero branch debt (`main`, `dev`, `gh-pages` only).
