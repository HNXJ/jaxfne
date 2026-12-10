# Consolidated `G-0` & JOSS Owner Decision Packet (`2026-12-06`)

> **Purpose:** Consolidates the remaining owner-reserved publication decisions for **JOSS** (`paper/paper.md`) and **`G-0` arXiv** (`artifacts/programme/design/plans/arxiv_paper_plan.md`). Neither manuscript depends on future `JaxFNE` package versions (`0.5.14+` remain held).

---

## 1. JOSS Submission Prerequisites (`D-JOSS` — Near Submission)

Non-owner JOSS prerequisites (`v0.5.13` alignment, `Pronneke2015` DOI citation, `pandoc --citeproc` PDF build, `LICENSE`, `CONTRIBUTING.md`, `README.md`, `pyproject.toml`, `docs/`, `tests/`, AI disclosure) are complete (`Pro` critic `ACCEPT`). Only owner fields, versioned Zenodo DOI minting, and submission authorization remain:

| Item | Action Required from Hamm |
|---|---|
| `paper/paper.md` lines 10–16 | Fill `[OWNER-FILL: Full Name]`, `[OWNER-FILL: 0000-0000-0000-0000]`, `[OWNER-FILL: Institution, City, Country]` |
| `paper/paper.md` line 54 | Fill `[OWNER-FILL: Funding and contributor acknowledgements]` (or state `None.`) |
| Archival DOI & Submit | Mint a `v0.5.13` version DOI under existing Zenodo concept DOI `10.5281/zenodo.21448155` (`CITATION.cff:10`, align `date-released` to `2026-12-06`), and authorize JOSS submission (`openjournals.org`). |

---

## 2. Remaining `G-0` arXiv Publication Decisions (`D-G0-1` .. `D-G0-4`)

| ID | Decision | Ranked Options (**Recommendation First**) | Impact |
|---|---|---|---|
| **`D-G0-1`** (`task-reviewfu` `(b),(f)`) | Re-status or qualify 6 claim-ledger rows (`CL-09`, `CL-18`, `CL-20`, `CL-22/26`, `CL-24`) & approve ledger schema v2 | **A (Recommended):** Qualify/re-status each row against explicit `reproduced_at` SHAs (recording `UNRESOLVED`/`BOUNDED` where appropriate, e.g., `CL-20` vs `O-FIG05`) and approve schema v2 (`paper_section`, `reproduced_at`, `at_head`, `controls`, `verdict_history`).<br>**B:** Re-run each row at `64531e43` before re-statusing. | Unblocks `C1` (`10` pts) & `task-c1-claims` -> `task-c10-manuscript` / `task-f8-alignment`. |
| **`D-G0-2`** (`O-FIG05` / `T-MAC`) | Frozen `fig05` macOS PNG stale after disclosed noise-stream change (`865e74bb`); `vmac` SSH unreachable | **A (Recommended):** Grant explicit Linux-CI disposition for `G-0` arXiv (preserving `fig05` null result & `mac_gate_attribution.md`), deferring macOS refreeze to `0.6.0` acceptance.<br>**B:** Hold `G-0` until physical macOS access (`vmac`) re-freezes `fig05`. | Unblocks `O-FIG05` & `C2` (`8` pts) without hardware deadlock. |
| **`D-G0-3`** (`H1`, `T-R28`, `Cut 2`) | Scope of `G-0` arXiv vs `0.6.0` | **A (Recommended):** Complete the Stage 12 `H1` audit for the `2026-11-19` 8-figure mapping (where `Fig. 7` carries replications + negatives + alignment and `Fig. 8` carries scaling & validity boundaries), keep `T-R28` dashboard `P1`/`P2` in `0.6.0` (or supply `P1`/`P2` text now), and decline `Cut 2` unless `tree-size` headroom drops below `40` files.<br>**B:** Require `T-R28` `P1`/`P2` and `Cut 2` before arXiv submission. | Keeps `G-0` aligned with the `2026-11-22` ruling without scope creep. *(Note: `T-AI-DOC` already landed in `v0.5.12` `F01`.)* |
| **`D-G0-4`** (Paper #4 / Hagen et al.) | Timing of Paper #4 (`Hagen et al., 2016`) | **A (Recommended):** Hold Paper #4 (`0.5.14+`) pending LANSA's evidenced forward-LFP Route A evaluation (`FORWARD_LFP_REPLAY_FEASIBILITY_2026-12-05.md` vs `jaxfne.fields.kernel_lfp`).<br>**B:** Authorize a scoped Hagen kernel validation study immediately. | Preserves demand-driven discipline and the `2026-12-06` release-cycle stop. |

---

## 3. Dependency-Gated `G-0` Engineering Sequence

1. **Blocked on `D-G0-1` + `D-G0-3` (`H1` Stage 12 audit):** `task-c1-claims` -> `task-f8-alignment` (alignment / Fig. 7 under `2026-11-19` mapping) -> `task-s15-negatives` (`S15`).
2. **Blocked on `D-G0-2` + `OCMA` 24-factor / `T-C1`:** `task-c2-refreeze` -> `task-c9-repro`.
3. **Blocked on `task-c1-claims` + `task-c2-refreeze`:** `task-c10-manuscript` (+ `T-R49-FIX` visual audit) -> `task-c11-review` (`C11` independent science review) -> `task-c12-arxiv` (`C12` arXiv TeX Live check).
