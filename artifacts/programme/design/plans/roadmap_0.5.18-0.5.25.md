# jaxfne roadmap 0.5.18 to 0.5.25

Proposed 2026-12-20 for Hamm's review; not a release authorization. The release sequence belongs to Hamm. This
file holds each release's theme, scope, gates and dependencies. Task rows, their closing commands and their status
stay in `todo_stack.md` (named here by id, not restated); goals stay in `goal_stack.md`; open items in
`open_stack.md`. Shipped releases 0.5.11 to 0.5.17 are listed under "Published 0.5.x Milestones" in
`todo_stack.md`.

Read at: jarness `main` `09087a4`; jaxfne `dev` `78d81f18`, `main` `155e02a4` (merge; same tree as tag v0.5.17 on `13d516db`), RC branch
`temp/release-v0518` `ad260d72`; PyPI `jaxfne` 0.5.17 (2026-12-17); jaxfne-research `dev` `cbf72fcb` (pins
`jaxfne==0.5.17`); jnwb `dev` `691c9b8` (0.3.4 rc; PyPI 0.3.3). GitHub: 0 open PRs and 0 open issues.

## Drift and contradictions found at read time

Point-in-time evidence from 2026-12-20; git and the stacks win once they move.

| # | Finding | Evidence | Disposition |
|---|---|---|---|
| D1 | The brief's baseline (PyPI 0.5.10) is stale: 0.5.11 to 0.5.17 shipped 2026-12-03 to 2026-12-17 | PyPI JSON; tags `v0.5.11`..`v0.5.17` | Roadmap starts at 0.5.18 |
| D2 | O-CIRULES is closed, not a blocker | `ca732ea9` (2026-11-29); live rulesets: `protect-main` = deletion, non_fast_forward, pull_request, required check `release-gate` (integration 15368); `protect-dev` = deletion, non_fast_forward | None |
| D3 | P-076 (1-ulp `return_state` shift) is closed | `issues_closed_2026-12-02.md`: bounded parity test, `rtol=1e-6`, `<= 2` ULP, passes on jax 0.10.2 and 0.11.2 | None |
| D4 | `source_feedback` is owned and shipped (AdEx, 0.5.11) | `41beee6a`, `tests/test_adex_source_feedback.py` | The stale jaxfne-research spec rows (`EPH1_SPEC_DRAFT_2026-12-02.md:333,358`) were corrected 2026-12-20. Remaining refusals (HDP-AdEx, batch, `adex2comp`, non-AdEx families) have no consumer request on record |
| D5 | `Posture: maintenance_only` in `state.md` while a 0.5.18 campaign runs and the todo cites an "approved roadmap" | `state.md` header; todo "Long-term quality" paragraph | Ruling R2 |
| D6 | RC branch and `dev` have diverged: RC has 2 commits not on `dev`; `dev` has 16 not in the RC (Fisher design helper `2c7da3cc`/`4357b841`, brunel2000 dt=0.1, the jansen_rit Configuration route) | `git rev-list` counts at read time | 0.5.18 = RC content. Merge the RC fixes back to `dev`; the `dev` extras ship in 0.5.19 (ruling R1) |
| D7 | RC hosted CI: run `50679053028` failed on the 3.11 leg (3.15, static-docs and publication passed); run `50690893492` was in progress. Two hosted runs on `dev` today (`50668868590` failed, `50659156604` cancelled) ran before the RC branch was cut | `gh run list` | Cause of the 3.11 failure UNKNOWN (log not readable here). Hosted runs only on the RC SHA from here on |
| D8 | O-FIG05 (since 2026-11-15) was past `open_stack.md`'s 3-day rule; the 2026-12-17 rows pass it on 2026-12-21 | `open_stack.md` header | O-FIG05 moved into `task-fig05-macos` 2026-12-20; the rest at the next block boundary |
| D9 | The arXiv baseline is the v0.5.15 clean checkout (O-ARXIV), while 0.5.18 changes optimizer and HDP numerics (B1 to B8) | `open_stack.md` O-ARXIV; `state.md` B1-B8 | Whether any paper figure depends on the B1-B8 paths is UNKNOWN; check before C2 refreeze (ruling R6) |
| D10 | jaxfne-research pinned `jaxfne==0.5.17` (now `>=0.5.17`, HN 2026-12-20: `jaxfne >= latest`) and imports private modules: 22 `jaxfne._pipeline`, 9 `_signals`, 10 `_construct_adex`, 6 `_construct_lif` (+ others), counted as import statements in `jomission/`, `scripts/`, `tests/` | `git grep` on jaxfne-research `dev` | Theme of 0.5.22 |
| D11 | The `jnwb` extra floor was `>=0.2.19` while jnwb is at 0.3.3 on PyPI (0.3.4 tagged, publish awaiting HN) and plans a breaking 0.4.0 | `pyproject.toml` jnwb extra; jnwb `artifacts/process/roadmap_0.3.5-0.4.0.md` | Fixed 2026-12-20: floor `>=0.3.3` (HN: `jnwb >= latest`); jaxfne's jnwb tests pass on 0.3.3 (102 passed); cross-repo test in 0.5.22 |
| D12 | `todo_stack.md` header and its "approved roadmap" line were stale | todo header | Both now point here |

## Gates every release shares

- Local: `python scripts/run_test_gate.py broad` 0 failed at the candidate SHA (through `suite_lock.py`);
  `check_record_integrity.py --check` 0 violations; `mkdocs build --strict`; `check_tree_size` within G-6;
  `python scripts/release_body.py --tag v0.5.NN --check` PASS (G-1); dashboard `--check` scripts (G-4).
- Review: a non-writer adversarial review per feature (packet template); a second model family at the release
  gate (`delegate-cli`).
- Hosted CI: `release_ci.yml` once, on the exact RC SHA on `temp/release-v05NN`, just before the owner packet.
  None on `dev` or feature branches.
- Owner-reserved, every release: the `main` merge (approval per SHA), the tag, the PyPI publish (`publish.yml`),
  and any change to a goal, a fact or acceptance.

## Releases

| Release | Theme | Scope (todo ids) | Acceptance beyond the shared gates | Depends on | Owner-reserved beyond the default |
|---|---|---|---|---|---|
| **0.5.18** (RC in flight) | Numerical reliability patch | B1 to B8 repairs (`tests/test_p0_numerical_reliability.py`), bundled consumer skills, `optax_adamw` / AGSDR Optax transform, LIF helpers, `simulate_adex_chunks`, G-6 met, G-7 wave 1 | RC hosted run green on all legs; RC fixes merged back to `dev`; wheel consumer check in both profiles | RC 3.11 failure resolved (D7) | R1: publish 0.5.18 at the RC SHA |
| **0.5.19** | Consumer-first field physics and replication carry-over | `task-0518-field` (LANSA rank 1: self/cross spectral `M_L(b)`, calibrated finite-coherence coupling, population conservation); the `dev` extras (Fisher design helper, jansen_rit Configuration route, brunel2000 BRU-E2 at dt=0.1 ms: `task-0518-reps` items 1-2); `task-0518-reps` item 3 (vogels2011 4.13 Hz bound); `task-fisher-flagship-rewire` (optional) | Conservation, reciprocity and PSD tests; jaxfne-research LANSA drops its local copies of these helpers (a consumer test there passes against the wheel); `check_replications.py --check` | 0.5.18 published | None |
| **0.5.20** | Cortical P3 repair (the todo's "v0.5.19" row) | potjans2014, destexhe2009, gsdr2026: repair and re-adjudicate under new or existing preregistrations | Each paper: P6 receipt plus a scored P3, or a bounded negative recorded with its controls; no frozen protocol re-tuned | New P3 preregistrations signed | P3 prereg signatures; reordering vs the todo (R3) |
| **0.5.21** | Execution performance and the JIT tune loop | `task-0518-perf`, `task-post0515-jax-scan-unroll`, `task-post0515-jax-workload-defaults`, `task-0518-optax` (JIT `lax.scan` tune loops, `core.py` slimming), `task-0518-agsdr` only on a consumer request | Declared numerical equivalence CPU/GPU, float32/float64 before any default changes; G-5 cache tests (`tests/test_jit_cache_call_values.py`, `tests/test_v0320_recompilation_guards.py`); GPU receipts on vlix through `suite_lock.py` | None | A changed default, if equivalence is only declared and not bitwise |
| **0.5.22** | Public surface for the consumers | Promote, or document as unsupported, the private entry points jaxfne-research uses (D10: `continuation_state_from_model`, `_signals`, `_construct_adex`/`_construct_lif` constructors); dedupe stored-only parameters and dead shims; jnwb bridge test against jnwb 0.3.x and the 0.4.0 candidate | jaxfne-research private-import count falls to 0 or each remaining one is on an explicit allowlist; public-surface contract and API snapshot updated; P-014/P-015 rule holds (no stored-only public parameter) | jaxfne-research and jnwb maintainers agree on the list | Public API additions or deprecations |
| **0.5.23** | Records and docs hygiene | G-7 wave 2 (`task-0518-doc0510`), `task-filebudget` cut 2, warning pruning, `task-r49-visual`, `task-ai-doc` | G-7 checks (`docs/` and `mkdocs.yml` free of pre-0.5.10 pages; relocations indexed in jaxfne-research); `check_record_integrity.py --check` | R4 (pinned relocation policy) | R4; cut-2 preconditions (O-0511) |
| **0.5.24** | Remaining replications and G-2 | caminos-cellrep (G-2: P6 v2 PASS), izhikevich2003 ledger, hh-at01, pcl-fig2; signed P3 for lee2025, mazzoni2015, mejias2016 if Hamm signs | `RESULT_P6.md` v2 PASS for CAMINOS; each paper scored or bounded; dashboard regenerated (G-4) | P3 signatures | P3 signatures |
| **0.5.25** | 0.6.0 readiness candidate (no new features) | Atlas reduction matrix, source-field approximation validation, fresh-clone reproducibility, cross-backend performance, W6 agent-utility benchmark (from the todo's pre-0.6.0 section) | Fresh-clone figure build passes; the 0.6.0 readiness criteria are not yet defined and are set by ruling R8 before this release opens | 0.5.19 to 0.5.24 | Whether 0.5.25 is the last 0.5.x (R8) |

The paper track (G-0, `task-c1-claims` to `task-c12-arxiv`, F8, S15) runs beside these releases and is not tied
to a version, except C2 (refreeze at the paper tag) and C9 (reproducibility), which need R6. `task-fig05-macos` and
`task-mac-validation` stay blocked on Mac access; `task-match-py311` stays blocked on a local Python 3.11.

## Rulings needed (ranked)

1. **R1** Publish 0.5.18 from the RC SHA once its hosted run is green; its scope is the RC content, with the `dev`
   extras moving to 0.5.19.
2. **R2** Posture: `active` for this roadmap (recommended), or keep `maintenance_only` and treat this file as a
   plan only.
3. **R3** Accept this order. The change from the todo: consumer field work (0.5.19) goes ahead of cortical P3
   repair (0.5.20), because LANSA ranks it first and it needs no signature.
4. **R4** Ruled 2026-12-24: the pinned records stay in jaxfne (closes O-0518-DOC0510).
5. **R5** Ruled 2026-12-20: `jnwb >= latest` and `jaxfne >= latest`; floors track each latest PyPI release.
6. **R6** The arXiv baseline: stay on v0.5.15, or refreeze at a later tag (decides C2/C9 and D9).
7. **R7** P3 preregistration signatures (lee2025, mazzoni2015, mejias2016 now; potjans2014, destexhe2009 and
   gsdr2026 before 0.5.20).
8. **R8** Whether 0.5.25 closes 0.5.x and opens 0.6.0 review.
9. **R9** A local Python 3.11 (needs sudo or uv) for `task-match-py311`.
