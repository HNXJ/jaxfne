# `artifacts/memory.md` — jaxfne agent orientation (durable facts only)

<!-- Every backticked repo path and `jaxfne.*` symbol here is resolved by
tests/test_memory_brief.py; keep SHAs, versions, counts and status out; CI run ids are allowed as evidence ids. -->

> Read first. Mutable state: `artifacts/todo_stack.md`. Stable facts: `artifacts/fact_stack.md`. Procedure: `artifacts/control/skills/`. Rules: `artifacts/AGENTS.md`. Verified failure lessons: §10. Import: `import jaxfne as jtfne` (`README.md`).

## 1. What jaxfne is

- JAX package for Tensor-Field Neural Equations (TFNE): a containment and composition model for neural models at several resolutions, not one prescribed biophysical equation (`artifacts/AGENTS.md`, `README.md`).
- Scientific grammar: `Emitter -> Source -> Field -> Probe -> Objective -> Optimizer -> Manifest`. Execution grammar: `CircuitSpec -> construct -> Model -> simulate -> Signals`.
- Factor at specification time, flatten at execution time; biological identity, topology, signs and parameter ownership survive compilation.
- Internal quantities stay relative; absolute units come only from explicit calibration transforms (`docs/theory/doctrine/relative_quantity_grammar.md`).
- Evidence vocabulary: SPECIFIED / IMPLEMENTED / TESTED / OBSERVED. Failed prospective receipts are preserved, never tuned post hoc.

## 2. Repository map (paths present in this tree)

| Path | Purpose |
|---|---|
| `jaxfne/` | Package (§3) |
| `tests/` | Verification; `_numeric_gates.py` holds shared numeric helpers |
| `scripts/` | Gates, audits, generators, runners (§6) |
| `artifacts/` | Project state, evidence, programme records (§7) |
| `docs/` | Published docs (mkdocs strict); `docs/theory/doctrine/` holds canonical math |
| `examples/` | Release-smoked scripts |
| `.github/workflows/` | Hosted CI only toward a PyPI release (Hamm 2026-11-28): `release_ci.yml`, the one test workflow (main push/PR, dispatch); `dashboard.yml` (gh-pages, main push); `macroscope-trigger.yml` (main PRs); `publish.yml`. Enabled state: `gh api repos/HNXJ/jaxfne/actions/workflows` |
| `artifacts/programme/`, `artifacts/atlas/` | Receipts, `atlas_coverage.json`, `claim_ledger_055.md`; Atlas assays `at*.py`, results in `artifacts/atlas/results/` |
| `artifacts/control/skills/`, `artifacts/release/` | Canonical `jaxfne-*` skills; release receipts, `current_release_authorities.json` |
| `scripts/run_test_gate.py` | Source of truth for gates `dev`, `broad`, `release`, `rc`, `publication` |
| `scripts/harness/sync_skills.py --update --manifest` | Canonical skills → mirrors (the only sanctioned edit→sync flow) |

- Markers (`pyproject.toml`): `slow`, `notebook`, `release`. Dev gate modules: `scripts/run_test_gate.py:DEV_PYTEST_TARGETS`.
- Surface pins: `tests/test_public_surface_contract_v0413.py`, `tests/test_public_api_snapshot_v034.py`. Gate hierarchy: `tests/test_release_gate_hierarchy.py`.

## 3. Package map

Tiers per `jaxfne/public_surface.py`, which owns the full name list: CANONICAL, ADVANCED (reachable, not in `__all__`), COMPATIBILITY, EXPERIMENTAL_INTERNAL.

| Module | Responsibility | Main entry points |
|---|---|---|
| `jaxfne` (root, CANONICAL) | CircuitSpec → Model → Signals | `configuration`, `construct`, `simulate`, `connect`, `compute_fields`, `manifest`, `run_continuation` |
| `jaxfne.neuronal_tensor` | Preferred CircuitSpec form | `NeuronalTensor`, `Area`, `Layer`, `NeuronType`, `load_canonical_neuronal_tensor` |
| `jaxfne.tfne` (ADVANCED) | Spec-language compiler | module `tfne` (parse, resolve, realize inside) |
| `jaxfne.jdna` | Development genome → tensor | `PseudoGenome`, `develop`, `load_canonical_pseudogenome` |
| `jaxfne.emitters` (kernels ADVANCED) | Neural dynamics | `Emitter`, `IzhikevichEmitter`, `standard_receptor_specs` |
| `jaxfne.fields` | Sources → fields → probes | `construct_source_tensor`, `project_laminar_sources`, `probe_laminar_modes` |
| `jaxfne.connectivity` | Connection compilation | `compile_connection_rules`, `ConnectionCompileResult` |
| `jaxfne.builders` + `jaxfne.presets` | Column and area construction | `build_laminar_column`, `build_multi_area_columns`, `CELL_TYPE_PRESETS` |
| `jaxfne.optim` | Tuning optimizers | `agsdr`, `gsgd`, `random_search`, `OptimizerSpec` |
| `jaxfne.paradigm` | Stimulus paradigms | `Paradigm`, `omission_oddball_paradigm` (root: `standard_visual_omission`) |
| `jaxfne.io` | Evidence I/O | `save_receipt`, `config_hash`, `sha256_file` |
| `jaxfne._pipeline` | State and continuation | `DynamicState`, `checkpoint_state`, `restore_state` |
| `jaxfne.vis` (lazy) | View-only panels | `plot_raster`; `jaxfne.vis.atlas_suite` is the 7-panel Atlas contract |

## 4. Core workflow

```python
import jaxfne as jtfne
jtfne.enable_x64()  # before array construction, for float64
tensor  = jtfne.load_canonical_neuronal_tensor("canonical-v1-column-1000n")
runtime = jtfne.RuntimeConfiguration(seed=0, duration_ms=1000.0, dt_ms=0.5)
model   = jtfne.construct(tensor, runtime)
signals = jtfne.simulate(model)  # inherits duration/dt/seed from runtime
```

- `Configuration` is the compatibility path (`docs/start/quickstart.md`). HDP: `RuntimeConfig(enable_hdp=True, hdp_params={...})` to `simulate`. STDP is separate: `run_stdp_stream`.
- Continuation: `checkpoint_state` / `restore_state` / `run_continuation`; chunked ≡ continuous, bit-exact, delays in flight included.

## 5. Key concepts

- **NeuronalTensor**: preferred CircuitSpec (`Area → Layer → NeuronType`, `InterConnection`, `AreaConnection`); canonical genomes in `jaxfne/configs/`. **Configuration**: fluent compatibility builder.
- **source** `Q` is derived from executed activity `X`. **field** `Φ(r,t)` is a proxy solve (`conductivity="proxy"`), never calibrated unless validated. **probe** refuses invented contacts unless opted in.
- **H / RBS, RBD, HDP, W**: relative biophysical state is a dependency container, not one homeostatic scalar; RBD is dynamics of H (fixed W is valid); HDP is per-rule plasticity `dΘ/dt`. Sources: `artifacts/fact_stack.md`, `docs/theory/doctrine/rbs_rbd_hdp.md`.
- **connect / JDNA**: `connect()` composes areas; `develop(G, seed)` completes a PseudoGenome under the TFNE constraint.
- **Atlas AT-01…AT-10**: canonical simulations from `artifacts/project_sources/8_atlas.md`. AT-10 is the 20-area system; its registry id is `AT-10-N20`.
- **OMITTED / REFUSED**: absent or refused quantities are shown as sentinels, never synthesized (`jaxfne/vis/atlas_suite.py`).
- **Calibration levels**: CALIBRATED ≠ REDUCED_PHYSICAL ≠ RELATIVE_PROXY; live fields carry `physical_amplitude_calibrated=False`.

## 6. Verification

- Gates: `dev` (curated architecture), `broad` (`-m "not slow"`), `release` (broad + slow + notebook + strict docs + examples), `rc` (release + parity, build, twine, isolated smoke, attestation). Run them with `python scripts/run_test_gate.py <gate>` (aliases in `Makefile`).
- Release CI (`release_ci.yml`, Ubuntu): `static-docs` (3.11) → `release-test` (3.11, 3.15; examples on 3.11) → `release-build`; `paper-lanes` and `publication` on push and dispatch; `release-gate` (always runs, needs all five) is the one required check. `dev` passes `run_test_gate.py broad` locally; no hosted run on dev.
- Run environment (vlix Ubuntu host): `/home/hamm/.venvs/jaxfne/bin/python` (jax CUDA + pytest). Tests and small runs set `JAX_PLATFORMS=cpu`; GPU runs set `XLA_PYTHON_CLIENT_PREALLOCATE=false` with backend and dtype recorded in the manifest.
- Attestations and JUnit land gitignored in `artifacts/attestations/`; a tracked attestation changes the attested SHA. Docs policy: `docs/reference/project/ci_policy.md`.

## 7. Project state and control files

Roles and edit rules: `artifacts/AGENTS.md` (Project control). Coverage rows: `artifacts/programme/coverage/atlas_coverage.json`, checked by `scripts/check_atlas_coverage.py`.

## 8. Conventions and pitfalls

- Dtypes: `float32` default; `float64` only with x64 enabled before array construction (`jaxfne/_runtime_config.py:_ALLOWED_DTYPES`).
- Units: time in ms; doc atlases use binary-exact `dt_ms=0.5`. Delay realizes as `round(delay_ms / dt_ms)` steps; a positive delay rounding to 0 steps is refused.
- Configured ≠ realized ≠ executed ≠ effective: inspect each stage; equal counts or names are too weak; perturbations must be asymmetric.
- Frozen: `artifacts/publication/frozen_manifest.json` files, frozen etude bundles (`scripts/gate_etude_no_resim.py`), write-once Atlas outputs.
- Docs currency (Hamm 2026-10-12; Goal `G-7`, 2026-12-17): `jaxfne` docs cover `0.5.10+` work; pre-`0.5.10` tutorials, suites, and release snapshots were relocated verbatim to `HNXJ/jaxfne-research/docs/archive_jaxfne_pre0510/`, while remaining `0.4.x` études/protocols sit under the top-level Archive nav section without "Archive:" title prefixes. Prose states what a thing is: no "X, not Y" or "X, never Y" (gate: `tests/test_public_docs_hygiene.py`).
- Public surface: tiers owned by `jaxfne/public_surface.py`; regenerate pins with `scripts/generate_public_surface_contract.py`; check CI on the pushed SHA after any export change.

## 9. Where to look first

| Task | Read first |
|---|---|
| Build and run a model | `docs/start/quickstart.md`, `docs/guides/grammar/configuration_grammar.md`, `docs/reference/api/core/core.md` |
| NeuronalTensor, canonical genomes | `jaxfne/neuronal_tensor.py`, `jaxfne/configs/`, `docs/guides/grammar/jdna.md` |
| TFNE program → execution | `jaxfne/tfne.py`, `docs/theory/doctrine/tfne_algebra.md`, `tests/test_tfne_execution.py` |
| Plasticity (HDP, RBD) | `docs/guides/state/hdp.md`, `jaxfne/hdp_rule.py`, `jaxfne/hdp_network.py` |
| Fields, probes, calibration | `docs/guides/state/calibration.md`, `jaxfne/fields/`, `docs/reference/api/readout/fields.md` |
| Visualize (never simulate in vis) | `docs/guides/interop/atlas_suite.md`, `jaxfne/vis/atlas_suite.py` |
| Atlas simulation or gap row | `artifacts/project_sources/8_atlas.md`, `artifacts/programme/coverage/atlas_coverage.json`, `artifacts/atlas/at*.py` |
| Numeric mismatch, dtype, determinism | `tests/_numeric_gates.py`, `jaxfne/util.py`, §10 |

## 10. Verified reusable lessons

Each entry: trigger → repair, then cause, evidence (by ID; SHAs and counts are in git history) and scope. Global rules are not repeated here.

- Gate passes locally, fails on a CI fresh clone (a governed doc cites a gitignored path) → mark it `<!-- optional -->` or allowlist it as `generated_skill_refs` in `scripts/doc_code_integrity_allowlist.json`. Seen twice (scratch/ 2026-10, `artifacts/_temp/` 2026-10-26); since then `check_agent_refs.py` resolves through git, so the local run fails the same way. [harness]
- Untracking files that become build products (ignored copies stay on disk and keep every local gate green) → run the broad gate in a fresh `git clone` of the commit before pushing; a check of "the file exists" becomes a check against the tracked registry; mkdocs `--strict` does fail on markdown links to absent HTML (a raw-HTML-only probe misled). Evidence: R2 step 4, gallery collector and strict build, both caught before push. [docs/harness]
- Freshness test compares generated text built from `inspect.signature` reprs → render each annotation in the generator (`_ann` in `scripts/generate_operator_inventory.py`); typing reprs (ForwardRef, Union) differ across the CI Python matrix, so a pass on the local interpreter proves nothing for the oldest one. Evidence: release CI 46585946381. [harness]
- A fresh-clone gate passes because a test module skips (`importorskip("mkdocs")`: the jax venv has no mkdocs) → run each skipping module under an interpreter that has its dependency, in the fresh clone. Evidence: a release CI run failed 2 `test_mkdocs_atlas_stubs.py` tests whose fixtures took "built" atlas files from disk; the fixtures now write them under `tmp_path`. [harness]
- Conjunctive abs+rel freeze is unsatisfiable (the abs leg demands sub-ulp agreement) → freeze in allclose form (abs governs near zero only) in `tests/_numeric_gates.py`; keep the original FAIL immutable; record the human adjudication. [harness]
- Shared helper upcasts float32 sim data to float64 (`np.asarray(x, dtype=float)`) and changes committed figures → preserve input dtype; verify by a normalized figure diff (expect stamp-only bytes). [vis]
- Large-file edit yields a diff far bigger than intended (exact-oldString edits; formatter churn) → re-read each edited region; check `git diff --stat`; unattributed reflow gets a P-ID until proven harmless. Evidence: P-004, P-008. [jaxfne]
- PowerShell ParserError or silent wrong results (no unix aliases; inline `$env:X='v';`, `?` in URLs) → Select-String, Select-Object, Get-ChildItem; single-purpose calls; complex quoting in a temp `.py` file. [Windows host]
- `dt_ms=0.1` atlas builds fail `INVALID_TIME_GRID` (float32 grid drift) → binary-exact `dt_ms=0.5` for doc atlases; label the actual dt. [docs/vis]
- Regenerated Plotly HTML differs byte-wise (random div UUIDs) → treat UUID-only diffs as identical; verify via manifest sha and linkcheck. [docs/vis]
- Frozen etude trajectories do not reproduce on the tip tree (V_m and Q float hashes drift; JAX version unrecorded) → two tiers: hash, else claims (spikes and geometry exact; floats within 1e-3); record JAX and lib versions (P-003). [etudes]
- Local gates pass while CI goes red (local py3.14 Windows with no-viz split; CI py3.11 Ubuntu with viz; POSIX tests skip locally) → read each push's CI result on the exact SHA (public Actions API) before the next step; fix forward; never create a GitHub Release from a red commit. [Windows host / release/CI]
- Docs build green, docs lie about the API → `scripts/audit_doc_code_integrity.py` is a permanent gate family in broad, release and rc, with an explicit ci.yml step. Evidence: P-006. [harness]
- Bounded subagent work leaves partial tree state (overlap, interruption) → disjoint file sets per worker; after an interruption run `git status` and the gate battery first; workers never commit or push. [jaxfne]
- A pre-existing `git stash list` entry → never bare-pop (it takes the top entry whatever its owner). A mistaken pop: `git reset --hard HEAD` (only on Hamm's instruction) recovers only if the tree is sealed and pushed (verify HEAD == origin/dev, clean status). Evidence: P-008. [git]
- Scripted patch over many files reports success per file (success proves only that the script ran) → each edit carries machine-checkable postconditions; a rerun reports zero changes; verify by `git diff --stat` and a whole-tree check. Evidence: P-025. [scripted edits]
- Bit-exact float hash pinned across CI legs flips on another runner (float32 reductions carry ~2e-6 relative rounding) → pin only exact passthroughs; for reduction and matmul leaves use twin-equality plus numpy-float64 agreement with a stated margin; name unproven leaves as watch items. [tests/CI]
- ruff E402 after a `sys.path` guard → ruff exempts only a bare `sys.path.insert(0, str(Path(__file__).resolve().parents[N]))`; parse gh JSON in pwsh with `ConvertFrom-Json`; pass `-R HNXJ/jaxfne.git` to gh outside the repo. Evidence: P-025. [Windows host]
- jchat claim stays on the board after a release post (another item id, or the command's `[release]` prefix repeated) → start the release text with the bare item id, verbatim from the claim; verify with `claims`. [jchat]
- A refusal test passes while the guarded entry point stays callable (helper-only tests miss the call-site mutant) → ship an end-to-end test through the public entry point with registry-valid names; kill the check body and the call site. [tests]
- A measured compatibility table transposed on re-reading → re-read the axis labels; cross-check each cell against the tests that pin it; the suite is the arbiter. [tests]
- PR merge BLOCKED with all checks green (protect-main requires resolved review threads) → if the code does what the authorized task specified, rebut with the stack item and invariant, then resolve; verify via a GraphQL `reviewThreads` query (comment node ids are not thread ids). [git/CI]
- Assuming `gh` is unauthenticated, from an old note → run `gh auth status`; the live keyring login (HNXJ) lets PR create, merge and checks work; trust the live result. Evidence: PRs created, watched, merged. [git/CI]
- Pushing a merge to main as for dev → dev pushes bypass the rules; main is PR-only with required checks and no bypass for this identity (GH013); merge to main only through `gh pr create` and `gh pr merge`. [git/CI]
- Coverage `evidence` written as a note (the gate parses one existing path) → keep it a bare existing path; put runs, SHAs and reasoning in the stack decision. [harness]
- Null metadata in a generated Atlas manifest (`sha256` covers panels only) → fill only values certain from elsewhere (dev seed, write-once genome sha); verify a fields-only diff; never touch panels. [atlas]
- New docs page quotes paper titles with discouraged words; local check read through `| tail` (exit code of `tail`) → run every ci.yml pre-test gate alone with `rc=$?` before a docs push; allowlist exact title phrases only. Evidence: CI Fast red on the references page, fixed forward. [docs/CI]
- Wording sweep over docs passes its gate, then the suite fails (a test reruns a generator that rewrites a docs page with the old text) → grep `scripts/` for the swept phrases and fix the generator in the same commit; search line-final variants too (`with no$`). Evidence: figures_1_7 cross-audit summary. [docs]
- State-only push adds a tracked file under `artifacts/` (CI Fast skips the root-layout test; one push broke it locally) → run `tests/test_artifacts_root_layout.py` before pushing; a new root file needs an allowlist entry with a reason. [state]
- Chart data regenerated, broad gate green, Dashboard workflow red (it runs `build_dashboard_figures.py --check`; broad does not) → after any change under `dashboard/data/` run `python scripts/build_dashboard_figures.py --check` before pushing (the broad gate does not run it; the Dashboard workflow does, after the push). Evidence: a Dashboard run went red on the chart-data commit. [dashboard/CI]
- Lines inserted above a listed violation in an etude file; the tests passed, then the broad gate's report stage failed (`check_replications.py --check`: unlisted 1, stale 1; T-96, 2026-11-19) because `scripts/replication_known_violations.json` keys S1 entries by line number → after editing any file named in that list, run `python scripts/check_replications.py --check` before the gate and move the entry's line. [gates]
- Worker lanes integrated on their own test suites; the broad gate then stopped three times (2026-11-01): ruff F841 in `jaxfne/`, ruff E402 in a new test, a stale `docs/reference/errors.md` after new raise sites → every write packet that touches `jaxfne/` or `tests/` lists `python scripts/run_test_gate.py report` and `python scripts/generate_errors_index.py --check` in its acceptance, and the dispatcher reruns both before the cherry-pick. [workers]
- A write packet named the module holding `Simulation` from memory (`_config.py`; it is `_signals.py`) and left out
  the consumption gate every `Simulation` field needs → Muse stopped blocked, a run lost (lane adexb, 2026-11-01) →
  before a packet, `grep -n "class <Name>"` for each class the spec changes, and grep `tests/` for gates that
  enumerate its fields; put both files in the write set. [workers]
- A replication packet lets a worker read the authors' code → it imported and ran it (GSDR lane 4c, `compute_kappa`) → every replication packet says "read the authors' code as text only; never import or run it"; references are computed by hand in a test. Evidence: GSDR CALIBRATION.md breach record. [replications]
- A lane adds optional fields to tensor dataclasses and its packet gate passes → pinned identity and phenotype hashes still shift (fields serialized at defaults; caught only by the broad gate at integration, 2026-10-14) → `NeuronalTensor.to_dict` writes optional fields only when set; packets touching serialized classes run `tests/test_readme_atlas_pin.py` and `tests/test_jdna_area_rules_055.py`. [tensor]
- The CI-idle check and the push in one command (the push ran while CI (Release & Scheduled) on the previous SHA was in progress, 2026-10-14) → run `gh run list` alone, read every status, push in a separate command only when none is `in_progress`. [git/CI]
- A fix-forward after a broad gate changes a lane test and only that lane is rerun before the push → the replication audit (`check_replications.py --check`, inside the report gate and CI Fast) flagged a new S1 and dev went red (2026-10-20) → after any change under `artifacts/etudes/`, run `python scripts/run_test_gate.py report` (fail_count 0) before pushing. [replications/CI]
- Release CI's newest-Python leg resolves the newest jax (0.11.2 on 2026-10-26, against 0.10.x locally and on 3.11) and a scorer's stored float32 residual moves two ulps → a noise floor sits at or above the residual's rounding scale (for a central difference, eps32 * |loss| / h), never a fixed fraction under it; dispatch Release CI on dev after any new scorer, before the candidate day. Evidence: run 40262604219, `score_numerics_checks.py`. Second case: a jit-vs-eager V check at atol 1e-4 failed on jax 0.11 (0.014 mV near threshold, run 40450227892); compare jit against eager relative to the effect the test probes, and dispatch Release CI after any new jit or dtype comparison. [release/CI]
- A worker sets `--basetemp` to its own scratch folder → pytest deletes the basetemp target at start, with the receipts in it (lane L8, 2026-10-26) → packets name a fresh `--basetemp <scratch>/pt_<run>` per run, beside the receipts folder. [tests/packets]
- A prereg draft written in place over the pinned template (Potjans P3, 2026-10-26) → `check_record_integrity.py --check` fails the broad gate (changed-record) → a new version is a new file beside the template (`prereg/P3_v2.md`), pinned with `--add`; never edit a path containing "prereg". [replications]
- A cherry-pick into the main tree while the broad gate reads it (2026-10-26) → the gate result covers neither commit; stop and rerun it on the new head → never write into a tree a gate is reading; wait for the summary line. [git/tests]
- Release CI fails a test the local xdist gate passes (single-process order lets an earlier test leave a rule in the process-global HDP registry; run 40433612421) → reproduce with `-p no:xdist` in CI order; a test that enumerates a registry calls the owner's filter instead of a copy. [tests/CI]
- Release version bump → the canonical atlas records the version that built it (`test_canonical_manifest_provenance`), the public surface contract states the version, and the new changelog section must hold zero ghost and adverb lint hits (older sections sit at the limits) → regenerate and promote the atlas, edit the contract line, and count lint hits per section before the broad gate. [release]
- A multi-segment pilot run from the main tree while the keeper commits (Vogels B8, 2026-10-31) → segment B read a new HEAD and the one-SHA-per-directory guard refused it after segment A had run → launch every run longer than a few minutes from a `--shared` clone checked out at a fixed commit. [replications/runs]
- Sizing a CPU fan-out for GPU-bound runs (2026-11-01) → one CAMINOS O-83 run (3 s, SOM 0 and 90 %) took 48 min on WSL CPU at 4.7 cores despite single-thread XLA/BLAS flags (1.9 GB), so per simulated second the CPU loses to the GPU even across 24 cores → time one small case on CPU before fanning out; keep CAMINOS on the GPU; the fan-out runner suits CPU-light jobs only. [runs]
- Hand-counted `budget_files` bumps across a run of commits (2026-11-02) → one new result file went uncounted and the broad gate stopped 10 s in on `check_tree_size.py` → after any commit that adds a tracked file, run `python scripts/check_tree_size.py --check` before the next commit. [tree]
- A dashboard stage change (Potjans and Vogels to P3) tested with `-k dashboard` → `tests/test_replications_page.py` requires the same stage in `REPLICATIONS.md` and the lane's `CALIBRATION.md` Status line and failed only in the broad gate (2026-11-02) → a stage change in `dashboard/sources.json` updates both files in the same commit and runs `tests/test_replications_page.py`. [dashboard]
- The rc gate run in a `git clone --shared` (2026-11-02) → `gh run list` cannot map a local-path origin to GitHub, Release CI reuse turns off, and `check_junit_parity.py` fails after 90 min of local sweeps → `git remote set-url origin git@github.com:hnxj/jaxfne.git` in the clone before `run_test_gate.py rc`. [release]
- CI read on one workflow only (Release CI run 41488687157 success, 2026-11-02) while CI (Fast) on the same SHA had failed (`paper-lanes`: a new PCL core-arm test without `importorskip("numba")`) → before calling a SHA green, list every workflow run on it (`gh run list --branch dev --json workflowName,headSha,conclusion`). [CI]
- A preset carrying its own v equation (P-054 class-1 VIP and I) keyed on the label alone (2026-11-02) → the Izhikevich 2003 and E1 lanes label inhibitory cells `I` with their own a, b, c, d and ran the class-1 equation (first P-054 broad gate) → the equation follows the realized a, b, c, d (`refresh_v_coefs` after every override path). [science/emitters]
- A new file under `artifacts/etudes/meta/` (2026-11-15) → `tests/test_artifacts_root_layout.py` caps each of `etudes/{bundles,theory,jdna,meta}` at 7 entries and the 8th failed the broad gate → before committing any new `artifacts/` file, run `tests/test_artifacts_root_layout.py` and `tests/test_artifacts_tree_degree.py`, and file notes under `artifacts/assurance/` when `etudes/meta` is full.
- A test or script calls `import jaxley` directly (R72, 2026-11-21) → on jaxley 0.13.0 the `jnp.clip(a_max=)` shim is in force only if an earlier test went through `require_jaxley`, so the file fails alone and passes in the suite → get jaxley from `jaxfne.bridges.require_jaxley()`, and test a jaxley change alone on jaxley 0.13.0. [tests/jaxley]
- A pushed `_temp_*` branch needed dev's new tip (P-058, 2026-11-21) → it was rebased and pushed with `--force-with-lease`, a force-push the contract forbids without an instruction (the old tip's content survived in the rebased commit) → merge dev into the branch, or push the rebased commit under a new `_temp_` name. [git]
- `git worktree prune` run from vlix on the dual-boot checkout `/mnt/e/repos/jaxfne` (2026-11-24) → the `.git` is shared with Windows, a worktree registered as `D:/tmp/...` reads "prunable" from Linux, and prune deleted its admin entry (its commit stayed reachable from branches) → never `git worktree prune` here; remove only your own worktree with `git worktree remove <path>`. On ntfs3 that remove leaves a few tracked test files behind: `cmp` them against the tree, then `rm -r`. [git/host]
- Second tree-size miss (R46 added a test file, merged on the docs gate alone, dev at 2826 > `budget_files` 2825, 2026-11-24) → the docs gate now runs `tree_size_audit` (`tests/test_gate_docs.py::test_docs_gate_runs_the_tree_size_check`). [tree]
- Third tree-size miss (116 files added under tests/ after v0.5.20, mostly one small guard file per module; dev at 3224 > `budget_files` 3118, 2027-01-01) → 146 files were merged into 31 by topic (issue #161) → add a new guard test to the file of its topic, such as `tests/test_fields_guards.py` or `tests/test_scripts_guards.py`, not to a new file. [tree]
- A worker appended a follow-up to a dated audit file (R49, 2026-11-24) → every path with a date is a pinned record, and `check_record_integrity.py --check` failed in the broad gate after the merge to dev → a packet that names a dated file is read-only for it; follow-ups go to a live file (plan §8, `ISSUE_LOG.md`), and a lane touching `artifacts/` runs `scripts/check_record_integrity.py --check` before merge. [records]
- Broad gate on vlix (GPU, 2026-11-25) hung 9.5 h with no output: 12 xdist workers each preallocated 75% of GPU memory (one held 12152 MiB, the rest about 168 MiB), and the run filled the `/tmp` quota, which broke every shell command → `run_test_gate.py` defaults `JAX_PLATFORMS=cpu` and `XLA_PYTHON_CLIENT_PREALLOCATE=false` for pytest and caps each step (`JAXFNE_GATE_STEP_TIMEOUT_S`, 3600 s; CPU broad pytest took 488 s); run suites with `TMPDIR` off `/tmp` and a stall check on the log. Two exact-equality tests fail on GPU and pass on CPU (task-gpunondet). [gate/host]
- Worker packets asked for a findings file `report_*.md` (2026-11-25, twice) → the jarness `worker` definition says "write no findings file", so one worker stopped and one skipped the file → a worker packet asks for the table in the reply (raise the word cap) and for raw outputs as data files; never a findings .md. [agents]
- A CPU-pinned hash or exact value failed on GPU (task-gpunondet, 2026-11-25) → the pin records XLA:CPU jit codegen (CPU jit differs from sequential float32 in 7/8 Izhikevich cells) and jit constant folding of exp/sqrt, so it is a regression pin for its backend, not a reference value → state the recording backend beside a new pin; check cross-backend agreement at a measured bound. [numerics]
- A commit chained after a failed Write of its message file (2026-11-25, the `_noise_coef` state commit) → `git commit -F` read the previous commit's message, and the push went out under the wrong subject → one message file per commit with a fresh name, written in its own call, and the commit only after that call succeeds; a state or memory edit runs `scripts/harness/check_memory_hygiene.py` too (the docs gate does not, and short SHAs here fail the broad gate). [git]
- A workflow matrix edit (3.15 leg, 2026-11-28) pushed after a hosted run alone → two workflow-pinning tests failed that hosted CI on dev never ran (paper-lanes matrix equality, the declared-versions test) → after any `.github/` edit run `tests/test_release_gate_hierarchy.py` and `tests/test_run_test_gate_stamp_reuse.py` locally before the push. [ci]
- A new `raise ValueError` (P-069, 2026-11-28) pushed on targeted tests and a hosted run → `docs/reference/errors.md` went stale and `tests/test_generate_errors_index.py` failed in the next broad gate → a commit that adds or rewords a raise runs `scripts/generate_errors_index.py --check`; code reaches dev only after the local broad gate (Hamm 2026-11-28). Recurred 2026-11-29 (P-067); `errors_index` is now enforced in `AUDIT_STEPS` / `DEV_AUDIT_FAMILIES` (`gate_dev`, `gate_report`, `gate_broad` preflight). [ci]
- A state stamp pushed before its non-writer read (2026-11-29) → the read found the stamp named a later commit than the one the broad gate and review covered, and an "every N1e4 cell" claim the estimates do not support → a state commit gets its diff read before the push, and a stamp names the SHA each gate and review actually ran on. [state]
- A commit SHA typed or assembled by hand in a command (2026-12-01, twice: a gate launch on a real 8-character prefix with an invented suffix failed at checkout after waiting on the suite lock; a `dev` push refspec built from a wrong prefix was rejected) → both failed safely, a valid wrong object would not have → every SHA reaches a command through `SHA=$(git rev-parse <ref>)`, and a gate's result counts only after its log's clone HEAD line is read. [git]
- A reader survey for a file cut matched full paths and missed basenames cited under pre-move paths (2026-12-01, cut 3: 10 of 60 receipts were still named by archive records) → the cut's own name search stopped it → before removing or batching files, `git grep -F -f <basenames>` over the tree outside their folder; files any tracked file names stay. [tree]
- An unbounded multi-cell CUDA scaling script ran inside one worker without per-cell timeouts (2026-12-05, `large_n_herrera_feasibility` receipt) → a single dense-edge scatter cell stalled the shared GPU with VRAM pinned until killed → run every GPU or large-network benchmark cell in its own subprocess with an explicit timeout, stream each cell result immediately, and check nvidia-smi after any timeout or cancellation to confirm GPU memory reclamation. [runs/gpu]
- Authorized, reversible, checkable remediation work left half-finished behind unnecessary middle-step confirmations → execute all known executable items end-to-end through broad/GPU verification and independent audit, stopping only at a peak checkpoint where remaining items are owner-only decisions. [harness]
- The broad gate died with exit 143 under a 40 GiB lock budget with 8 xdist workers (2026-12-21); `journalctl --user` named an oom-kill in its own scope, not another agent → run it with `PYTEST_XDIST_AUTO_NUM_WORKERS=6`, which peaked at 46 to 50 GiB, under a 64 GiB budget, and read the scope's journal before blaming a neighbour. [gate/host]
- The first growth ladder passed every check while inhibition did almost nothing and the hierarchy ran at 90 to 125 Hz (2026-12-21) → its checks asked only whether cells fired → fix effect-size and runaway bounds before tuning, and compare each pathway with a control that keeps the same edges and mutes one gain. [jdna/science]
- A genome grown by an area lost synaptic strength without any error, since an edge weighs `w_mech / sqrt(N)` over the whole network (2026-12-21) → when a circuit is extended, compare the original part with the original alone, edge by edge, before reading its rates. [jdna/numerics]
- A control that could not fail (2026-12-21, twice): five canonical `lif` cases met criteria 1 to 3 in held-out run 2 although the size of their weights had no effect (only the divergence check added in that run failed them), and a null with the refractory term off showed no effect because the delay equalled the firing period → each case must show that its control diverges, and a null must first be shown to respond in a case with a known answer. [jdna/numerics]
- A probe read `simulate_lif_edge(...)["V"]` as the trace (2026-12-21); it is the final state, the trace is `V_mV` under `record_v=True` → check a returned array's shape before comparing runs. [numerics]
- Every test of a new gain declared the value it scales, so two planted defects on undeclared values passed all 20 tests while the shipped genome declares none (2026-12-21, found by the reviewer) → test a new factor on the shipped genome's own form: undeclared fields and more than one layer. [jdna/tests]
- A new early refusal hid an existing one and failed the broad gate (2026-12-21); targeted tests and the reviewer had both missed `tests/test_geometry_radius_rotation.py`, which had itself passed on an unrelated refusal → before adding a refusal, `grep` the feature's name across `tests/` and run every file that hits. [tests/construct]
- "The weights are bit-identical, so nothing may differ" was wrong (2026-12-21): the same circuit rounds differently inside a larger array (`V` on `adex` at 4000 cells: 1 ulp at first, 1.14e-5 mV at most) → claim exact equality only between runs of the same array sizes; across sizes compare weights and spikes exactly and voltages within a stated tolerance. [numerics]
- Block-end evaluation integrity, JDNA growth (2026-12-21): criteria were fixed before the code and kept; the held-out inputs were amended twice. The first amendment (a base that could not be built on `adex`, a weaker `lif` drive, a divergence check) was fixed in the script before run 2 but written to the stack while it ran; the second (control power on `lif`, a bounded `rate` regime) was recorded before run 3 but chosen after seeing run 2 on the same seeds. A last run on unused seeds then disproved a claim of exact voltages that the first five seeds, the tests and the reviewer had all supported. Next time record an amendment before launching, and keep unused seeds for the last run. Advancement: corrective (weights kept under growth, one bare crash refused) and evidential (`lif` threshold predicted, then measured); no scientific claim. [jdna/method]
- `bool(jnp.all(jnp.isfinite(x)))` on a fixed array raised `TracerBoolConversionError` whenever the caller ran under `jax.jit` (2026-12-22, shipped in 0.5.17): inside a jitted function every `jnp` operation is traced, fixed inputs included, so an `isinstance(x, Tracer)` test had said "concrete" and the check still failed → judge fixed values under `jax.ensure_compile_time_eval()` or in NumPy (`_asarray_fixed`, `_holds_tracer` in `jaxfne/validation.py`), and test each check once inside a jitted caller whose traced argument is another one. [jax/validation]
- Three more traps of such checks (2026-12-22): under `grad` a tracer carries a value, so `bool(tracer)` works while `float(tracer)` raises; two fixed arrays on different devices are fine as constants inside `jit` and refused by the eager comparison that checks them; a list that holds one traced entry is traced → test each check under `jit`, `grad` and `vmap`, with a list, and with its arrays on two devices. [jax/validation]
- New input checks refused inputs that had run correctly (2026-12-22): per-neuron `alpha`, a 0-d `n` from `np.savez`, a kernel passed as a jit argument; the bit-identity runs had used the standard form of each input alone, and a reviewer with 53 input forms found them → before a check goes in, list the forms that ran (0-d, array, traced, vmapped, reloaded from disk, params written by hand), run each on the base commit, and keep that table as the identity test. [validation/tests]
- The CPU gate and two reviews passed a spectral scale built with `jnp.ldexp`, which is off by one unit in the last place on the GPU in float64 (2026-12-22) → build a power of two by clearing mantissa bits, and run the GPU set before the review, not after it. Two GPU failures were the tests' own: scatter sums differ from run to run there, and `_cache_size()` of a jitted function falls to 0 in a long session; count traces with a counter in the traced function. [gpu/tests]
- Three new tests failed before the fix as planned, but two of them because their model could not be built (2026-12-22) → a red test counts once its message is the defect's own. [tests]
- The changelog was checked against gates that exempt it while `tests/test_public_docs_hygiene.py`, which does read it, failed in the broad gate (2026-12-22) → after editing a public page, `grep` its name across `tests/` and run every test that opens it. [docs/gates]
- The replay test of the source feedback ran on `q = 0`, so a flipped sign and a wrong delay both passed (2026-12-22) → assert that the signal under test is not zero, then plant the defect the test is there to catch. [adex/tests]
- Block-end evaluation integrity, link streams and input checks (2026-12-22): criteria and held-out inputs were fixed before the code; the label rule was amended after a review and before the held-out run, the criteria were not. Seeds 301 to 305 were run once and are used up. The feedback criterion "every run valid before is bit-identical" has three intended exceptions, recorded in the changelog: `record_only` with a lag other than 1, a kernel built for another `n`, and a fixed NaN inside `jit`, which now raise. A fourth is unintended and left: an `ephaptic_field` parameter given by hand as a list that mixes a tracer with a `Fraction` ran before and now raises a bare `TypeError`. Advancement: evidential (appended areas keep earlier links) and corrective (input checks, spectral normalization); no scientific claim. [jdna/method]
- The changelog of the first 0.5.18 candidate said that a fixed input is checked the same way inside `jax.jit` as outside; the tests had used JAX arrays alone, and for NumPy arrays and lists it was false in three functions (2026-12-22). It surfaced after the hosted run, and the candidate was replaced → before a sentence with "any", "every" or "same" goes into the changelog, test it with a NumPy array, a list, a scalar and a JAX array, eagerly and inside `jit`. [validation/docs]
- A GPU comparison with a guessed limit of 1e-6 relative passed one GPU run and failed the next (2026-12-22): repeats of the same call differed by up to 1.3e-6, so it had passed by chance → before setting a GPU tolerance, repeat one call about ten times and set the limit well above the largest difference; when such a test fails, compare repeats of one case with pairs of two cases instead of running it again. [gpu/tests]
