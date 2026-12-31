# CI and Validation Policy

## Gate vocabulary

jaxfne uses four named validation gates. **The executable definitions live in
`scripts/run_test_gate.py`** (Makefile targets mirror them). Documentation
refers to gate names only, and file lists are not duplicated.

| Gate | Command | Scope | Typical wall time |
|------|---------|-------|-------------------|
| **dev** | `make test-dev` | Curated architectural tests + MCCs + compile + docs-language audit | ~1 min |
| **broad** | `make test-broad` | Repository-wide `pytest -m "not slow"` | ~8 min |
| **release** | `make test-release` | Broad + slow tests + strict MkDocs + example scripts | CI / pre-tag |
| **publication** | `make test-publication` | Frozen scientific experiments + artifact validation hooks | Manual |

```bash
make test-dev        # daily development gate
make test-broad      # broad non-slow suite (do not call this the dev gate)
make test-release    # pre-release validation
make test-publication
```

## What each gate runs

See `scripts/run_test_gate.py` for the authoritative step list. Summary:

### dev gate

- `compileall` on `jaxfne`, `tests`, `scripts`
- Curated pytest targets (API smoke, continuation, neuronal tensor, MCC, …) with
  `-m "not slow and not release"`
- `scripts/audit_public_docs_language.py --check`

### broad gate

- `compileall`
- Full `tests/` collection with `-m "not slow"` and standard ignores for the
  two long spectrolaminar projector tests

### release gate

- Everything in **broad**
- `-m "slow and not notebook"` tests
- `-m notebook` tests
- `mkdocs build --strict`
- Release example scripts (`examples/00`–`08` core set)

The three pytest sweeps use the named selectors `BROAD_MARKER_EXPR`,
`SLOW_MARKER_EXPR` and `NOTEBOOK_MARKER_EXPR` in `scripts/run_test_gate.py`, and
together they must be **exhaustive** over the `(slow, notebook)` marker algebra.

This matters because release CI on `main` runs `pytest tests` with no marker
filter. Matching check-family *names* does not prove matching test *sets*: the
gate previously ran only `not slow` and `slow and not notebook`, so the 30 node
ids carrying the `notebook` marker were executed by release CI and never by the
RC gate: every family name lined up while the invariant was broken underneath.
`tests/test_release_gate_hierarchy.py` now checks exhaustiveness mechanically,
and fails if release CI ever gains a marker filter or an `--ignore`, since the
coverage argument depends on release CI selecting everything.

### publication gate

- Frozen-path hashes (`record_integrity`, `harness_integrity`)
- Figures 1–7 re-rendered and compared pixel-for-pixel with their frozen PNGs
  (`publication_equivalence`; render and report under `scratch/publication_gate/`)
- Repository state snapshot

## CI workflows

Hosted CI runs only on the path to a PyPI release. `.github/workflows/release_ci.yml`
is the one test workflow; it triggers on a push or pull request to `main` and on manual
dispatch. `dev` passes `scripts/run_test_gate.py broad` locally.

| Job | Interpreter | Runs |
|-----|-------------|------|
| `static-docs` | 3.11 | compileall, ruff, docs-language, atlas, notebook-grammar and tree-size audits, strict docs build, orphan and doc-code checks, fast-fail repository audits and pytest checks, F3 fidelity fixes |
| `release-test` | 3.11, 3.15 | the full pytest sweep (`-m "not slow"` on a pull request), per-node JUnit (`-rs --junitxml`); examples on 3.11 |
| `paper-lanes` | 3.11 | `run_test_gate.py paper-lanes`; push and dispatch only |
| `release-build` | 3.11 | one build, manifest, twine check, wheel smoke, `release-dist` artifact; needs `static-docs` and `release-test` |
| `publication` | 3.11 | figure lock and the publication gate; push and dispatch only |
| `release-gate` | none | always runs; fails unless every job above passed (paper lanes and publication may skip on a pull request) |

Test jobs install `.[dev,viz,jaxley,jnwb]` (paper lanes: without `viz`) for parity with the
RC gate. On dispatch, F3 checks every commit since the last `v*` tag. The remaining repository
audit families (claim ledger, memory and report hygiene, freeze, vocabulary) run only in the
local `dev`, `broad` and `rc` gates.

## Fail-fast static checks and qualification reuse

### Fail-fast `static-docs` expansion

The `static-docs` job now runs five repository checks and seven targeted pytest modules that
finish in under a minute before `release-test` completes its full suite:

- `scripts/check_record_integrity.py --check`
- `scripts/build_dashboard_data.py --check`
- `scripts/generate_replications_page.py --check`
- `scripts/generate_gallery.py --check`
- `scripts/sync_release_metadata.py`
- `tests/test_public_docs_hygiene.py`, `tests/test_generate_gallery.py`,
  `tests/test_docs_version_alignment.py`, `tests/test_docs_version_currency.py`,
  `tests/test_generate_errors_index.py`, `tests/test_script_repo_root_guard.py`,
  and `tests/test_artifacts_tree_degree.py`

Errors in those surfaces previously required waiting up to ~90 minutes for `release-test` to
report them. `release-test`, `release-build`, and `release-gate` remain unchanged and continue
to execute their full unfiltered checks.

### Proposed `v0.5.21` qualification reuse design

During `v0.5.20` qualification, two pull-request head commits and their corresponding merge
commits produced identical Git tree SHAs:

- `039b7735` and `5cfde2e0` shared tree `43c209fa6a061bb7efe8dc92ede87c5747feb87b`
- `22fe69cc` and `e8f28fb5` shared tree `28d72c0b7986762736b80173335a19e9cbab337d`

For `v0.5.21`, a bounded reuse design can avoid redundant full-suite execution when a merge
commit carries the exact tree already qualified by a green CI run:

1. Compute the merge commit tree SHA and confirm exact equality with the pull-request head tree
   SHA (or the `git merge-tree` result against the base branch).
2. Require a prior successful CI run on that exact tree SHA covering every required job result
   with matching workflow inputs and interpreter matrix.
3. Fall back to full execution whenever tree SHAs differ, prior evidence is incomplete, or any
   verification check fails.
4. Keep `RELEASE_MANIFEST.json` SHA256 verification in `publish.yml` and the required
   `release-gate` check intact on every release commit.

## Truth gates on outputs

All manifests and evaluation reports carry conservative defaults:

| Field | Default |
|-------|---------|
| `physical_amplitude_calibrated` | `False` |
| `claim_level` | `computational_scaffold` |
| `field_claim_level` | `proxy_readout` |
| `field_solver_status` | `linear_solver` |

These cannot be escalated without explicit calibration evidence.

## Extended validation (manual)

Large tutorial sweeps and figure regeneration remain manual:

```bash
python scripts/run_all_tutorials.py --smoke --write-figures --out-root outputs/
python scripts/validate_tutorial_outputs.py outputs/
```

## Before tagging a release

1. `make test-release` (or equivalent CI green on intended SHA)
2. `python scripts/repo_state_snapshot.py`
3. Fresh venv wheel smoke (CI release job)
4. Working tree clean; `origin/main` matches release candidate SHA
5. `python scripts/run_test_gate.py rc` **on the candidate SHA itself**, which
   writes the release candidate attestation

## Release candidate attestation

Publication authorization is mechanical and reads only observed execution.

`run_test_gate.py rc` records one ledger entry per check family as it runs --
`family`, `command`, `started`, `completed`, `exit_code`, `status`, `evidence` --
and writes them to `artifacts/attestations/rc_gate_attestation.json`
(override with `JAXFNE_RC_ATTESTATION`).

The attestation is **untracked by design**. A receipt committed into the tree
changes the SHA it records, so it can never certify the released commit itself;
that was the defect in the previous `jaxfne.rc_gate_receipt.v1` design, whose
`check_families` list was copied from a constant rather than observed. Keep the
attestation local, or publish it as a CI artifact.

`scripts/release/reconcile_release_target.py` authorizes a candidate only when
all of the following hold:

- `attestation.commit_sha == intended_sha`, and the tree was clean at gate time;
- every family in `RELEASE_CI_GATE_FAMILIES` has a record naming a command that
  actually ran, with both timestamps and a zero exit;
- `observed_pass_families >= RELEASE_CI_GATE_FAMILIES`.

A family reused from Release CI counts as run: its record names the Release CI run and tree, and its `reused_from` field shows that no local run produced it. The broad stamp is a local, gitignored developer-loop receipt and is not attestation evidence.

`observed_pass_families` and `pre_release_subsumes_ci` are **re-derived** from
the ledger during verification and cross-checked against the stored values, so
editing either field by hand cannot authorize a release. See
`tests/test_release_gate_hierarchy.py` for the adversarial cases.

## Environment parity

The subsumption invariant is about *executed tests* alone. Check family
names play no part, so it depends on the gate environment being able to run everything CI
runs. When an optional dependency is absent, a module guarded by
`pytest.importorskip` is skipped at **collection**: its tests produce no node
IDs, nothing fails, and the family still reports PASS while the gate quietly
covers less than CI.

That happened. With the `jaxley` extra missing locally, three modules skipped at
collection and 16 tests release CI runs were never executed by the gate -- local
collection 3746 against CI's 3762 -- while every check family name matched and
`pre_release_subsumes_ci` read `true`. Matching family names had made the gap
invisible; only comparing test populations exposed it.

`scripts/check_environment_parity.py` now runs first in the `rc` gate, as the
`environment_parity` family, and fails when either:

- a distribution required by an extra the release workflow installs is absent
  (the extras are read from the workflow, so the check cannot drift from CI); or
- any test module is skipped at collection, which catches the same class of
  failure for causes no dependency list would predict.

It is deliberately **not** a member of `RELEASE_CI_GATE_FAMILIES`: CI does not
run it, and claiming otherwise would be the same kind of unobserved assertion
the attestation design exists to prevent.

## Interpreter coverage

JaxFNE supports Python 3.11-3.15. Blocking CI validates the supported range
at its 3.11 and 3.15 endpoints rather than every minor version: `3.11` is the
oldest line the pinned extras resolve on, `3.15` the newest. On 3.15 the
scipy and matplotlib pins lift, jaxlib 0.10.2 has no cp315 wheel so that leg
resolves jaxlib 0.11.x, and h5py builds from source. `3.14` is the
interpreter the local gates run on. `3.12`-`3.14` are supported but
not independently exercised by the full CI matrix; do not describe them as
independently CI-tested.

`3.10` is not supported: the `dev`/`viz` extras pin `scipy==1.17.1`, which
publishes no cp310 wheels, and the `jax`/`jaxlib` line the package resolves
against already floors at `>=3.11`. Dropping nominal 3.10 support is evidence
alignment, and no validated configuration is removed.

Wheel availability was checked against the package index rather than
assumed: `scipy 1.17.1`, `matplotlib 3.10.9` and `jaxlib 0.10.2` publish
cp311 and cp314 manylinux wheels; the 3.15 leg's resolution is recorded in
its CI install log.

A regression test (`test_python_support_policy`) pins `requires-python`,
the `Programming Language :: Python` classifiers, the CI matrices, the
publish interpreter, and this policy sentence together, so metadata,
classifiers, CI endpoints, publish interpreter, and documentation cannot
silently diverge.

## Artifact provenance

The bytes uploaded to PyPI are the bytes the gates validated. Nothing rebuilds
at publish time.

`release_ci.yml` runs `python -m build` exactly once per run. That single build
feeds the twine check, the isolated wheel smoke, and
`scripts/build_release_manifest.py`, which writes `RELEASE_MANIFEST.json` beside
the artifacts recording source commit, tree hash, version, declared and observed
build backend, and the filename, size and full SHA256 of each distribution. The
wheel, the sdist and the manifest are retained together as the `release-dist`
CI artifact.

`publish.yml` downloads that artifact for the exact commit being published,
re-derives both SHA256 values, and requires equality with the manifest before
any upload step runs. If no successful `release_ci` run exists for the commit,
or the manifest names a different commit, or a hash differs, publishing fails
rather than falling back to a build.

The manifest is generated. Do not commit it. Committing it would change the tree,
and therefore the commit SHA it claims to certify; the same self-reference the
release-candidate attestation avoids. Retained artifacts live in the gitignored
`artifacts/release_candidate/` locally and as CI artifacts remotely.

`build-system.requires` pins the backend exactly (`hatchling==1.33.0`) rather
than ranging it. A wheel embeds `Generator: hatchling <version>` in its `WHEEL`
metadata, so a different resolution inside a range changes the artifact SHA256
while every gate still passes.

## JUnit parity

The `junit_parity` family compares the release-candidate sweeps node-by-node
against the blocking CI evidence for the same commit. `scripts/run_test_gate.py`
executes `scripts/check_junit_parity.py` in the `rc` gate, which downloads the
`pytest-results-*` artifacts for HEAD and runs `scripts/compare_pytest_junit.py`
against the three RC sweeps.

The comparison fails on a node present on one side only, on any failure or
error, and on any outcome difference not classified
`INTENTIONAL_PLATFORM_DIFFERENCE`. `ENVIRONMENT_DEFECT` and `UNKNOWN` both fail:
an unclassified difference is not a justified one. The justified differences are
the POSIX-only shell gates and executable-bit checks, which skip on the Windows
RC host and pass on Linux CI; they are listed by node ID in the report rather
than filtered out.

This family belongs to the `rc` gate only. Release CI produces one side of the
comparison and cannot compare against itself.

## Branch protection

`main` requires the status check `release-gate`, which covers every release job. Required
checks are keyed by job name, so one workflow owning every test job leaves no name a second
run could satisfy; regression tests pin the job list, the triggers and the job wiring.

`release-test` selects `tests/test_canary_chains.py`: six seeded data-path chains whose spike counts, raster hashes and summaries are frozen in `tests/canary_register.json`, so a red canary means one data path changed its output and the unit tests then localise it.

`enforce_admins` is deliberately **off**. Turning it on would also enforce the
existing `required_pull_request_reviews` against repository admins, which is a
workflow decision separate from requiring CI, and is left to explicit approval.
Admin pushes therefore still bypass the required checks.

## Documentation surfaces

[ReadTheDocs](https://jaxfne.readthedocs.io/) is the **authoritative** published
documentation: it builds `mkdocs.yml` from `main` (latest) and each release tag
(stable), and the build's recorded commit is what the docs correspond to. Before
mkdocs runs, `scripts/build_docs_assets.py --build` regenerates the atlas HTML and
fails the build when an atlas departs from `docs/_static/atlas_registry.json`.

The `gh-pages` branch serves the replication dashboard. The `Dashboard` workflow
publishes `gh-pages:/dashboard/` and a root `index.html` that redirects there. The rest
of the branch is an older deployment (release candidate docs for v0.4.20), kept so
existing links do not 404. No gate reads it. The current docs are on Read the Docs.

## Performance benchmarks

Deterministic benchmark scripts exist for documentation and sit
outside the CI gates. See the repository-local performance baseline notes (not part of the built site).
