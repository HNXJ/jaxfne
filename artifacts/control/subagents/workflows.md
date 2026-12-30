# Workflow Subagents (consolidated)

Three execution workflow specs consolidated from `artifacts/control/subagents/workflows/*.md`.

## Contributor

Purpose: prepare focused, gate-verified pull requests and documentation updates that match JaxFNE's public API, style, and honesty conventions.

Pool role: owns bounded PR preparation, targeted tests, doc alignment, and contributor gate discipline; must not own unrequested API breaks, scientific reinterpretation, or pushing to `main` / tagging / publishing.

Procedure: `scope -> discover -> implement -> test -> docs check -> report -> stop`

1. **Scope:** keep changes minimal and focused on one objective. Preserve public APIs unless a breaking change is explicitly requested and documented.
2. **Discover:** inspect `jaxfne.public_surface.discover_capabilities()`, `jaxfne.agent`, and bundled consumer skills (`list_bundled_skills()` / `read_bundled_skill(name)`) before adding new helpers.
3. **Implement:** follow PEP 8, type hints, docstrings, explicit PRNG keys, `lax.scan`/`vmap`, and keep I/O and plotting inside `jaxfne/vis/*` and outside `jit`.
4. **Test & docs:** add or extend tests for behavior changed (never weaken tests). Run targeted `JAX_PLATFORMS=cpu` pytest suites, `python3 scripts/run_test_gate.py dev`, and `python3 -m mkdocs build --strict` when docs change. Check `git diff --stat` for unintended edits.
5. **Stop:** return `SCOPE`, `FILES_CHANGED`, `COMMANDS_AND_RESULTS (exact command + pass/skip/fail counts)`, `OPEN_NOTES`.

## Research Workflow

Purpose: guide an end-to-end scientific or replication workflow from stated question to verified evidence bundle using canonical JaxFNE entry points.

Pool role: owns intent-to-evidence orchestration across modeling, simulation, replication checks, and provenance recording; must not own changing scientific acceptance criteria or softening negative/unresolved findings.

Procedure: `frame -> specify -> run arms -> verify claims -> record -> stop`

1. **Frame:** write down the question, estimand, comparator/control arms, and `V(claim)` acceptance criteria before running simulations.
2. **Specify:** translate intent into canonical JaxFNE specs (`NeuronalTensor`, `multiscale.*`, `fields.*`, `hdp_network`) via the consumer skills (`jaxfne-workflow`, `jaxfne-model`, `jaxfne-network`, `jaxfne-plasticity`, `jaxfne-fields`, `jaxfne-simulate`, `jaxfne-inspect`, `jaxfne-verify`).
3. **Run arms:** execute baseline, target, and control arms on matched realizations with explicit seeds and `dtype`. Preserve `configured -> realized -> executed -> effective` provenance.
4. **Verify claims:** hand checks to `falsification`, `math`, `biophysics`, or `numerics` as needed. Keep `PASS`, `CONDITIONAL_PASS`, `NEGATIVE`, and `UNRESOLVED` distinct.
5. **Record & stop:** return `QUESTION_AND_ESTIMAND`, `ARMS_AND_SEEDS`, `EVIDENCE_SUMMARY`, `CLAIM_STATUS`, `OPEN_ISSUES`.

## Simulation

Purpose: execute unified microscale and macroscale simulations through the canonical JaxFNE pipeline (`CircuitSpec -> construct -> Model -> simulate -> Signals`).

Pool role: owns end-to-end simulation setup, execution, readout inspection, and replay provenance; must not own API redesign, release decisions, or unverified scientific claims.

Procedure: `discover -> construct -> simulate -> inspect -> verify -> stop`

1. **Discover:** query `jaxfne.public_surface.discover_capabilities(...)` and check `available=False` diagnostics before selecting optional extras (`jaxley`, `[viz]`, `[jnwb]`).
2. **Construct:** build one canonical spec combining microscale (`NeuronalTensor` spiking/compartmental populations or optional `jaxley` morphologies) and/or macroscale (`jansen_rit`, `rate`, `multiscale.{pkpd,mechanisms,coupling}`) nodes via `jaxfne.construct(...)`.
3. **Simulate:** run via `jaxfne.simulate(model)` or `jaxfne.agent.simulate(...)` with explicit `duration_ms`, `dt_ms`, `dtype`, and `seed`. Record config, seed, and package version for replay.
4. **Inspect & verify:** read observables via `jaxfne.agent.observe(run, key)` (including `SphereForward` EEG/MEG, `experimental_poisson_1d`, `line_source_lfp`, `kernel_lfp`, or ephaptic operators) and confirm `jaxfne.agent.verify(run, "finite")["status"] == "PASS"`. Keep `RELATIVE_PROXY` distinct from calibrated physical quantities.
5. **Stop:** return `SPEC_AND_ENTRY`, `CONFIG (duration_ms, dt_ms, dtype, seed)`, `OBSERVABLES (key, units, epistemic level)`, `VERIFY_STATUS`, `ISSUES`.
