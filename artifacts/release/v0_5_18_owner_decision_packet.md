# JaxFNE v0.5.18: owner decision packet (`O-0518-RELEASE`, `task-0518-release`)

- **Date:** 2026-12-22
- **Candidate:** `d03407abda3e0d01dd3917a7d872bf2a4e20ac38` on `dev` (tree `5925fc188834fc3246bb5aaa40b367e1c7ae4cf8`)
- **Publishable artifact:** `release-dist` (artifact `17612601960`, 41,164,927 bytes) from hosted `CI (Release)` run `51196899476` on the candidate
- **After the candidate:** the commit that adds this packet changes `artifacts/` alone, so it is not part of what was tested or built.
- **Held for HN:** promotion of the candidate to `main`, tag `v0.5.18`, publication on PyPI.
- **Replaces** `6f2e2e5b`, which passed the same checks. Its changelog said that a check of a fixed input gives the same answer inside `jax.jit` as outside; for a NumPy array or a list this was false in three functions. The new candidate makes it true and adds two reviewed changes that were waiting for 0.5.19.

## Decision

Release `d03407ab` as `v0.5.18`: merge to `main`, tag, publish `release-dist` from run `51196899476`.

Recommendation: release. 0.5.17 gives wrong results without an error in the cases of the first list below, and 0.5.18 corrects them.

## What a user of 0.5.17 gets

Full list: `docs/reference/changelog.md`, section v0.5.18.

Wrong without an error in 0.5.17, corrected here:

- `hill_occupancy` derivatives at zero concentration, and the gradients through PK/PD nodes that use them.
- `Model.tune` on the Optax path returned a best value that did not belong to its best loss.
- `register_macro_bridge_rule` with `macro_stride > 1`: the first micro rate was too low by the stride.
- `ephaptic_operator_diagnostics`: spectral radius and contraction margin from a matrix used the wrong way round.
- `jaxfne.analysis.field_spectral`: coherences and cosines depended on the units of the sources, and two closure errors passed for any input.
- The `ephaptic_field` rule ran with a kernel built for another number of neurons.
- float16 input to the disc potentials gave NaN or 0.
- Misspelled genome keys, and a `probability` in a tensor file, were dropped.
- Inside `jax.jit`, a bad fixed NumPy array or list passed the checks of `CanonicalSource`, `validate_pk_params`, `make_pkpd_node` and `cable_filter_sources`.

Failed in 0.5.17, works here:

- Good fixed inputs under `jax.jit` in `CanonicalSource`, `validate_pk_params`, the head lead fields and others (tracer conversion error).
- `simulate(model)` on `adex`, `adex2comp` and `hh` for a model built with a non-zero seed.
- The pseudogenome viewer.
- Two models with the same configuration that each compile once: the recompilation guard reported a repeated compile, and raised in exception mode.

New, off unless asked for:

- JDNA: a genome can declare its emitter, reversal potentials, per-rule probability and delay, layer drive, the network size at which its weights hold (`weight_reference_n`) and random streams that survive growth (`connection_streams="endpoints"`). `examples/10_jdna_growth_ladder.py` grows one cell to a three-area hierarchy.
- AdEx: resumable and chunked runs, checkpointed gradients, exponential integrator, sub-step events.
- Jansen-Rit columns through `construct`, Optax optimizers in `Model.tune`, `jaxfne.analysis.fisher_design`, and the cross-to-self power ratio `M_L(b)` per layer and band (`cross_to_self_power_ratio`, as HN defined it).

Can break code, or change results, that ran on 0.5.17:

- Inputs that were wrong and ran now raise: unknown genome keys, out-of-range or non-integer ids, complex or non-finite arrays, a kernel for another network size, `min_w_scale <= 0`.
- A `probability`, `delay_ms`, `w_mech`, `sampling` or `in_degree` on a within-area rule, or a layer `drive`, was dropped and now takes effect. A genome file that carried one builds a different circuit, without an error: a probability of 0.2 on one rule set took a test column from 215,685 to 43,158 edges (reviewer's measurement).
- Tuning to firing-rate targets counts threshold crossings instead of time above threshold, so losses and tuned values differ.
- `pkpd_modulation` keeps its weight scale at or above `min_w_scale` (default `1e-4`), so runs with `gain_w * occupancy <= -1` give other weights.
- A hash taken over `ephaptic_field` rule parameters changes, and with it a recorded `config_hash` when the parameters are declared on the `Configuration`; the voltages do not change.
- `simulate_adex_hdp_registered` returns `state["step"]` as an array; a dictionary key needs `int(...)`.
- `export_report(..., figures=...)` no longer emits the `DeprecationWarning` of `save_figure`.
- The `jnwb` extra needs `jnwb>=0.3.4` on Python 3.12 and later.

Genomes without the new fields are unchanged: 70 digests and 2,735,180 edges equal `dev@f1b2e7d7`, the state before this block (measured at `dddc1491`; the files that build a circuit have not changed since).

## Checks

| Check | Scope | Result | Evidence |
|---|---|---|---|
| Hosted `CI (Release)` | Python 3.11 and 3.15, paper lanes, docs, figures, build, on the candidate | 7 of 7 jobs passed; 10,349 tests on each Python, 0 failed (71 skipped on 3.11, 59 on 3.15) | run `51196899476` |
| Artifact | local build against `release-dist` | wheel and sdist identical byte for byte | wheel SHA-256 `514e79b0ff8c93d9a857c5f6194e439b13d1441d0c77dd96183e9acbbb618992`, sdist `85c0a6239bbf0e9762fdb486ff71bae5f2c8a2556cb4b769a1522e2f5586294e`; the manifest names the candidate's commit and tree |
| Wheel, base profile | Python 3.15, clean venv outside the repository, at `d03407ab` | PASS | |
| Wheel, viz profile | same | PASS | |
| Broad CPU gate | clean clone, Python 3.14, JAX 0.10.2, `-m "not slow"`, at `d03407ab` | 10,227 passed, 54 skipped, 0 failed | 16 of 16 paper lanes passed as well |
| GPU, candidate | RTX A4000, the 10 test files of the changed parts, at `d03407ab` | 759 passed, 1 skipped, **1 failed** | the failure is the test's limit, not the package (Known limits); the file passes on the GPU with the limit corrected (`3c607131`, after the candidate) |
| GPU, earlier | 15 files, at `dddc1491` | 1,100 passed, 1 skipped, 0 failed | |
| JDNA link streams, held out | 2 genomes, 4 routes, construct seeds 301 to 305 | 40 of 40 | run at `967245b3`; seeds used up |

Reviews by someone other than the writer: link streams, release sync, field operators and feedback checks: ACCEPT. The seed fix with its tests and stacks: REVISE, then ACCEPT after repair. The recompilation guard with the optax reason, and the cross-to-self ratio: ACCEPT each. The merged range `6f2e2e5b..d03407ab`: ACCEPT. This packet: REVISE on its first form (`6f2e2e5b`), and this form has not been re-checked yet. Verdicts and commits are in `artifacts/state.md`.

## Known limits

- `experimental_poisson_1d` checks its sources and conductivity eagerly; inside `jax.jit` a fixed NumPy array or list with a bad entry gives NaN potentials instead of an error.
- A list that mixes a traced value with a `Fraction` as an `ephaptic_field` parameter ran in 0.5.17 and raises a bare `TypeError`.
- A fixed list whose items sit on two devices is refused by JAX itself; float ids in a rule dictionary written by hand raise JAX's own `TypeError`.
- The extended AdEx/ephaptic design with pharmacological factors is not in this release and stays open.
- `task-0518-field`: finite-coherence coupling and density conservation need definitions.
- On the GPU, scatter sums differ in the last digits from run to run; bitwise equality is claimed for the CPU alone. One test in the source distribution (`test_multiscale.py`, two gradient modes of `pkpd_modulation`) allows less than that difference and fails in about a third of GPU runs: 1.3e-6 relative against a limit of 1e-6. Two runs of the same mode differ as much (47 of 132 pairs over the limit, against 48 of 144 for two modes; at most 2.3e-5 mV), and `dddc1491` does the same. The wheel is not affected.
- macOS is untested.
- Holds unchanged: `O-ARXIV`, `O-FIG05`, `G-0`, Paper #4, Phase C, `O-0518-DOC0510`.
