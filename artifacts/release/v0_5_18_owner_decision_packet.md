# JaxFNE v0.5.18: owner decision packet (`O-0518-RELEASE`)

- **Date:** 2026-12-22
- **Candidate:** `6f2e2e5b5793083b04ffe7310a7072be3aa5c6f6` on `dev` (tree `43fa089dc57108f635e20403a854975a37557c04`)
- **Publishable artifact:** `release-dist` (artifact `17600427218`, 41,151,475 bytes) from hosted `CI (Release)` run `51161008949` on the candidate
- **After the candidate:** the commit that adds this packet changes `artifacts/` alone, so it is not part of what was tested or built.
- **Held for HN:** promotion of the candidate to `main`, tag `v0.5.18`, publication on PyPI.

## Decision

Release `6f2e2e5b` as `v0.5.18`: merge to `main`, tag, publish `release-dist` from run `51161008949`.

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
- Misspelled genome keys, and a `probability` in a tensor file, were dropped.

Failed in 0.5.17, works here:

- Fixed inputs under `jax.jit` in `CanonicalSource`, `validate_pk_params`, the head lead fields and others (tracer conversion error).
- `simulate(model)` on `adex`, `adex2comp` and `hh` for a model built with a non-zero seed.
- The pseudogenome viewer, and float16 input to the disc potentials (NaN or 0).

New, off unless asked for:

- JDNA: a genome can declare its emitter, reversal potentials, per-rule probability and delay, layer drive, the network size at which its weights hold (`weight_reference_n`) and random streams that survive growth (`connection_streams="endpoints"`). `examples/10_jdna_growth_ladder.py` grows one cell to a three-area hierarchy.
- AdEx: resumable and chunked runs, checkpointed gradients, exponential integrator, sub-step events.
- Jansen-Rit columns through `construct`, Optax optimizers in `Model.tune`, `jaxfne.analysis.fisher_design`.

Can break code that ran on 0.5.17:

- Inputs that were wrong and ran now raise: unknown genome keys, out-of-range or non-integer ids, complex or non-finite arrays, a kernel for another network size, `min_w_scale <= 0`.
- Tuning to firing-rate targets counts threshold crossings instead of time above threshold, so losses and tuned values differ.
- A recorded `config_hash` changes for a model that declares `ephaptic_field` parameters on its `Configuration`; its voltages do not.
- `simulate_adex_hdp_registered` returns `state["step"]` as an array; a dictionary key needs `int(...)`.
- The `jnwb` extra needs `jnwb>=0.3.4`.

Genomes without the new fields are unchanged: 70 digests and 2,735,180 edges equal `dev@f1b2e7d7`, the state before this block.

## Checks on the candidate

| Check | Scope | Result | Evidence |
|---|---|---|---|
| Hosted `CI (Release)` | Python 3.11 and 3.15, paper lanes, docs, figures, build | 7 of 7 jobs pass; Python 3.11: 10,202 passed, 71 skipped, 0 failed; Python 3.15: 10,214 passed, 59 skipped, 0 failed | run `51161008949` |
| Artifact | local build against `release-dist` | wheel and sdist identical byte for byte | wheel SHA-256 `5ed85f8ae621dcd1bc7f05701c141184352152b41673720b1a3c7161062f510a`, sdist `f2a03c6ac1a78134f85a388e5102ea9a0ed1f58c76c67a1b6db845e7e89142d7`; the manifest names the candidate's commit and tree |
| Wheel, base profile | Python 3.15, clean venv outside the repository, at `6f2e2e5b` | PASS | 400 of 407 catalog entries, the other 7 need `[viz]` |
| Wheel, viz profile | same | PASS | 407 of 407 |
| Broad CPU gate | clean clone, Python 3.14, JAX 0.10.2, at `7353044c` | 10,151 passed, 54 skipped, 0 failed; 16 of 16 paper lanes | the one commit after it, `3d94e095`, changes three stack files and passes the stamped gate; the merge has the same tree |
| GPU | RTX A4000, 15 files, at `dddc1491` | 1,100 passed, 1 skipped, 0 failed | `dddc1491` to `6f2e2e5b` changes stack files alone |
| Python 3.15, JAX 0.11.2 | the 19 test files changed since `dev@f1b2e7d7`, at `8579ca8a` | 1,376 passed, 1 skipped | repeated in full by the hosted run |
| JDNA link streams, held out | 2 genomes, 4 routes, construct seeds 301 to 305 | 40 of 40 | run at `967245b3`; seeds used up |
| Reviews by a non-writer | link streams, release sync, field operators, feedback checks, merged tree, seed fix, tests and stacks | ACCEPT on each | verdicts and commits in `artifacts/state.md` |

## Known limits

- As in 0.5.17, the recompilation guard warns "compiled 2 times" when two models with the same configuration each compile once; in exception mode it raises. A fix is in work for 0.5.19.
- A list that mixes a traced value with a `Fraction` as an `ephaptic_field` parameter ran in 0.5.17 and raises a bare `TypeError`.
- A fixed list whose items sit on two devices is refused by JAX itself; float ids in a rule dictionary written by hand raise JAX's own `TypeError`.
- The extended AdEx/ephaptic design with pharmacological factors is not in this release and stays open.
- `task-0518-field`: the cross-to-self power ratio is defined and in work for 0.5.19; finite-coherence coupling and density conservation need definitions.
- On the GPU, scatter sums differ in the last digits from run to run; bitwise equality is claimed for the CPU alone.
- macOS is untested.
- Holds unchanged: `O-ARXIV`, `O-FIG05`, `G-0`, Paper #4, Phase C, `O-0518-DOC0510`.
