# JaxFNE v0.5.18: owner decision packet (`O-0518-RELEASE`, `task-0518-release`)

- **Date:** 2026-12-22
- **Candidate:** `d03407abda3e0d01dd3917a7d872bf2a4e20ac38` on `dev` (tree `5925fc188834fc3246bb5aaa40b367e1c7ae4cf8`)
- **Publishable artifact:** `release-dist` (artifact `17612601960`, 41,164,927 bytes) from hosted `CI (Release)` run `51196899476` on the candidate
- **After the candidate:** the commit that adds this packet changes `artifacts/` alone, so it is not part of what was tested or built.
- **Decided:** HN, 2026-12-22: "GO" for this commit on `main`, the tag `v0.5.18`, the GitHub release and PyPI. Published the same day; `artifacts/release/v0_5_18_release_receipt.json` has the hashes and runs. The lists below were corrected after the decision (second review); the candidate did not change.
- **Replaces** `6f2e2e5b`, which passed the same checks. Its changelog said that a check of a fixed input gives the same answer inside `jax.jit` as outside; for a NumPy array or a list this was false in three functions. The new candidate makes it true and adds two reviewed changes that were waiting for 0.5.19.

## Decision

Release `d03407ab` as `v0.5.18`: bring `main` to its tree, tag it, publish `release-dist` from run `51196899476`.

The tag has to sit on `d03407ab` itself: `publish.yml` looks up the hosted build by the tagged commit and stops without one, so a tag on the commit of this packet publishes nothing.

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
- Inside `jax.jit`, a NaN source passed the check of `CanonicalSource`, and a time constant of 0 that of `cable_filter_sources`; likewise a degenerate dipole, a zero orientation, a NaN sensor position, and a NaN in a NumPy `source_feedback` array.
- `planar_ephaptic_coupling_matrix` gave zero gains for an integer `field_op` and accepted an `obs_index` out of range.
- `kirchhoff_planar_source_matrix` and `simulate_adex(source_feedback=...)` dropped the imaginary part of complex input.

Failed in 0.5.17, works here:

- Good fixed inputs under `jax.jit` in `CanonicalSource`, `validate_pk_params`, `make_pkpd_node`, the head lead fields and others (tracer conversion error).
- `kirchhoff_planar_source_matrix` with correct weights such as `[1, -0.6, -0.4]`; `memory_report` (`AttributeError`).
- `simulate(model)` on `adex`, `adex2comp` and `hh` for a model built with a non-zero seed.
- The pseudogenome viewer.
- Two models with the same configuration that each compile once: the recompilation guard reported a repeated compile, and raised in exception mode.

New, off unless asked for:

- JDNA: a genome can declare its emitter, reversal potentials, per-rule probability and delay, layer drive, the network size at which its weights hold (`weight_reference_n`) and random streams that survive growth (`connection_streams="endpoints"`). `examples/10_jdna_growth_ladder.py` grows one cell to a three-area hierarchy.
- AdEx: resumable and chunked runs, checkpointed gradients, exponential integrator, sub-step events.
- The wheel now carries ten consumer skills (`jaxfne/_skills/`, `list_bundled_skills()`).
- Jansen-Rit columns through `construct`, Optax optimizers in `Model.tune`, `jaxfne.analysis.fisher_design`, and the cross-to-self power ratio `M_L(b)` per layer and band (`cross_to_self_power_ratio`, as HN defined it).

Can break code, or change results, that ran on 0.5.17:

- Inputs that were wrong and ran now raise: unknown genome keys, out-of-range or non-integer ids, complex or non-finite arrays, a kernel for another network size, `min_w_scale <= 0`.
- A `probability`, `delay_ms`, `w_mech`, `sampling` or `in_degree` on a within-area rule, or a layer `drive`, was dropped and now takes effect. A genome file that carried one builds a different circuit, without an error: a probability of 0.2 on one rule set keeps a fifth of the edges (a reviewer measured 320,000 against 64,000).
- `simulate_adex(source_feedback=...)` with `lag_steps` other than 1 and `R` alone ran, since the lag changes nothing there, and now raises.
- The recompilation guard gives a `UserWarning` when a second model compiles a key that another one already compiled, also where the guard is set to raise.
- Without `optax`, a skipped gradient loop warns with `optax_not_installed_gradient_loop_not_run` instead of `differentiable_loop_not_enabled_for_spiking_reset_without_explicit_surrogate_kernel`.
- Tuning to firing-rate targets counts threshold crossings instead of time above threshold, so losses and tuned values differ.
- `pkpd_modulation` keeps its weight scale at or above `min_w_scale` (default `1e-4`), so runs with `gain_w * occupancy <= -1` give other weights.
- A hash taken over `ephaptic_field` rule parameters changes, and with it a recorded `config_hash` when the parameters are declared on the `Configuration`; the voltages do not change.
- `simulate_adex_hdp_registered` returns `state["step"]` as an array; a dictionary key needs `int(...)`.
- `export_report(..., figures=...)` no longer emits the `DeprecationWarning` of `save_figure`.
- The `jnwb` extra needs `jnwb>=0.3.4` on Python 3.12 and later.

Genomes without the new fields are unchanged: 70 digests and 2,735,180 edges at the candidate equal `dev@f1b2e7d7` (83 commits after 0.5.17), and 16 digests of the two bundled genomes on the `izhikevich`, `rate` and `lif` routes equal 0.5.17 itself.

## Checks

| Check | Scope | Result | Evidence |
|---|---|---|---|
| Hosted `CI (Release)` | Python 3.11 and 3.15, paper lanes, docs, figures, build, on the candidate | 7 of 7 jobs passed; 10,349 tests on each Python, 0 failed (71 skipped on 3.11, 59 on 3.15) | run `51196899476` |
| Artifact | local build against `release-dist` | wheel and sdist identical byte for byte | wheel SHA-256 `514e79b0ff8c93d9a857c5f6194e439b13d1441d0c77dd96183e9acbbb618992`, sdist `85c0a6239bbf0e9762fdb486ff71bae5f2c8a2556cb4b769a1522e2f5586294e`; the manifest names the candidate's commit and tree |
| Wheel, base profile | Python 3.15, clean venv outside the repository, at `d03407ab` | PASS | `wheel4/base.json` (local) |
| Wheel, viz profile | same | PASS | `wheel4/viz.json` (local) |
| Broad CPU gate | clean clone, Python 3.14, JAX 0.10.2, `-m "not slow"`, at `d03407ab` | 10,227 passed, 54 skipped, 0 failed | `broad_d03407ab.log` (local); 16 of 16 paper lanes passed as well |
| GPU, candidate | RTX A4000, the 10 test files of the changed parts, at `d03407ab` | 759 passed, 1 skipped, **1 failed** | `gpu_d03407ab.log` (local); the test asks for more than the GPU repeats (Known limits); with the limit corrected the whole file passes on the GPU (14 passed at `58726993`; the change is `3c607131`, after the candidate) |
| GPU, earlier | 15 files, at `dddc1491` | 1,100 passed, 1 skipped, 0 failed | (local log) |
| JDNA link streams, held out | 2 genomes, 4 routes, construct seeds 301 to 305 | 40 of 40 | run at `967245b3`, `link_heldout_967245b3.log` (local); seeds used up |

"Local" files are on vlix in `~/.cache/claude-tmp/jdna/`, not in the repository.

Reviews by someone other than the writer: link streams, release sync, field operators and feedback checks: ACCEPT. The seed fix with its tests and stacks: REVISE, then ACCEPT after repair. The recompilation guard with the optax reason, and the cross-to-self ratio: ACCEPT each. The merged range `6f2e2e5b..d03407ab`: ACCEPT. This packet: REVISE on its first form (`6f2e2e5b`), REVISE on its second (`7838f521`: two statements were false or too strong, several changes were missing), ACCEPT WITH MINORS on its third (`b5d1d72c`); the minor points are repaired since. Verdicts and commits are in `artifacts/state.md`.

## Known limits

- `experimental_poisson_1d` checks its sources and conductivity eagerly; inside `jax.jit` a fixed NumPy array or list with a bad entry gives NaN potentials instead of an error.
- A list that mixes a traced value with a `Fraction` as an `ephaptic_field` parameter ran in 0.5.17 and raises a bare `TypeError`.
- A fixed list whose items sit on two devices is refused by JAX itself; float ids in a rule dictionary written by hand raise JAX's own `TypeError`.
- The extended AdEx/ephaptic design with pharmacological factors is not in this release and stays open.
- `task-0518-field`: finite-coherence coupling and density conservation need definitions.
- On the GPU the package does not repeat a run bit for bit, probably because of the order of scatter sums (not isolated); bitwise equality is claimed for the CPU alone. One test (`test_multiscale.py`, two gradient modes of `pkpd_modulation`, in the source distribution alone) allows 1e-6 relative, less than that difference. In 12 separate runs at the candidate it failed 4 times. In 12 repeats of its 40-cell column, 47 of 132 pairs of runs with one mode and 48 of 144 pairs with two modes differ by more than the limit, by up to 2.3e-5 mV in both, so the two modes do not differ more than one mode from itself; one of the 12 separate runs differed by 8.4e-5 mV. At `dddc1491` the shares were alike (40 of 132, 40 of 144) and the largest difference smaller (9.5e-6 mV); why is not known.
- Python 3.12 and 3.13 are untested; 3.14 passed the local gate alone.
- macOS is untested.
- Holds unchanged: `O-ARXIV`, `O-FIG05`, `G-0`, Paper #4, Phase C, `O-0518-DOC0510`.
