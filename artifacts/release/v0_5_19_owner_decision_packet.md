# JaxFNE v0.5.19: owner decision packet

- **Date:** 2026-12-24
- **Candidate:** `835f816a5eb3a06c744b062118cdd89c1b735a79` on `_temp_release_0519` (tree `5ad522332536bcba47d8971832d96cd44574a599`)
- **Publishable artifact:** `release-dist` (artifact `17753640415`, 41,447,891 bytes, kept by GitHub until 2027-03-24) from hosted `CI (Release)` run `51532210268` on the candidate
- **After the candidate:** the commit that adds this packet changes `artifacts/` alone, so it is not part of what was tested or built.
- **Decided:** HN, 2026-12-24: "yes go" for this commit on `main`, the tag `v0.5.19`, the GitHub release with its PyPI upload, and the public docs site. Published the same day; `artifacts/release/v0_5_19_release_receipt.json` has the hashes and runs.
- **Replaces** `18242534`, which passed its own hosted run (`51498953788`) and the broad gate. Its `jnwb` floor was behind PyPI, its homeostasis page had false statements, and two of its tests failed on the GPU because they required bit-for-bit equality. Those two tests now allow 1e-3 away from the CPU. The package code under `jaxfne/` is the same in both.

## Decision

Release `835f816a` as `v0.5.19`: bring `main` to its tree, tag it, publish the GitHub release and update the public documentation site. Publishing the GitHub release starts the PyPI upload by itself (`publish.yml`), with `release-dist` from run `51532210268`.

The tag has to sit on `835f816a` itself: `publish.yml` looks up the hosted build by the tagged commit. A trial merge of the candidate into `main` (`b065907a`) gives exactly the candidate's tree.

Recommendation: release. In 0.5.18 two plasticity rules can flip the sign of weights without an error, and 0.5.19 corrects both.

## What a user of 0.5.18 gets

More detail: `docs/reference/changelog.md`, section v0.5.19.

Wrong without an error in 0.5.18, corrected here:

- HDP on the Izhikevich edge-list route took excitation and inhibition from the position of a mechanism in the declared table. With AMPA and NMDA declared, NMDA weights turned negative at the first plastic step. With GABA_A declared first, both classes swapped. Inhibitory weights on the first mechanism (for example, inhibitory cells wired through a single AMPA mechanism) turned excitatory. Registered rules such as `pkpd_modulation` were affected too.
- `simulate_edge_recurrent_izhikevich_homeostatic` with `eta != 0` let weights cross zero: excitatory weights that the rule lowered could turn inhibitory, and inhibitory ones excitatory where the rule raises weights or `w_min > 0`.
- `cross_to_self_power_ratio` returned NaN in float32 for a layer or band about 1e-19 of the strongest field and below.

Wrong in the 0.5.18 documentation, corrected here with no change in behaviour:

- `simulate_adex_seed_batch` and `simulate_lif_seed_batch` promised bit-identical results. What holds: spikes and random draws are exact, and the membrane potential has a contract of 1e-4 mV (see Known limits).
- The homeostasis page said that the built-in controller lifts silent units, that `k_gain = 0` is always a null control (it is one when `eta = 0`), and that the controller keeps the numerics finite.

New, off unless asked for:

- `jaxfne.experimental_hpc.fractal_jdna` (experimental, imported by its full path): a genome of a few numbers that compiles to a large network of AdEx cells whose wiring is computed when needed.
- `cross_to_self_power_ratio` is exported from `jaxfne.analysis`.
- Documentation: the menu is grouped by topic, with pages for the pharmacology models (`jaxfne.multiscale`), the field spectral functions and the choice of a neuron model.

Can change results, or break code, that ran on 0.5.18:

- HDP runs in which a positive weight has a receptor index other than 0, or a negative weight one other than 1, give other numbers.
- Homeostatic runs with `eta != 0` in which a weight reached zero give other numbers. `eta = 0` is the default and is unchanged.
- In the same function, `w_min > 0` now sets all inhibitory weights to 0 and `w_max < 0` all excitatory ones, and `w_min > w_max` raises `ValueError`.
- `cross_to_self_power_ratio` is scaled per channel and frequency, so its values may differ from 0.5.18 at the level of rounding (inferred from the code).
- The `jnwb` extra needs `jnwb>=0.3.5` on Python 3.12 and later.

## Checks

| Check | Scope | Result | Evidence |
|---|---|---|---|
| Hosted `CI (Release)` | Python 3.11 with jax 0.10.2 and Python 3.15 with jax 0.11.2, slow tests included; paper lanes, docs, build | 7 of 7 jobs passed; 10,356 tests on 3.11 (71 skipped) and 10,368 on 3.15 (59 skipped), 0 failed | run `51532210268` |
| Artifact | local build against `release-dist` | wheel and sdist identical byte for byte | wheel SHA-256 `8f5a368dc60b98f8f510f9e582fab406301b7bdaa7c1e7e1fc8cfe708a10c65f`, sdist `2f632069bd2f4166c8c1e3c8b4fbd0927f7eb723fe86ee94510a164d9e30fa0f`; the manifest names the candidate's commit and tree |
| Wheel, base and viz profiles | Python 3.15, clean environments outside the repository | PASS, PASS | `wheel8/` (local) |
| Broad CPU gate | clean clone, Python 3.14, jax 0.10.2, `-m "not slow"` | 10,305 passed, 54 skipped, 0 failed; 16 of 16 paper lanes passed, in two parts: a time limit of the session ended the first run after 13 lanes, and the other 3 ran on their own | `rel19_broad4.log`, `rel19_lanes.log` (local) |
| GPU | RTX A4000, jax 0.10.2, the 6 test files of the changed parts | 118 passed, 0 failed, with two tests loosened from exact equality to 1e-3 on the GPU (measured differences are rounding) | `rel19_gpu5.log` (local) |

"Local" files are kept outside the repository.

Reviews by someone other than the writer: `21cb94d0`: REVISE (a check on the weight bounds broke `jit`, `grad` and `vmap` over them; repaired with tests). `ce9c749a`: ACCEPT with minors from two reviewers. `18242534`: ACCEPT with minors. `0b278030`: ACCEPT with minors. The homeostasis page was then read as a whole: REVISE twice, and accepted with one sentence that `835f816a` contains as the reviewer wrote it. This packet: REVISE on its first form, then ACCEPT with minors, repaired here.

## Known limits

- On AdEx with jax 0.11.2, which the package allows, 11 of 192 seeds exceed the 1e-4 mV contract of the seed batches just before a spike, by up to 2.3e-4 mV; spikes are exact. A bound for it waits for a ruling (`artifacts/assurance/o_num_ruling_packet.md`), and so does support for jax 0.12.
- On the GPU the homeostatic kernel does not repeat a run bit for bit: in 20 identical calls the voltage differed by up to 2.3e-5 mV with the same spikes, on 0.5.18 as well. With `XLA_FLAGS=--xla_gpu_deterministic_ops=true` all calls agree. The two tests that compare such runs allow 1e-3 on the GPU for voltages, sources and weights (spikes stay exact) and are bitwise on the CPU.
- An inverted pair of weight bounds built with `jnp` inside a jitted function is not refused.
- The finite-coherence field coupling and density conservation on `dev` came after this candidate and are not in it.
- The extended AdEx/ephaptic design with pharmacological factors is not in this release and stays open.
- Untested: Python 3.12 and 3.13, macOS and Windows, and jax 0.11 on the GPU. Python 3.14 passed the local gate alone.
