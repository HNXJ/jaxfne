# JaxFNE v0.5.19: owner decision packet

- **Date:** 2026-12-24
- **Candidate:** `18242534b776c28f63d72497bff1a2bf0902a930` on `_temp_release_0519` (tree `2908ca4f821a20555ad5e89279ce91f80b1a9293`)
- **Publishable artifact:** `release-dist` (artifact `17738287005`, 41,447,582 bytes) from hosted `CI (Release)` run `51498953788` on the candidate
- **After the candidate:** the commit that adds this packet changes `artifacts/` alone, so it is not part of what was tested or built.
- **Decided:** open; waits for HN.

## Decision

Release `18242534` as `v0.5.19`: bring `main` to its tree, tag it, publish the GitHub release and `release-dist` from run `51498953788` on PyPI, and update the public documentation site.

The tag has to sit on `18242534` itself: `publish.yml` looks up the hosted build by the tagged commit. A trial merge of the candidate into `main` (`b065907a`) gives exactly the candidate's tree.

Recommendation: release. In 0.5.18 two plasticity rules can turn excitatory weights inhibitory without an error, and 0.5.19 corrects both.

## What a user of 0.5.18 gets

Full list: `docs/reference/changelog.md`, section v0.5.19.

Wrong without an error in 0.5.18, corrected here:

- HDP on the Izhikevich edge-list route took excitation and inhibition from the position of a mechanism in the declared table. With AMPA and NMDA declared, NMDA weights turned negative at the first plastic step; with GABA_A declared first, both classes swapped. Registered rules such as `pkpd_modulation` were affected too.
- `simulate_edge_recurrent_izhikevich_homeostatic` with `eta != 0` let weights cross zero, so excitatory weights turned inhibitory with the default bounds.
- `cross_to_self_power_ratio` returned NaN in float32 for a layer or band about 1e-19 of the strongest field and below.
- The homeostasis page said that the built-in controller lifts silent units. In a fresh run with default settings it only damps.

New, off unless asked for:

- `jaxfne.experimental_hpc.fractal_jdna` (experimental, imported by its full path): a genome of a few numbers that compiles to a large network of AdEx cells whose wiring is computed when needed.
- `cross_to_self_power_ratio` is exported from `jaxfne.analysis`.
- Documentation: the menu is grouped by topic, with pages for the pharmacology models (`jaxfne.multiscale`), the field spectral functions and the choice of a neuron model.

Can change results, or break code, that ran on 0.5.18:

- HDP runs in which a positive weight has a receptor index other than 0, or a negative weight one other than 1, give other numbers.
- Homeostatic runs with `eta != 0` in which a weight reached zero give other numbers. `eta = 0` is the default and is unchanged.
- In the same function, `w_min > 0` now sets all inhibitory weights to 0 and `w_max < 0` all excitatory ones, and `w_min > w_max` raises `ValueError`.

## Checks

| Check | Scope | Result | Evidence |
|---|---|---|---|
| Hosted `CI (Release)` | Python 3.11 and 3.15 with the slow tests, paper lanes, docs, build, on the candidate | 7 of 7 jobs passed; 10,356 tests on 3.11 (71 skipped) and 10,368 on 3.15 (59 skipped), 0 failed | run `51498953788` |
| Artifact | local build against `release-dist` | wheel and sdist identical byte for byte | wheel SHA-256 `177bc5cf1a8dad01d1d8eb66b9e942193dc311e0148e8756917c8acb718a696d`, sdist `f8959efaf25507969792f275b7fd2ff468580902b20d09b597df18867266167b`; the manifest names the candidate's commit and tree |
| Wheel, base and viz profiles | Python 3.15, clean environments outside the repository | PASS, PASS | `wheel6/` (local) |
| Broad CPU gate | clean clone, Python 3.14, JAX 0.10.2, `-m "not slow"` | 10,305 passed, 54 skipped, 0 failed; 16 of 16 paper lanes passed | `rel19_broad2.log` (local) |
| GPU | RTX A4000, the 6 test files of the changed parts | 116 passed, **2 failed**; both pass with deterministic GPU operations | `rel19_gpu3.log` and the repeat test (local); see Known limits |

"Local" files are kept outside the repository.

Reviews by someone other than the writer: `21cb94d0`: REVISE (a check on the weight bounds broke `jit`, `grad` and `vmap` over them; repaired with tests). `ce9c749a`: ACCEPT with minors from both reviewers. The wording changes `ce9c749a..18242534`: ACCEPT with minors.

## Known limits

- On the GPU the package does not repeat a run bit for bit. Two tests of `test_homeostatic_weight_sign.py` compare runs for exact equality and fail there by one rounding step. In 20 identical calls the voltage differed by up to 2.3e-5 mV with the same spikes, on 0.5.18 as well. With `XLA_FLAGS=--xla_gpu_deterministic_ops=true` all calls agree and the whole file passes. Bitwise equality is claimed for the CPU alone.
- The homeostasis page still says in its opening and closing paragraphs that the controller holds a set-point and that silent units recover; this is true for the Jaxley route and too strong for the built-in one. A correction follows on `dev`.
- An inverted pair of weight bounds built with `jnp` inside a jitted function is not refused.
- jax 0.12 is not supported; the bounds for its rounding differences wait for a ruling (`artifacts/assurance/o_num_ruling_packet.md`).
- The finite-coherence field coupling and density conservation on `dev` came after this candidate and are not in it.
- The extended AdEx/ephaptic design with pharmacological factors is not in this release and stays open.
- Python 3.12 and 3.13, and macOS, are untested; 3.14 passed the local gate alone.
