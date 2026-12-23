# Fractal JDNA: a genome of a few numbers that runs as a billion plastic synapses

Owner's goal (HN, 2026-12-22): a JDNA that compiles in jaxfne to a very large circuit (about 1e9 parameters), runs in
less than 8 GB of GPU memory, grows by self-similar expansion, adapts through plasticity, and takes sensory input.
Status: specified 2026-12-22, before any code. Experimental module; no public export.

## 1. Why stored edges cannot do it

One stored edge costs at least 12 bytes (two ids and a weight), so 1e9 edges need 12 GB before any state. Knight and
Nowotny (2021, doi:10.1038/s43588-020-00022-7) regenerate static synapses at each spike and store none; they state that plastic
synapses have to be simulated in the traditional way. Two things are missing for plasticity: a place for each weight,
and the way back from a postsynaptic spike to its incoming synapses. An invertible wiring rule supplies both.

## 2. Wiring as a keyed bijection

A rule joins `n_s` sources to `n_t` targets with `M = n_s K_out = n_t K_in` synapses. Number them `e = 0 .. M-1` and let
`pi` be a keyed bijection on `[0, M)`:

- source `s(e) = e mod n_s`, target `t(e) = pi(e) mod n_t`;
- outgoing synapses of `i`: `e = i + n_s a`, `a < K_out`;
- incoming synapses of `j`: `e = pi^-1(j + n_t c)`, `c < K_in`.

Every source has `K_out` and every target `K_in` synapses, exactly. No id is stored. The weight of synapse `e` is `W[e]`:
one byte each when plastic, a hash of `e` when static.

`pi` is a Feistel network on `Z_p x Z_q` with `p q = M`: with `e = L + p R`, each round replaces `(L, R)` by
`(L + F_k(R) mod p, R)` and the next by `(L, R + F_k(L) mod q)`. `F_k` is a 32-bit integer mixer. Each round is undone by
subtracting. `K` values are chosen so that `M < 2^32` per rule instance; a larger rule is split.

## 3. Self-similar expansion

A module (say 800 E and 200 I cells) is a leaf of a `b`-ary tree of depth `d`, so there are `b^d` modules. The distance of two
modules is the height `h` of their lowest common ancestor. A cell receives `K_h = K_0 rho^h` synapses from distance `h`
(rounded; `K_0` at `h = 0` is the module's own circuit), with a delay that grows with `h`.

For `h >= 1` the source block of a target is one of its `b-1` sibling blocks at height `h`: slot `a` uses the sibling at digit
distance `1 + (a mod (b-1))`, and a bijection inside the block pair, keyed by rule, block and slot group. Reverse lookup subtracts the digit
distance. So in-degree and out-degree stay exact at every level.

Genome: `module` (cell types, counts, parameters), `b`, `d`, `K_0`, `rho`, weights per type pair, delay per level, plasticity
constants, seed. Adding a level (`d+1`) leaves every existing synapse and its weight as it is.

## 4. What the genome predicts

Let `k_h` be the total coupling a module receives from distance `h`. For `tau dx/dt = -x + W x + noise`, `W` is an ultrametric matrix with

- `lambda_l = sum_{h<=l} k_h - k_{l+1}/(b-1)`, multiplicity `(b-1) b^(d-l-1)`, for `l = 0 .. d-1`;
- `lambda_d = sum_h k_h`, once.

With `k_h = g (1-rho) rho^h`: `1 - lambda_l = (1-g) + g rho^(l+1) (1 + (1-rho)/(b-1))`. At `g = 1` the timescales
`tau/(1-lambda_l)` are geometric in the level, and one module's spectrum falls as `f^-alpha` between the fastest and slowest corner with

`alpha = 2 - ln b / ln(1/rho)`, for `rho^2 < 1/b`; `alpha = 1` when `rho = 1/b`.

Checked before this spec by direct diagonalization (four trees, error at most 3.1e-15) and by fitting the summed spectrum (seven
`(b, rho)` pairs, error at most 0.007). Limit: at `g < 1` timescales saturate at `tau/(1-g)`, so the slope shows only near `g = 1`.
Whether a spiking network of this kind follows it is open, and is question Q1 below.

## 5. Criteria, fixed before the code

1. **Bijection.** `pi^-1(pi(e)) = e` for all `e` of three small rules with `n_s != n_t`, and for 1e6 sampled `e` of a rule with
   `M > 5e8`. The image of a small rule is all of `[0, M)`.
2. **Degrees.** In-degree and out-degree of an enumerated network equal the declared values for every cell and level, and every synapse of
   distance `h` joins modules at distance `h`.
3. **Randomness.** For one block of 2000 cells with `K = 50`: target counts per source decile pass a chi-square test at 0.01 after
   correction for the number of rules, and the second singular value of the adjacency matrix is within 10 % of a NumPy random network with the same
   degrees. Negative control: one Feistel round fails at least one of the two.
4. **Same simulation.** The network enumerated to an edge list and run through `simulate_adex` gives the same spikes at every step, and voltages within
   1e-3 mV, for 200 ms at 2000 cells, on the CPU, with excitation, inhibition and at least two delays. Control: another wiring seed gives other spikes.
5. **Same plasticity.** Weights after 200 ms equal those of a NumPy loop over the enumerated edges (float weights, tolerance 1e-5 relative).
   One-byte weights with stochastic rounding: the mean weight change agrees with the float run within three standard errors.
6. **Memory.** 1,024,000 cells, at least 1.0e9 synapses, every excitatory-to-excitatory weight plastic (one byte each, at least 5e8 of
   them): construct and run under a hard limit of 8 GB (`XLA_PYTHON_CLIENT_MEM_FRACTION=0.5` on the 16 GB card, preallocated), and
   report the peak from `memory_stats()`.
7. **Growth.** With depth `d` and `d+1` from one genome, every synapse of the smaller network is in the larger one with the same weight and delay.
8. **Activity.** For at least 1 s at full size: finite voltages, mean E and I rates between 0.5 and 30 Hz, no population silent or saturated. Compared with the
   same run with plasticity off.
9. **Reported without a threshold:** synaptic events per second, seconds of computing per simulated second, compile time, genome size in
   bytes against the bytes of the edge list.

Held out until the code is final: wiring seeds 401 to 405 for criteria 2 to 5, and seed 411 for criteria 6 and 8.

## 6. Questions after the kernel stands

- **Q1.** Do module rates of the spiking network show the timescale ladder and the slope of section 4, when `b` and `rho` are varied with total
  input fixed? Null: the same degrees with levels shuffled among modules.
- **Q2.** Sensory input: drive a subset of modules, measure how far up the tree the response travels, and whether plasticity makes a repeated
  stimulus smaller or sharper than a novel one, against plasticity off and against shuffled stimulus order.
- **Q3.** How small may a network be and still predict the rates of the billion-synapse one? The levels add input as `rho^h`, so the error should
  fall by about `rho` per level.

This is a circuit with some properties of cortex, tested one at a time. It is not a model of a mammalian brain, and no result here may be
worded as one.

## Amendments after the review

The criteria above are unchanged.

- 2026-12-22. Section 2 says a rule with `M >= 2^32` is split. The implementation refuses it with `ValueError` instead (and refuses a rule with `2^31` synapses or more in all, because synapse numbers index int32 arrays). Reason: no rule of the shipped genomes comes near the limit (largest instance `M` = 1.4e6), and splitting would add a key dimension that nothing exercises yet. A genome that needs it must change a degree or the module size.
- 2026-12-22. The wiring is a multigraph: about 11 % of the synapses of genome v2 repeat a source-target pair of their rule and some cells connect to themselves (see the module docstring). Section 2 promised exact in- and out-degree, which holds; it did not promise distinct pairs.

## Held-out result (2026-12-22)

The held-out genomes were run once each, at commit `5d59541b`, after the code was final. No criterion was changed.

- **Criteria 2 to 5, seeds 401 to 405** (CPU; `heldout_seed.py` replaces the genome seed of the five tests; `receipts/15_`): all five tests
  pass at each seed, 25 of 25. Criteria 1 and 7 had no held-out seeds; the ordinary tests cover them.
- **Criteria 6 and 8, seed 411** (genome v2, 1,024,000 cells, 1,070,899,200 synapses, 525,926,400 of them plastic; 0.5 s warm-up, 3 s measured):

| run | E Hz | PV Hz | silent cells | max cell Hz | finite V | overflow | peak bytes | limit bytes |
|---|---|---|---|---|---|---|---|---|
| bytes (`16_`) | 1.2335 | 5.7669 | 0 | 9.67 | yes | 0 | 1.435e9 | 7.873e9 |
| off (`17_`) | 1.2338 | 5.7672 | 0 | 9.67 | yes | 0 | 3.94e8 | 7.873e9 |

  Both criteria are met; the memory is that of JAX's allocator, as criterion 6 asks, without the CUDA context. Plasticity changes the mean rates by less than 0.03 %, so this regime shows that the plastic network runs, not that
  plasticity does anything useful in it.
- **Criterion 9** (no threshold; other jobs shared the GPU and the CPU, so the times are upper estimates): 43.8 s of computing per simulated second with
  bytes and 34.7 s without; 7.3e7 and 9.2e7 synaptic events per second of computing; compile time 10.8 s and 7.9 s. Written out as JSON with every default, the genome has
  1522 bytes; an edge list at 12 bytes per synapse would have 1.285e10.
