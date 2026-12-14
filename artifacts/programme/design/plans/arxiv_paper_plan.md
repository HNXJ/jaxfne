# jaxfne arXiv paper plan (Hamm 2026-10-25)

Goal G-0: submit one jaxfne paper to arXiv (q-bio.NC, cross-list cs.NE, CC BY 4.0) with 8 main
figures, 16 supplementary figures, references with DOIs (no cap, Hamm 2026-10-28), and checklist C1-C12 at 100/100.
Scope rule: every paper task names its figure (F1-F8, S1-S16) or checklist item (C1-C12). Work that
maps to none waits until Hamm amends this file (dated entry at the end). Releases 0.5.9 to 0.5.11
serve this plan first; 0.6.0 is the acceptance release (amendment 2026-10-26).

Framing (Hamm 2026-10-25): a methods and software paper with validation, theory first. TFNE is a
containment and composition language for neural models of different resolution; geometry, H-state
and plasticity, fast compute and augmentation, and alignment are its tested properties.
Main figures carry no negative results. Every negative, mixed or unresolved verdict is shown in a
supplementary figure and named in the main text.
Alignment means both: spec-to-claim agreement (SPECIFIED, IMPLEMENTED, TESTED, OBSERVED) and fit to data.
Replication set (at least 7): Brunel 2000, Izhikevich 2003, Potjans 2014, CAMINOS, Vogels 2011,
PCL (N'dri 2025), GSDR. Mejias 2016 and Destexhe 2009 are extras.

## Main figures

| Fig | Content | Evidence | Release |
|---|---|---|---|
| F1 | TFNE language: Emitter-Source-Field-Probe; CircuitSpec-construct-Model-simulate-Signals; relative quantities and calibration | doctrine (`tfne_algebra`, containment, relative-quantity grammar) | 0.5.9 |
| F2 | Geometry and containment from one neuron to a column to 20 areas; identity, topology, signs and positions kept through flattening | Atlas AT-10-N20, NeuronalTensor, S3 | 0.5.10 |
| F3 | H-state and HDP: RBS, RBD, HDP; neutral H recovers the base model; typed coupling maps | reduction-identity tests, S5 | 0.5.9 |
| F4 | Fast compute and augmentation: neuron-steps/s against N, compile against run, vmap ensembles, float32/64, Brian2, NEST and Jaxley baselines; observables under augmentation | benchmark prereg and receipts; ensemble study | 0.5.10 |
| F5 | Validation, emitters: Brunel 2000 Fig. 8 regimes; Izhikevich 2003 Fig. 2-3 on the public path | Brunel P3; Izhikevich v7 + E1 | 0.5.9 |
| F6 | Validation, circuits and geometry: Potjans 2014 microcircuit; CAMINOS Fig. 1 on the library path | Potjans P3; CAMINOS P6 v2 | 0.5.9 |
| F7 | Validation, plasticity and fit to data: Vogels 2011 inhibitory balance; PCL; GSDR fits | Vogels P3 (per-synapse rule); PCL criteria that pass; GSDR P3 | 0.5.9 |
| F8 | Alignment: claim coverage by status tier; fit-to-data summary across the replication set | claim ledger, dashboard data | 0.5.11 |

## Supplementary figures

| Fig | Content | Feeds |
|---|---|---|
| S1 | Notation table; each definition mapped to its public symbol and test | F1, C3 |
| S2 | Relative quantities and calibration transforms at semantic boundaries | F1 |
| S3 | Geometry property tests: round trip, permutation invariance, rigid transform | F2, C4 |
| S4 | NeuronalTensor schema and flattening | F2 |
| S5 | HDP reduction identity per registered rule | F3, C5 |
| S6 | Benchmark detail: CPU, GPU, Brian2, NEST, Jaxley | F4, C6 |
| S7 | Augmentation determinism and provenance | F4, C7 |
| S8 | Brunel sensitivity (dt, seeds, S2 and S3 runs) | F5 |
| S9 | Izhikevich Fig. 2 cell classes, eight criteria | F5 |
| S10 | Potjans per-population rates, CV, synchrony | F6 |
| S11 | CAMINOS detail: the R2 PV-SOM lag finding (mixed) | F6 |
| S12 | Vogels segment B and memory recall | F7 |
| S13 | PCL detail, including the signed T2 failure | F7 |
| S14 | GSDR fit detail and held-out seeds | F7 |
| S15 | Negative and unresolved registered results (traveling waves, NO_ADAPTATION, closed loop) | F8 |
| S16 | Extras: Mejias 2016, Destexhe 2009, kernel LFP and Jansen-Rit fields | F8 |

## References (at most 80)

Replicated papers 9; simulators and tools (JAX, Brian2, NEST, NEURON, Jaxley, NetPyNE, LFPy) 12;
plasticity and homeostasis 14; laminar and multi-area anatomy 12; fields and LFP 8; fitting and
optimization 9; reproducibility and preregistration 6; other 10. Each in
`docs/reference/references.md` with a Crossref DOI.

## Checklist (weights sum to 100)

| C | Item | Wt | Check |
|---|---|---|---|
| C1 | Alignment: claim ledger covers every manuscript claim with its status tier | 10 | script: 0 orphan claims |
| C2 | Evidence refrozen at the paper tag; each figure regenerates from a clean checkout | 8 | frozen manifest, one command per figure |
| C3 | Language: definition, symbol and test triples | 12 | S1 complete, 0 orphans |
| C4 | Geometry invariance tests and F2 | 10 | S3 tests fail on a broken invariant |
| C5 | H/HDP reduction identity and typed coupling | 10 | S5 per rule |
| C6 | Benchmarks: prereg, receipts, scaling, Brian2, NEST and Jaxley baselines where the model class applies | 10 | receipts hash-pinned |
| C7 | Augmentation ensemble study with provenance | 6 | two seeds change output; same seed reproduces |
| C8 | The 7 replications: preregs signed, public path, verdicts in F5-F7 or S-figures | 14 | F8 and S15 match the dashboard data |
| C9 | Reproducibility: lock file, Zenodo DOI, license, data and code statement | 8 | fresh-clone build of all figures |
| C10 | Manuscript current; references with DOIs; figures pass the visual-style audit | 7 | DOI check, render audit |
| C11 | Independent science review: second reviewer, then an external reader | 3 | findings fixed or recorded |
| C12 | arXiv mechanics: TeX builds on arXiv TeX Live; category; endorsement; ancillary files | 2 | arXiv preview compiles |

## Sequence

0.5.8: published 2026-10-26. 0.5.9: F3, F5-F7 lanes (Izhikevich E1, Potjans P3, CAMINOS S2 rerun,
Vogels rerun and P3, PCL R2-R5, GSDR prereg and P3), S1. 0.5.10: F2, F4, S3, S6, S7, S16. 0.5.11:
manuscript rewrite, refreeze (C2), review (C11), arXiv (C12). 0.6.0: acceptance. Packages:
archived `/mnt/f/warehouse/jaxfne/archive_pre_v0514_2026-12-10/artifacts/etudes/meta/plans/release_plan_0.5.9-0.6.0.md`.

## Amendments

- 2026-10-26 (Hamm): 0.6.0 is the post-peer-review and acceptance release, a hard and complete one.
  Submission moves to 0.5.11, the release after 0.5.10 (the dispatcher's numbering); F8 and the
  0.6.0 sequence items move with it.
- 2026-10-26 (Hamm, H1): F1 is frozen fig01, F3 is frozen fig06, S15 is frozen fig05; fig02–04 and
  fig07 stay frozen evidence outside the paper.
- 2026-10-26 (Hamm, H2): D21 maps to `jaxfne.emitters.resolve_edge_weight`; D34 becomes the public
  `jaxfne.emitters.rbd_recurrent_gain`.
- 2026-10-26 (Hamm, H4): the publication ledger keeps CL-1 to CL-26; the E2 V1/V2 claims are CL-27 to
  CL-34. H5: LICENSE names Hamed Nejat; the data and code statement cites third-party inputs by DOI and
  licence and never redistributes them.
- 2026-11-02 (Hamm): a jaxfne short paper, non-archival, goes to the NeuroAI 2027 workshop (AAAI 2027,
  Montreal, 2027-02-22/23; 4 pages, references excluded; double-blind; AAAI-27 author kit; OpenReview;
  deadline 2026-11-20 23:59 AoE, UTC-12, decisions 2026-12-05; per the OpenReview submission form read
  2026-11-02: short papers are non-archival, the bar on concurrent submissions binds archival submissions only,
  every author needs an OpenReview profile and is asked to join the reviewer pool): the TFNE language and the pre-registered replication
  programme with its failures reported. It reuses F1 and the 0.5.9 validation evidence and does not
  replace the arXiv paper. jomission drops its engine row and submits its column paper separately.
  Submission on OpenReview is Hamm's act.
- 2026-11-19 (Hamm, directive "Execute the 15-Stage TFNE Manuscript Programme", Option A: unified
  mathematical and computational framework): the paper follows the fifteen stages below, scored as
  workflow completion (done 1, started 0.5, else 0; score = 100 x credit / 15) beside the unchanged
  C1-C12 weights. The eight main figures become: 1 TFNE theory and architecture; 2 heterogeneous emitter
  composition; 3 geometry and source-field mapping; 4 ephaptic feedback and ablations; 5 H-state
  multiphysics if validated, else a verified numerical or compositional result; 6 multiscale observation
  operators; 7 published-model replications, failures included; 8 scaling and validity boundaries.
  Read by the main session as superseding, for the main figures only, the F1-F8 table and "main figures
  carry no negative results" (Fig 7 shows failures). C1-C12 keep their weights and checks; a check naming
  an old figure reads the new one carrying that content (F2 -> 3, F3 -> 5, F4 -> 8, F5-F7 -> 7, F8 -> 7).
  H1's frozen mappings (F1 = fig01, F3 = fig06, S15 = fig05) are audited at stage 12 before any change.
- 2026-11-22 (Hamm, ruling on O-7, table inspected at dev 007dd80e): the fifteen-stage table below is the
  authoritative TFNE manuscript workflow. Adopted: each stage's scope, evidence, exit check and
  non-writing reviewer's ACCEPT; the 2026-11-19 eight-figure mapping, negative replications in Fig 7
  included; the status words, which grade evidence maturity and do not by themselves close a stage; the
  workflow score (baseline 43/100) separate from C1-C12 (0/100 until their registered checks run),
  neither implying scientific validity. Existing freezes, claim limits, C1-C12 weights and mandatory
  gates stand; H1's mappings change only after the stage-12 audit. Stage 15 needs every registered
  publication check, independent review and Hamm's explicit submission authorization. The ruling
  authorizes no push and no freeze change.

## Fifteen-stage programme (2026-11-19)

Baseline: jaxfne `_temp_tfne-manuscript` at 022da7a0 (dev c892ba30 plus T-86); main e0160dfc. Status
words: PROPOSED (written), IMPLEMENTED (in code), TESTED (a test that can fail), VERIFIED (independent
review). A stage closes only on its exit check and a non-writing reviewer's ACCEPT.

| Stage | Status | Evidence at baseline | Closes when |
|---|---|---|---|
| 1 Scope, novelty, claims | started | gate below; task-feas-review verdict NARROWED; claim ledger CL-01..CL-34 (`artifacts/publication/publication_claim_ledger.json`) is the wave-estimator paper's | headline ruled (narrowed core, below); every primary claim has a distinguishing property, evidence requirement and limitation, reviewed |
| 2 Mathematical theory | started | `docs/theory/doctrine/` (`tfne_algebra`, `rbs_rbd_hdp`, containment), `docs/theory/source_field_equations.md`; task-feas-review found 6 material inconsistencies (gaps below) | the gaps below resolved or scoped; independent math review finds no material inconsistency |
| 3 Implementation, reproducibility | started | `CircuitSpec -> construct -> Model -> simulate -> Signals`; frozen manifest of the old figure set | each demonstrated feature has a public or documented path and a receipt |
| 4 Numerical verification | started | delay-boundary, determinism (release plan C2), segmented-continuation (methods §4) tests | mandatory numerical gates pass or restrict claims |
| 5 Heterogeneous emitters | started | five families registered; two families in one tensor are refused (`jaxfne/neuronal_tensor.py:2953-2959`) | three families validated, heterogeneous composition shown (expansion after the core, owner ruling below) |
| 6 Geometry and fields | started | A3 geometry tests; kernel LFP; P-056 open | field kernels checked against analytic cases within stated domains |
| 7 Ephaptic coupling (outside core) | started | `jaxfne/hdp_rules_ephaptic.py`, alpha = 0 identity test | an effect attributable to the operator, with zero, shuffled and perturbed controls, or experimental-only |
| 8 H-state (outside core) | started | RBS/RBD/HDP kernels; reduction-identity tests | only validated components enter Results |
| 9 Multiscale observables (EEG/MEG outside core) | started | linear proxy operators (methods §6); no physical solve | one circuit, several independently checked observables |
| 10 Replications | started | lanes and verdicts in `dashboard/data/replications.json` | at least 7 auditable records, negatives kept, reviewer verdict each |
| 11 Scaling | started | B1 prereg signed, no scored run (release plan B2) | matched-accuracy benchmark receipts |
| 12 Figures | started | frozen fig01-fig07 of the old paper | every figure: generator, provenance, frozen inputs, independent check |
| 13 Manuscript | started | `artifacts/programme/paper/publication/manuscript/` (wave-estimator paper, CL-01..CL-21) | complete draft, no unsupported primary claim |
| 14 Review and lock | not started | | reviews ACCEPT; owner-approved methodological lock |
| 15 Publication verification | not started | | C1-C12 = 100; gates pass; owner authorizes submission |

Workflow 2026-11-19: 13 started, 0 done = 6.5 / 15 = 43/100. C1-C12: 0/100 scored (no item's registered
check run at this baseline). Mandatory gates: broad gate and CI per promoted SHA (`artifacts/state.md`).

### Stage 2 gaps (found 2026-11-19, corrected by task-feas-review; each has a todo row)

- Ephaptic operator (task-ephaptic): the code computes Phi_i = alpha (mean over neighbours of v_j - v_rest), with row
  normalization (`jaxfne/hdp_rules_ephaptic.py:73-77,95-108`): a lateral mean-field voltage drive. It is
  not gap-junction algebra (that is sum_j g (v_j - v_i)), and as an HDP rule with dH = 0 and no W target it
  is neither RBD nor HDP. alpha is 1/ms on the Izhikevich route and per step on LIF; the lag is 2 steps and 1.
  The rule never reads F's output, so the upstream-feed prohibition holds formally; the defect is that two
  non-equivalent objects are both named Phi. A uniform extracellular potential does not polarize a point
  neuron, so C_eph cannot be derived from the source-field chain for point emitters (inferred, cable
  physics). Action: rename it a distance-weighted lateral voltage coupling, fix its units per route, and keep
  it out of the core claim.
- Source (task-source-scope): Q_t = s_scale (I_native + g_spk s) (`methods.md` Eq. 5) reads drive and noise as well as
  state, so S maps (X, input) -> Q, and it has no transmembrane current balance; LFP, CSD and EEG/MEG
  readouts from it are proxies (`methods.md` §6). The kernel-LFP path (`jaxfne/fields/kernel_lfp.py:286-296`)
  maps spike counts through cable kernels whose currents sum to zero (`tests/test_kernel_lfp.py:32`): a
  separate factorization, spikes -> kernel, not an instance of S -> Q -> F. `jaxfne/fields/head.py` applies
  textbook sphere leadfields (Sarvas 1987, Frank 1952) to Q.
- Factorization (methods-era notation; S1 form (h, x) -> 𝒮 -> Q -> ℱ -> Φ -> 𝒫 -> y^𝒫) holds on the Izhikevich
  route only: adex and hh refuse `field()` and `probe()`: adex because its allowlist has no field or probe entry
  (`jaxfne/_construct_adex.py:35-95`; `refuse_adex_configuration` :209 refuses any non-default unconsumed field); for hh only the comment at `_construct_core.py:530` asserts it (refusal site not located).
- H (task-hinv): the barrier term of `methods.md` Eq. 7 makes (H_min, H_max) forward-invariant in continuous
  time; the clamp guards explicit-Euler overshoot. Boundedness and stability are separate claims; W3b gives
  S = 0 and X = 1944, so stability is unresolved. H is outside the core claim.
- Discrete map (task-dmap): trace rules, PCL and spike/dt drives are finite differences divided by dt, the
  ephaptic and PCL rules jump, and HDP weights read H_{t+1} (`jaxfne/hdp_rule.py:546-549,559,596-612`). The
  executed system is defined by the discrete map (h_t, x_t; s) -> (h_{t+1}, y_t); dH/dt = F_H and
  dW/dt = F_W are per-rule generators that need a stated consistency order and a dt-refinement test.
- Geometry units (task-units-csd, mapped 2026-11-19): one unit per layer, read from code.

  | Layer | Unit | Evidence |
  |---|---|---|
  | TFNE declaration | fraction of the sampled (area, layer) block, [0,1] per axis | `tfne_algebra.md:91-100`; `tfne.py:3186-3192` |
  | realized x, y | mm: lo + f·span on [-R, R], R = `column_radius_mm` (0.25), plus area offset | `_construct_population.py:505-529` |
  | realized z | mm: `layer_fractions` x `column_height_mm` (1.60) | `_construct_population.py`; P-066, merged 04f6845b |
  | delays | ms, round(τ/Δt) steps; distance-derived delays read `NeuronalTensor` mm | `tfne.py:3194-3196`; `neuronal_tensor.py:96-103,349-364` |
  | field proxy, CSD proxy | relative depth z / `column_height_mm`: contacts `linspace(0, 1)`; dz in the same units | `fields/proxy.py:266,283-285,1376` |
  | kernel LFP | µm | `fields/kernel_lfp.py:9,25` |
  | EEG/MEG (outside core) | m | `fields/head.py:16` |

  The calibration map from TFNE fractions to positions covers x, y and z (mm); distance rules read one unit
  (P-066, ruled 2026-11-19, merged 2026-11-22).
- CSD (task-units-csd, resolved 2026-11-19): CSD = q under the declared equation ∇·(-σ_e∇φ_e) = q
  (`source_field_equations.md:162,205`); the shipped proxy is -∂²φ_e/∂z² without σ_e (`csd_tensor`,
  `fields/proxy.py:1376`), an estimate of q/σ_e along depth. The ∇·q statements are corrected in
  `source_field_equations.md` (:46, :87, :264, :362) and `computation_basis.md:143`.
- Notation (task-notation): collisions are inside the sealed doctrine itself: x is upstream input
  (`tfne_algebra.md:20`) and neural state (`rbs_rbd_hdp.md:156`, `methods.md:13-14`); u is the recovery
  variable (`methods.md:11,14`) and input (`rbs_rbd_hdp.md:161`); s is static state (`tfne_algebra.md:23`)
  and the spike vector (`methods.md` Eq. 5); P is proportions (`tfne_algebra.md:116`) and the probe operator;
  O is composition (`tfne_algebra.md:235`) and an operator in (E,S,F,P,O,A); F is the field operator and
  F_H/F_W; Phi is the field output and the ephaptic term; "effective" means p_eff and causal ΔX
  (`relative_quantity_grammar.md:21,135-137`). One notation table (S1) over doctrine, methods and code, then a
  rename pass. Working mapping, directive to sealed language:

| Directive | Sealed language / code | Note |
|---|---|---|
| x (neural state), its ODE | part of h (kernel carry: v, u, synapses, spikes) | the discrete map defines the system; the ODE is the per-family generator |
| external input | x (typed upstream boundary) | drives and stimuli; u stays the recovery variable |
| h (H-state), dh/dt = H(...) | H inside h; RBD dH/dt = F_H, HDP dW/dt = F_W (`rbs_rbd_hdp.md`) | Gamma_H implemented into emitter and weights only |
| G (geometry), theta | s (static: topology, parameters, geometry) | units differ by layer (relative, mm, µm, m); gap above |
| s = S(x, h; G) | Q = S_psi(X, input), relative source (`methods.md` Eq. 5) | no current balance |
| phi = K[s] | Phi = F_gamma(Q), post hoc on frozen traces (`methods.md` §1) | linear proxy; kernel LFP is a separate path |
| lambda_eph C_eph(x, phi) | `ephaptic_field` rule, alpha (`hdp_rules_ephaptic.py`) | lateral voltage coupling; reads v, not Phi |
| y_m = P_m(s, phi, h; G_m) | Y = P_eta(Phi) | probes |

### S1 notation for the core paper (task-notation; reviewed 2026-11-19: REVISE, then ACCEPT with minors folded)

Inventory: 221 symbol-meaning rows over the doctrine, `methods.md` and code, 47 base letters or words with two or
more meanings (scratch `D:/tmp/_temp_ms/notation_inventory.md`, every file:line resolved by
`_temp_check_inv.py`). Rules: (1) the sealed `tfne/2` symbols win, as written there (`tfne_algebra.md:15-49,
85-120,237`: 𝒜, x, y, h, s, 𝓘, O, X, N, P, G, C, L, k, D + K_D); (2) observation-chain operators are calligraphic
and carry no parameter subscript (their parameters live in s); (3) a bare symbol names one object, and a
decorated variant may name another only when the bare one is not used for it; (4) out-of-core symbols (H-state,
ephaptic, EEG/MEG, relative grammar) keep their doctrine letters and stay out of the core text. `methods.md` is
the wave-estimator paper's (CL-01..CL-21, frozen evidence) and is not rewritten. First review (2026-11-19):
REVISE, 4 material findings, folded here.

| Object | Symbol | Replaces (collision) | Code name |
|---|---|---|---|
| model, typed boundary | 𝒜; x : 𝒜 : y | containment's operator role "O" in (E,S,F,P,O,A) | `realize` (`jaxfne/tfne.py:2617`) |
| upstream input, output | x, y; probe part of the output y^𝒫 | rbs input u_t; methods state x_t; readout Y | `Configuration.drive` (`_config.py:1828`); `Signals` (`_signals.py:545`) |
| mutable carry, static state, initial carry | h, s, h_0 | methods spike vector s_t | scan carry (`emitters.py:2397`) |
| composition rules, rule index; replication | O[k], X[k]; 𝒜^n | activity state X (methods; algebra :237 runtime meaning, retired in core text) | `compile_connection_rules` (`connectivity.py:1074`) |
| projection, exclusion | >, <, <>; ≯, ≮ | | `compile_connection_rules` |
| cardinality, proportions, geometry | N, P, G | probe operator P; G(H) | `NeuronalTensor` (`neuronal_tensor.py:1270`), `Geometry3D` (:221) |
| cell-type domain, subdivision | C, L, L[C] | C_p, C(H), L layer, L_HDP | `NeuronType` (:232), `Layer` (:294) |
| completion | D + K_D | K neighbour count (methods) | JDNA (`tfne_algebra.md:49`, `tfne_jdna_boundary.md`) |
| block-provenance map | 𝓘 | input current I(t) | `tfne.py:2483-2513` |
| execution normal form, step | (h_t, x_t; s) ↦ (h_{t+1}, y_t); Δt | ODE layer as definition (task-dmap) | `simulate` (`_construct_core.py:104`) |
| membrane potential, recovery | v, u | u as input | carry `v, u` (`emitters.py:2397`) |
| external input current | I^ext_t | I(t); J (current density in `fundamental_laws.md:41`) | `current_native` (`emitters.py:304`) |
| spike indicator per step | o_t ∈ {0,1}^N | s_t, r_i; n (exponent of 𝒜^n) | `prev_spikes` (`emitters.py:2397`) |
| emitter, its parameters | E_θ, θ | angles θ (use ϑ), thresholds θ_A (use c_A) | `_izhikevich_dv_du` (`emitters.py:304`) |
| weights; delays | W; τ_ij in ms, round(τ_ij/Δt) steps (`tfne.py:3195`) | d_m (d stays the Izhikevich reset) | `make_edge_list_from_dense` (`emitters.py:1214`) |
| neuron positions, conduction velocity | 𝐫_i (unit per layer, task-units-csd), v_cond | x position, R ring radius | `Geometry3D` |
| source, field, probe operators | 𝒮, ℱ, 𝒫 | S spike trains; F_H, F_W; P proportions; η plasticity rate, γ band | `_source_proxy_from_components` (`emitters.py:36`), `project_laminar_sources` (`fields/proxy.py:222`), `compute_readout` (`_model_readout.py:138`) |
| relative source, field proxy, readout | Q_t = 𝒮(h_t, x_t), Φ = ℱ(Q), y^𝒫 = 𝒫(Φ) | Q = S_ψ(X); Φ as the ephaptic term | Izhikevich route only |
| CSD proxy; physical source density | -∂²Φ/∂z²; q (CSD = q under the Poisson equation, task-units-csd; q is physical, Q_t relative) | CSD ∝ ∇·q | `csd_proxy_probe` (`fields/probes.py:612`) |
| kernel LFP | Φ^ker = 𝒦 ⊛ o, kernels 𝒦 | K (neighbour count, K_D); presented as 𝒮 -> ℱ | `kernel_lfp` (`fields/kernel_lfp.py:286`) |
| reduction map of extension e | ℛ_e | R_k (update map), R(H); k (rule index) | tests named in task-n2-plant (not yet a table) |
| "effective" | only p_eff | causal ΔX: write "intervention effect" | none (prose rule) |

Text fact for the new methods (checked 2026-11-19): the `VIP` and `I` presets are Izhikevich 2004 class-1
cells and run 0.04v² + 4.1v + 108; every other preset runs 0.04v² + 5v + 140 (`jaxfne/emitters.py:124-134`;
`_v_coefs` :295, called at :667; consumed in `_izhikevich_dv_du` :312; P-054, Hamm 2026-11-02). The old `methods.md:38` gives one form; whether its frozen
runs predate P-054 is unchecked.

## Feasibility and novelty gate (Hamm 2026-11-19)

The first deliverable is this gate, not a draft. Four outputs; no expensive experiment, GPU run or new
replication starts before G4 returns a verdict. H-state, EEG/MEG and ephaptic coupling are secondary: they
enter the paper only as validated, and an unvalidated one never blocks the core framework paper.

| Output | Content | Home | Status |
|---|---|---|---|
| task-feas-novelty | TFNE against established frameworks, by mathematical or computational property | below | reviewed, revised |
| task-feas-matrix | each capability: SPECIFIED, IMPLEMENTED, TESTED or VERIFIED, with its file | below | reviewed, revised |
| task-feas-repl | each published-model lane: frozen criteria, verdict, discrepancies, missing receipts | below | reviewed, caveats added |
| task-feas-review | independent critic: mathematical consistency, novelty, claim scope | below | NARROWED |

Gate verdict options: PUBLISHABLE CORE (name the claims), NARROWED (name what drops), NOT DEFENSIBLE.

### task-feas-review verdict (2026-11-19, independent critic, read-only at 912745e9; 16 findings, 13 material)

NARROWED. The defensible core:

1. A specification language with fail-closed realization and a recorded path/slice/rule/edge provenance map
   (N1, narrowed; modest novelty, pending a feature comparison with NeuroML/LEMS, NineML, PyNN, NetPyNE).
2. Per-extension reduction identities as verification contracts (N2; a verification property, not a novelty).
3. A preregistered replication record with negatives kept: `caminos` and `destexhe2009` have verified
   `jaxfne.tfne` parity (`tests/test_tfne_replication_lanes.py`; external Poisson drives and emitter-parameter
   overrides remain outside `tfne/2`), while the other 7 scored lanes remain simulator validation on the
   public API.

Dropped from the core claim: N3, N4, H-state, EEG/MEG, ephaptic coupling, and the headline "unified framework
composing models of different resolution", which the code refuses (`jaxfne/neuronal_tensor.py:2953-2959`:
one emitter family per tensor). The critic ran `tests/test_hdp_rules_ephaptic.py` (11 passed) and
`tests/test_hdp_zero_rule_public_identity.py tests/test_kernel_lfp.py` (53 passed). Full report: scratch
`D:/tmp/_temp_ms/G4_review.md` (not tracked; its findings are folded into this plan and the TASK todo rows).

Owner ruling (Hamm 2026-11-19): (a), "start narrowed core, we will expand as we go". The narrowed core is the
paper now; a dropped item re-enters the claim only when it earns validated evidence (mixed-family circuits first,
stage 5). None blocks the core.

### G1 Novelty comparison (reviewed; rows about other tools are inferred until checked against their papers)

Several properties are not new and cannot carry the claim: several neuron models in one network (Brian2, NEST,
NetPyNE, BrainPy do this), differentiable simulation in JAX (Jaxley, BrainPy), declarative network specification
(NeuroML, NineML, PyNN, NetPyNE), forward models to LFP/EEG/MEG (LFPy, hnn-core, TVB; physically grounded where
ours are proxies).

| Framework | Already provides |
|---|---|
| Brian2, NEST, GeNN, Arbor | equation- or library-defined networks; mixed neuron models in one network; NEST and Arbor scale |
| NEURON + NetPyNE + LFPy/LFPykit | declarative specs; LFP/EEG from multicompartment transmembrane currents |
| NeuroML, NineML, PyNN | simulator-independent model description |
| Jaxley | differentiable multicompartment simulation in JAX |
| BrainPy / brainstate, Norse, snnTorch | differentiable spiking networks with several neuron models |
| The Virtual Brain; neural mass and field models | population dynamics on connectomes with EEG/MEG forward models |
| hnn-core | laminar model with a calibrated dipole-to-EEG/MEG link |

Candidate distinguishing properties, each with the test that would falsify it:

| ID | Property | Evidence needed | Falsified if |
|---|---|---|---|
| N1 | A recursive composition calculus (O/X, replication, frontiers, typed ordering; `tfne_algebra.md`) with fail-closed realization and a block-provenance map (path -> contiguous slice, slice -> leaf path, rule -> edges) | formal semantics; feature comparison with NeuroML/LEMS, NineML, PyNN (`id_to_index`), NetPyNE (per-connection rule labels); compiler at `tfne/2` or a claim scoped to the conformant subset | those tools provide frontier-based composition operators with refusal (unverified for NineML) |
| N2 | Reduction identities as verification contracts: disabling an extension returns the base run bitwise on the same backend (edge_list; dense differs, P-057, P-062) | per-extension table, each with a planted-break test | kept as a quality property; not claimed as novel |
| N3 | Dropped (task-feas-review): 3 of 8 HDP rules return dH = 0, Gamma_H reaches emitter and weights only, H versus aux is a storage choice; typed slow-state coupling exists in NMODL `USEION`, NEST `volume_transmitter`, LEMS Requirement/Exposure | | falsifier fired |
| N4 | Dropped: `QuantityKind` is vocabulary only (`jaxfne/hdp_rule.py:34-45`), enforced by a prose lint; Brian2, BrainUnit and LEMS check dimensions | | falsifier fired; kept as a reporting convention |

Feasibility reading after review: the paper is a methods paper on N1 (narrowed), with N2 as its verification
discipline and the replication record as simulator validation (with `caminos` and `destexhe2009` verified
through `jaxfne.tfne`, while the other 7 scored lanes remain on the public API and external Poisson drives
and emitter-parameter overrides remain outside `tfne/2`). It expands toward a framework paper as mixed-family
circuits run through one factorization (owner ruling above).

### G2 Evidence matrix (2026-11-19, at 022da7a0; inventory `D:/tmp/_temp_ms/inventory.md`, not tracked)

VERIFIED means an independent reviewer's verdict on the capability itself; none holds one yet. Classes below
include task-feas-review's corrections.

| Capability | Highest class | Evidence | Missing for the paper |
|---|---|---|---|
| N1 composition calculus | TESTED, partial | sealed `tfne/2` (`docs/theory/doctrine/tfne_algebra.md`); compiler built against `tfne/1`, 8 clauses not conformant (S6, S8, S9, S11-S14, S25; :163-174); block map `jaxfne/tfne.py:2483-2513`, round trip `tests/test_tfne_algebra.py:431-450` (`test_flatten_inspect_round_trip`) | formal semantics; feature comparison; conformance or scoped claim |
| N2 reduction identities | TESTED, same backend | `tests/test_hdp_reduction_identity.py:398`, `tests/test_hdp_zero_rule_public_identity.py:56` (edge_list backend), zero-delay bit equivalence (`methods.md` §4), ephaptic alpha = 0 (`tests/test_hdp_rules_ephaptic.py:115`, `:171`) | extension table with planted breaks (task-n2-plant) |
| H-state (dropped from core) | IMPLEMENTED, emitter-local; SPECIFIED for S, F, P | 8 registered HDP rules: 5 in `jaxfne/hdp_rule.py:477-618`, plus PCL, Vogels iSTDP, ephaptic, of which 3 return dH = 0 | none for the core |
| Relative quantities (dropped from core) | SPECIFIED | `docs/theory/doctrine/relative_quantity_grammar.md` (duplicate row :41-42; m classed B at :19, R at :40); `QuantityKind` vocabulary only | none for the core |
| Emitter families | TESTED per family; heterogeneous REFUSED | registry `izhikevich`, `lif`, `glif` (registered, not routed), `adex`, `rate` (`jaxfne/emitter_registry.py:106-110`, `jaxfne/neuronal_tensor.py:93`); two families in one tensor raise (`neuronal_tensor.py:2953-2959`); adex refuses `field()`/`probe()` (`_construct_adex.py:35,209`), hh unlocated; HH and Jansen-Rit outside the registry | expansion after the core; stale comments `neuronal_tensor.py:89-91`, `_construct_core.py:535-538` |
| Geometry | TESTED | `Geometry3D`, `NeuronalTensor` (mm); `tests/test_geometry_invariants.py:112,136,192`; `tests/test_laminar_z_mm.py`; A3 mutation receipt (release plan) | none (positions in mm on all axes, P-066) |
| LFP, CSD proxies | TESTED | `jaxfne/fields/probes.py:536,612`; `jaxfne/fields/proxy.py:1376` | proxy status kept in text |
| Kernel LFP | TESTED | `jaxfne/fields/kernel_lfp.py:286`; current balance `tests/test_kernel_lfp.py:32`; P-056 open (deep-layer power) | P-056 |
| EEG/MEG | TESTED (sphere leadfield) | `jaxfne/fields/head.py:227,258`; `tests/test_head_forward.py` | conductivity and source-physics statement; secondary |
| Ephaptic (dropped from core) | TESTED as a lateral voltage coupling | `jaxfne/hdp_rules_ephaptic.py`; `tests/test_hdp_rules_ephaptic.py` (11 passed in review) | rename and per-route units (task-ephaptic); no derivation possible for point emitters |
| Differentiability | TESTED | `jaxfne/optim/`, surrogate spike (`jaxfne/emitters.py:318`); `tests/test_gradient_checks_v0417.py` | gradient check against finite differences named in text |
| Scaling | SPECIFIED | B1 prereg signed 2026-11-06; no scored run (release plan B2) | matched-workload receipts; secondary for the gate |

### G3 Replication inventory (2026-11-19; registry `dashboard/data/replications.json` generated at dev d30e7418, 2026-11-12)

| Lane | Frozen criteria | Latest verdict (file) | Path | Discrepancy or missing |
|---|---|---|---|---|
| Brunel 2000 | P3 v4 signed 2026-10-19 | close, Q1-Q3 pass (`brunel2000/RESULT_P3.md:3`) | public API | registry says "reproduced (conditional)"; Q3 reading chosen after a failed pilot |
| Izhikevich 2003 | P3 v7, v8.2, P6 v2 signed | P6 PASS Q1-Q5 (`izhikevich2003/RESULT_P6.md:9`); P3 v7 FAIL, v8.2 passes post hoc | public API; NumPy oracle | post hoc pass counts as partial; registry verdict null |
| Potjans 2014 | P3 v2 signed 2026-11-02 | off (`potjans2014/RESULT_P3.md:3`) | public API | no oracle; registry null |
| CAMINOS | P3 v6, v7; P6 v2 signed | P6 PASS; P3 PASS under v7 after v6 R4 failed; PV-SOM lag 6.47 vs 8.5 ms off | public API; JAX oracle | registry "mixed" |
| Vogels 2011 | P3 v4 signed 2026-11-02 | off, R-E 4.13 Hz (`vogels2011/RESULT_P3.md:3`) | public API | registry null |
| PCL (N'dri 2025) | Fig 3 v4, v5, R4b signed | FAIL at v4, v5, R5-exact, R5-approximate (`pcl/prereg/P3_fig3_r5_approx_result.md:10`) | core equals numba oracle on 16 pilot files | P-055 attributed |
| GSDR | P3 fit signed 2026-11-01 | FAIL, 0 of 5 seeds (`gsdr2026/RESULT_P3_fit.md:10`) | UNKNOWN | doi:10.1371/journal.pone.0354021 (PLoS One 2026; Hamm 2026-11-19, `gsdr2026/SOURCE_P1.md:3`); route not yet checked |
| Destexhe 2009 | P3 v3 signed 2026-11-02 | FAIL, 0 of 5 (`destexhe2009/RESULT_P3.md:3`) | public API | registry null |
| Jansen-Rit 1995 | P3 v1, signed by the keeper agent on Hamm's standing go (erratum) | PASS 5 of 5, conditional on a declared hold and RK4 | lane scripts | signature by agent; approximate integrator |
| Mejias 2016 | P3 unsigned | none | public API | not scorable |
| lee2025, mazzoni2015, pcl_h, qlearning | none | none | | notes or task lanes; not replications |

Nine lanes have signed criteria and a scored verdict: 4 positive (Izhikevich P6, CAMINOS P6, Jansen-Rit
conditional, Brunel close), 5 negative or off (Potjans, Vogels, PCL, GSDR, Destexhe). None has an independent
reviewer verdict yet. Registry fields lag the RESULT files, and `scripts/check_replications.py` reads
`dashboard/sources.json`, not `replications.json`.

Caveats added by task-feas-review (each must appear beside its record in the paper):

- Brunel: band (b) was chosen with both pilots known; under the declined band E5 fails
  (`brunel2000/PREREG_P3_v4.md:33-48`, `RESULT_P3.md:29`); at half size Q2 at D fails (S1).
- Izhikevich: the paper's N2 claim stays failed (`izhikevich2003/RESULT_P6.md:10-11`).
- GSDR: fits ran on the `single` morphology, evaluation on `reference`.
- Vogels: manifests label the backend `cpu`; the GPU ran.
- Seven of the 9 scored lanes run on the public API without `jaxfne.tfne` (simulator validation); `caminos`
  and `destexhe2009` have verified `jaxfne.tfne` parity (`tests/test_tfne_replication_lanes.py`), with
  external Poisson drives and emitter-parameter overrides remaining outside `tfne/2` (task-repl-tfne).
- Receipts live off-repo (Brunel on C:, which host policy may wipe; others on F:). A record counts as auditable
  only once its receipts are copied or hash-anchored in a durable tracked location (task-receipts).
