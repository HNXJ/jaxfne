# TFNE Operator Doctrine

Indexes the per-stage operator contract (domain, codomain, tensor rank,
class, assumptions, units/status) for the seven-stage TFNE pipeline. Introduces no
new operators, claim levels, or grammar; every fact below already exists in code
or in the linked pages; this page is the single table that ties them together.

## Purpose

jaxfne computation is organized as one pipeline:

```text
Emitter -> Source -> Field -> Probe -> Objective -> Optimizer -> Manifest
```

Per [Configuration Grammar](../guides/grammar/configuration_grammar.md), the operator chain and
the fluent `Configuration` builder chain are two views of one system:
`Configuration` is the declarative specification, `construct()` the compiler,
and the operator chain below its output. This page adds the per-stage contract
table, gathered from where each fact is declared:

- [Tensor-Network Ancestry](tensor_network_ancestry.md): the basis-transform
  cascade (Emitter basis -> Source basis -> Field basis -> Readout basis) and the
  bridge-terms table.
- [Mathematical Glossary Flow](mathematical_glossary_flow.md): the formal
  equation, term glossary, and run boundary for each stage.
- [Computation Basis](computation_basis.md): canonical tensor shapes and the
  `field_regime` gating rule.
- [Source/Field Equations](source_field_equations.md): source bookkeeping and the
  forbidden double-counting pattern.
- [Tensor-Field Workflows](../guides/readout/tensor_field_workflows.md): the probe-operator
  tensor form.

This page indexes those contracts and does not give their derivations.

---

## The seven-stage contract table

| Stage | Domain | Codomain | Tensor rank | Class | Key assumption | Units / status |
|---|---|---|---|---|---|---|
| **Emitter** | parameters `theta`, input `u(t)`, initial state | state trajectory `z(t)` | rank-2 `[T, N]` | dynamical | Izhikevich default; explicit `PRNGKey` required; Relative-value state | mV / ms; `claim_level = "computational_scaffold"` |
| **Source** | state `z(t)`, drive `I(t)`, spatial basis `chi(x)` | source density `q(x,t)` | rank-2 `[T, N]` | source projection | no synaptic double-counting (see Source/Field Equations); Relative-value coefficients | relative units; `source_calibration_status` |
| **Field** | source density `q` | `lfp_proxy`, `csd_proxy` | rank-2 `[T, n_contacts]` | field projection (declared and unsolved) | isotropic conductivity assumed; the field equation is declared and unsolved (`field_solver_status = "linear_solver"`) | relative units; `physical_amplitude_calibrated = False` |
| **Probe** | field + source + state | channel readout `Y_c(t)` | depends on operator (eight operators) | readout | a proxy reading unless lead-field geometry is calibrated to real electrodes | relative units; see [Probe Operators](../guides/readout/probe_operators.md) |
| **Objective** | signals + declared targets | scalar/vector score | rank-0 / rank-1 | evaluation | strict mode raises on a non-finite score | dimensionless |
| **Optimizer** | objective + parameters | updated parameters | matches the parameter tensor | search / gradient | hard spike reset has no gradient without a surrogate; `Model.tune()` checks `gradient_path_safe()` | n/a |
| **Manifest** | full run state | JSON-safe report `dict` | n/a (a dict rather than a tensor) | bookkeeping / truth gate | write-once; `allow_nan=False` | n/a |

Every row's validation status is reported at runtime by `jaxfne.operator_status()`;
see [Tensor Operator Registry](../reference/api/readout/tensor_operators.md) for the live registry and
its symbol-to-stage mapping.

> **Scope note:** this table names stages in full (Emitter, …, Objective, …).
> Bare $O$/$P$ letters belong to the TFNE specification algebra, which consists of ordered
> composition and proportion maps, separate from these runtime stages (see
> [TFNE Algebra](doctrine/tfne_algebra.md)).

**On the name "Validation" for the final stage:** some external descriptions of this
pipeline label the seventh stage "Validation" rather than "Manifest". The codebase
has one final stage, `Manifest`, in the "bookkeeping / truth gate" class above; it
already includes the field-admissibility/source-conservation checks that live in
`jaxfne/validation.py` (`validate_source_field_status`, `make_field_operator_status`,
etc.; see [Field Validation](../reference/api/core/validation.md)) as part of producing that report.
There is no separate eighth "Validation" stage to implement; "Validation" and
"Manifest" name the same stage.

---

## Operator classes

The "Class" column groups operators by what they do, independent of their pipeline position:

| Class | Description | Example |
|---|---|---|
| Dynamical | Evolves per-neuron state forward in time | the Izhikevich emitter (`simulate_eig_izhikevich`) |
| Source projection | Maps state/drive into a spatial source density | `construct_source_tensor`, `project_laminar_sources` (source half) |
| Field projection | Maps a source density to a declared field proxy | `project_laminar_sources` (field half), `csd_tensor` |
| Readout | Extracts a channel-level quantity from field/source/state | the eight probe operators in [Probe Operators](../guides/readout/probe_operators.md) |
| Evaluation | Scores signals against declared targets | `rate_targets`, `rate_synchrony_targets` |
| Search / gradient | Updates parameters from an objective | `agsdr`, `gsdr`, `optax_adam`, `random_search` |
| Bookkeeping / truth gate | Produces a JSON-safe report without changing simulation state | `manifest`, `run_receipt`, `validate_source_field_status` |

A solver class: a stage that solves rather than declares the field equation, is
reserved and not implemented. See [Tensor Electromagnetics Scope](tensor_electromagnetics_scope.md)
and the "Full electrodynamic solver" row in [Limitations and future plans](../reference/project/limitations_and_future_plans.md).

---

## N2 Extension Reduction-Identity Table

Each N2 dynamical or plasticity extension satisfies a same-backend bitwise reduction identity under its neutral condition and has a paired planted break that turns that identity check red:

| Extension | Neutral condition | Same-backend identity invariant | Planted break | Test reference |
|---|---|---|---|---|
| Core registered HDP rules (8 rules) | Zero weight-drive and zero coupling parameters | Bitwise match of `spikes`, `w == w0`, and `V` (where recorded) against the HDP-free kernel | Nonzero drive or coupling parameter | `tests/test_n2_extension_planted_breaks.py` (`test_core_hdp_rule_zero_drive_identity_and_planted_break`) |
| `plasticity_mask` on weight-moving HDP rules (7 rules) | All-`False` edge `plasticity_mask` | Bitwise weight freeze `w == w0` under nonzero rule parameters | All-`True` edge `plasticity_mask` | `tests/test_n2_extension_planted_breaks.py` (`test_plasticity_mask_all_false_freezes_weights_and_planted_break`) |
| Public `Model.simulate()` HDP (`edge_list`) | `enable_hdp=True` with zero-gain rule on `recurrent_backend="edge_list"` | Bitwise match of `spikes` and `V_m` against rule-free `edge_list` | Nonzero HDP gain (`gamma`, `k_h`, `k_w`, or `alpha`) | `tests/test_n2_extension_planted_breaks.py` (`test_public_model_simulate_zero_rule_hdp_identity_and_planted_break`) |
| Finite conduction delays | `delay_steps = 0` (`per_edge` or `rbd_family="f0"`) | Bitwise match of `spikes`, `V_m`, and `q` against the undelayed `edge_list` run | `delay_steps > 0` on an active spiking path | `tests/test_n2_extension_planted_breaks.py` (`test_finite_conduction_delay_zero_identity_and_planted_break_public`, `test_finite_conduction_delay_zero_identity_and_planted_break_kernel`) |
| Ephaptic lateral voltage coupling (`ephaptic_field`) | `alpha = 0.0` on Izhikevich and LIF `edge_list` | Bitwise match of `spikes` and `V_m` (`V_mV`) against the rule-free run | `alpha != 0.0` | `tests/test_n2_extension_planted_breaks.py` (`test_ephaptic_alpha_zero_identity_and_planted_break_izhikevich`, `test_ephaptic_alpha_zero_identity_and_planted_break_lif`) |
| LIF hard refractory (`t_ref_ms`) | `t_ref_ms = 0.0` | Bitwise match of `spikes` and `V_m` against the baseline LIF run | `t_ref_ms > 0.0` with baseline ISI shorter than `t_ref_ms` | `tests/test_n2_extension_planted_breaks.py` (`test_lif_hard_refractory_zero_identity_and_planted_break`) |
| RBS `H_K` recovery coupling | Static `H_K = 1` (Protocol D1) or `gamma_h_enabled=False` / `H_K0 = 1` (Protocol E) | Bitwise match of `V_m`, `spikes`, and `sources` against the classical emitter | `H_K != 1` with active `Gamma_H` coupling | `tests/test_n2_extension_planted_breaks.py` (`test_rbs_static_h_k_one_identity_and_planted_break`, `test_rbs_owned_gamma_h_neutral_identity_and_planted_break`) |

---

## See Also

- [Configuration Grammar](../guides/grammar/configuration_grammar.md): the fluent/operator grammar reconciliation
- [Tensor Operator Registry](../reference/api/readout/tensor_operators.md): the live `operator_status()` registry and symbol mapping
- [Tensor-Network Ancestry](tensor_network_ancestry.md): basis-transform cascade and historical context
- [Mathematical Glossary Flow](mathematical_glossary_flow.md): per-equation glossary and run boundary
- [Computation Basis](computation_basis.md): canonical tensor shapes and the field-regime gating rule
- [Tensor Electromagnetics Scope](tensor_electromagnetics_scope.md): reserved field-solver stages
- [Limitations and future plans](../reference/project/limitations_and_future_plans.md): scope boundaries and reserved regimes
