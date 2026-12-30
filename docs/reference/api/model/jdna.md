# JDNA API — PseudoGenome and development

## Overview

JDNA governs pseudo-genomic generation; the concrete
specification object is a `PseudoGenome`. The root API is five symbols.

```python
import jaxfne as jtfne

jtfne.PseudoGenome                # generative specification (dataclass)
jtfne.develop(genome, seed=0)     # (G, K_D) -> NeuronalTensor
jtfne.load_pseudogenome(path)     # load from JSON file or dict
jtfne.load_canonical_pseudogenome(name)  # load a shipped canonical genome
jtfne.list_canonical_pseudogenomes()     # shipped genome names
```

Deeper inspection helpers live in `jaxfne.jdna` (`genome_rules_hash`,
`phenotype_sha256`, `declared_constraints`, `validate_genome`,
`save_pseudogenome`, `genomes_dir`). Developmental completion. The defaults
table, K_D sampling kernel, and per-value origins; lives in
`jaxfne.jdna.completion` (`resolve`, `realize_geometry`, `complete_tfne`,
`COMPLETION_RULES`, `ORIGINS`); see the
[TFNE–JDNA boundary doctrine](../../../theory/doctrine/tfne_jdna_boundary.md).

## PseudoGenome

**What it is.** A frozen dataclass describing *generative rules* for a neuronal
phenotype: areas, laminar depth bands, per-layer cell-type base fractions with
declared tolerance bands, geometry, and typed connection schemes.

**Why it exists.** It separates *what a phenotype is* (NeuronalTensor) from
*how it is generated* (PseudoGenome). It never stores the terminal phenotype.

**Input semantics.**
- `name`: genome identifier (also the developed tensor's name).
- `schema_version`: `"pseudogenome_v1"` (JSON schema version).
- `description`: free prose; excluded from the rules hash.
- `areas`: tuple of `AreaGenome` (layers + within-area connection scheme + pose).
  A layer may declare `drive` (`{cell_type: value}`), a constant input in the
  emitter's own unit (pA on `adex`).
- `area_connections`: declared between-area rules.
- `area_connection_rules`: compact between-area rules, expanded by `develop`.
- `mechanism_tau_ms`: `{mechanism: tau_ms}`, required for every mechanism used.
- `mechanism_reversal_mV`: `{mechanism: E_rev_mV}`. Required by the conductance
  (`adex`) route; metadata on the current-based routes. Both tables may list a
  mechanism that no connection uses.
- `emitter`, `emitter_params`: one registered emitter for the whole genome and
  its `{cell_type: {param: value}}`. `RuntimeConfiguration(emitter=...)` must
  name the same emitter.
- `development_parameters`: global development knobs, e.g.
  `{"fraction_jitter_sigma": 0.01}` (std of the Gaussian jitter applied to
  cell-type base fractions before integer allocation).

**Connection fields.** Within-area rules and `area_connections` entries take the
same optional fields: `probability`, `delay_ms`, `w_mech`, `sampling` and
`in_degree`. Undeclared, a rule is all-to-all with unit gain and no delay. The
`adex` route is stricter: `construct` needs a `delay_ms` on every rule there and
refuses `in_degree`. A constructed edge weighs `w_mech / sqrt(N)`, where `N` counts the whole network,
so adding an area weakens every synapse already there. Declare
`weight_reference_n` to prevent it.

**Growth.** With `weight_reference_n` ($N_{ref}$) declared, `develop` multiplies
every `w_mech` by $\sqrt{N/N_{ref}}$, so an edge weighs `w_mech / sqrt(N_ref)` at
every network size; at `1` it weighs `w_mech` itself. Areas appended after the
existing ones then leave the cells, positions, within-area edges and weights of
the original circuit unchanged at the same seeds. If they also send it no input,
it runs as it did alone, up to float32 rounding. Poisson input
keeps this on `adex`; `izhikevich`, `lif` and `rate` draw it for the whole network at
once, so the input itself changes with size. Placing a new area before the
original circuit can redraw its cell counts, positions and edges.

Links between areas need a second field. By default a rule's random stream
follows its place in the list (within-area rules, then `area_connections`, then
the expanded distance rules), so an appended area with rules of its own redraws
every link after them, with the same declared probability. With
`connection_streams` set to `"endpoints"`, `develop` labels each connection with
the genome list that declares it, its source and target (area, layer, cell type),
its mechanism and a counter among rules of that list that share all of these. Its
random draws then follow the construct seed and that label. While the population
sizes it connects are unchanged, appended areas and reordered rules keep its
pairs and delays. Appended areas keep its weights only with `weight_reference_n`.
Merging two tensors suffixes repeated labels, so each copy draws its own pairs.
`weight_reference_n` holds for the size the genome was developed at: merging or
extending the tensor afterwards weakens its synapses, so add areas to the genome.
Three limits:

- Declaring the field on an existing genome redraws its edges once.
- Renaming an area, layer or cell type, or changing a mechanism, redraws the
  connections that name it.
- Rules of one list that share both ends and the mechanism are told apart by
  their order in that list. Inserting one before another redraws the later ones.
  Appending one is safe.

**Unknown keys** are refused at every level by `develop`, so a misspelled or
unsupported declaration fails instead of being dropped. `validate_genome` runs the
same checks except the one on `development_parameters`.
The loaders already refuse those of the genome, its areas, layers and within-area
rules. Top-level `provenance` and
`*_provenance` notes are admitted and are not part of the genome. A layer's
`z_range` is refused because its depth comes from `depth_band`.

**Output semantics.** `PseudoGenome` is not executable itself; pass it to
`develop`.

**Ownership.** `jaxfne.jdna.genome`. Serialized as JSON data
(`pseudogenome_v1`).

**Invariants.** Every layer declares positive `n_neurons`, a valid depth band
`0 <= lo < hi <= 1`, and cell-type fractions summing to 1. Tolerances are
absolute fraction bands; realized counts always fall inside
`[floor(n*tol_lo), ceil(n*tol_hi)]`.

**Adjacent objects.** `AreaGenome`, `LayerGenome`, `ConnectionRuleGenome`:
the rule containers; `NeuronalTensor`: the developed phenotype.

**When to use.** To express phenotype families by rules; to generate
constraint-satisfying phenotype ensembles; to record development provenance.

**When not to use.** For a single fixed circuit, load a canonical
NeuronalTensor directly. JDNA is optional.

**Determinism.** Purely deterministic; equality is structural (frozen
dataclass).

**Status.** CANONICAL since 0.4.17.

## develop

`develop(genome, seed=0, *, development_parameters=None) -> NeuronalTensor`

**What it is.** The development operator `D(G, K_D)`.

**Input semantics.** `seed` is the development PRNG key `K_D` (integer). The
same `(genome, seed)` reproduces the identical phenotype. Optional
`development_parameters` overrides merge over the genome's declared parameters
(e.g. `{"fraction_jitter_sigma": 0.0}` disables composition jitter).

**Output semantics.** A `NeuronalTensor` whose per-layer neuron counts are
exact (`n_neurons`), whose cell-type counts respect the declared tolerance
bands, and whose `provenance` records: genome identity hash (`genome_sha256`),
schema version, development seed, development parameters, and phenotype hash
(`phenotype_sha256`). Realization of `N` via `develop` (and execution via
`construct`/`simulate`) does not establish effectiveness (`ΔX` under
intervention); vocabulary is `configured` → `realized` (after `construct`) →
`executed` (after `simulate`) → `effective` (`ΔX` causal).

**Ownership.** `jaxfne.jdna.genome`.

**Invariants.** Type closure: always a `NeuronalTensor`. Determinism:
`D(G, K) = D(G, K)`. Constraints: realized counts within declared bands.
Boundary: positions and edges are realized later by the ordinary construct
path under the runtime seed `K_S`; `develop` itself never touches runtime
kernels.

**Deterministic/stochastic behavior.** Deterministic in `seed`; the jitter is
pseudo-random (JAX PRNG), i.e. reproducible. Variation across seeds is
*computational pseudo-genomic variation*; biological genetic variability is not modeled.

**Status.** CANONICAL since 0.4.17.

## Loaders

- `load_pseudogenome(path | dict)`: load a genome from a JSON file or dict;
  rejects unknown `schema_version` values explicitly (no silent
  interpretation as v1; a registered migration path is required for future
  schemas).
- `load_canonical_pseudogenome(name)`: load a shipped genome from
  `jaxfne/jdna/genomes/` (package data); supports with/without `.json` suffix.
- `list_canonical_pseudogenomes()`: shipped genome names.

## Compression (reverse codec)

`jaxfne.jdna` provides deterministic, **lossy structural/statistical** reverse
compression back to a schema-validated `PseudoGenome`:

- `compress_to_jdna(source, *, name=None, description="", fraction_tolerance_margin=0.0) -> PseudoGenome`:
  extracts areas, layers, depth bands, cell-type fractions, relative sizes,
  per-type drives, within-/between-area rules, mechanism kinetics/reversals, and
  emitter metadata from a `NeuronalTensor` (or `Model` exposing one). Does not
  serialize individual synaptic edges bit-for-bit.
- `jdna_compression_report(source_tensor, genome, *, dev_seed=0) -> dict`:
  measures canonical JSON byte size and round-trip error of
  `develop(genome, seed=dev_seed)` against `source_tensor` across layer counts,
  cell-type fractions, probabilities, weights, and delays.

**Minimal executable example**

```python
import jaxfne as jtfne
jtfne.enable_x64()

genome = jtfne.load_canonical_pseudogenome("canonical-v1-column-1000n")
tensor = jtfne.develop(genome, seed=0)
model = jtfne.construct(
    tensor,
    jtfne.RuntimeConfiguration(seed=1, duration_ms=1000.0, dt_ms=0.5),
)
signals = jtfne.simulate(model)
```

`examples/10_jdna_growth_ladder.py` grows one circuit from a single cell to a
three-area hierarchy, checking each step against a kernel call or a control.

## Provenance

`NeuronalTensor.provenance` is an additive optional field (default `None`),
populated by `develop` and ignored by the ordinary pipeline
(`construct`/`simulate` require no JDNA knowledge). Besides identity hashes it
carries `value_origins`: per-layer counts and geometry-field origins in
`{TFNE-declared, JDNA-derived, JDNA-default, JDNA-sampled}`, recording which
stage chose each completed value. JSON tensor saves exclude
`provenance`; the canonical workflow for provenance-preserving archives is the
manifest/evidence path.

## Related pages

- [JDNA theory](../../../guides/grammar/jdna.md): definitions, mathematics, limitations.
- [NeuronalTensor](neuronal_tensor.md): the phenotype schema.
- [RBS / RBD / HDP](../../../guides/state/hdp.md): runtime state semantics.
- [Public surface contract](../../public_surface_contract.md).
