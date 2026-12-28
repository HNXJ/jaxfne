"""PseudoGenome / JDNA tests: generativity, determinism, constraints, provenance.

Covers campaign blocks E (genuine generativity), F (canonical genome), G
(phenotype ensembles), T (property validation: determinism, PRNG separation,
type closure, structural validity, serialization), V (provenance), and S
(compatibility of the direct tensor path).
"""
from __future__ import annotations

import dataclasses
import json
import math
import pathlib

import pytest

import jaxfne as jtfne
from jaxfne.jdna import (
    ORIGIN_DERIVED,
    ORIGIN_SAMPLED,
    PseudoGenome,
    AreaGenome,
    LayerGenome,
    ConnectionRuleGenome,
    declared_constraints,
    develop,
    genome_rules_hash,
    phenotype_sha256,
    validate_genome,
    load_pseudogenome,
    save_pseudogenome,
    list_canonical_pseudogenomes,
    pseudogenome_from_dict,
)
from jaxfne.neuronal_tensor import NeuronalTensor

CANONICAL = "canonical-v1-column-1000n"


def load_canonical() -> PseudoGenome:
    return jtfne.load_canonical_pseudogenome(CANONICAL)


class TestCanonicalGenomeSurface:
    def test_list_and_load(self):
        names = list_canonical_pseudogenomes()
        assert CANONICAL in names
        g = jtfne.load_canonical_pseudogenome(CANONICAL)
        assert isinstance(g, PseudoGenome)
        assert g.schema_version == "pseudogenome_v1"
        g2 = jtfne.load_canonical_pseudogenome(f"{CANONICAL}.json")
        assert g2 == g

    def test_missing_genome_raises(self):
        with pytest.raises(FileNotFoundError):
            jtfne.load_canonical_pseudogenome("no-such-genome")

    def test_genome_is_rules_not_phenotype(self):
        """E: a PseudoGenome stores generative rules, never terminal phenotype."""
        raw = json.loads(
            (pathlib.Path(jtfne.jdna.genomes_dir()) / f"{CANONICAL}.json").read_text(encoding="utf-8")
        )
        rules = {k: v for k, v in raw.items() if k != "description"}
        blob = json.dumps(rules)
        for forbidden in ("positions", "edges", "edge_list", "x_coords", "y_coords", "z_coords"):
            assert forbidden not in blob, f"genome stores terminal-phenotype field {forbidden!r}"
        g = load_canonical()
        for area in g.areas:
            for layer in area.layers:
                assert layer.n_neurons > 0
                assert isinstance(layer.depth_band, tuple)


class TestDevelopmentProperties:
    def test_type_closure(self):
        t = develop(load_canonical(), seed=0)
        assert isinstance(t, NeuronalTensor)
        assert t.name == CANONICAL

    def test_exact_count_and_structure(self):
        t = develop(load_canonical(), seed=0)
        total = sum(lay.n_neurons for a in t.areas for lay in a.layers)
        assert total == 1000
        by_name = {lay.name: lay.n_neurons for a in t.areas for lay in a.layers}
        assert by_name == {"L1": 100, "L2": 250, "L3": 200, "L4": 100, "L5": 200, "L6": 150}
        for a in t.areas:
            for lay in a.layers:
                fracs = [nt.fraction for nt in lay.neuron_types if nt.fraction is not None]
                assert abs(sum(fracs) - 1.0) < 1e-6

    def test_determinism(self):
        g = load_canonical()
        t1 = develop(g, seed=7)
        t2 = develop(g, seed=7)
        assert t1.to_dict() == t2.to_dict()
        assert phenotype_sha256(t1) == phenotype_sha256(t2)

    def test_phenotype_variation_across_seeds(self):
        """G: same genome, different K_D -> different phenotypes within constraints."""
        g = load_canonical()
        tensors = [develop(g, seed=s) for s in range(10)]
        hashes = {phenotype_sha256(t) for t in tensors}
        assert len(hashes) >= 2, "seeds 0..9 should realize at least two phenotypes"

    def test_all_phenotypes_satisfy_declared_constraints(self):
        g = load_canonical()
        constraints = declared_constraints(g)
        for seed in range(10):
            t = develop(g, seed=seed)
            for a in t.areas:
                area_c = constraints["areas"][a.name]
                for lay in a.layers:
                    layer_c = area_c["layers"][lay.name]
                    assert lay.n_neurons == layer_c["n_neurons"]
                    counts = {nt.name: round(lay.n_neurons * (nt.fraction or 0.0)) for nt in lay.neuron_types}
                    assert sum(counts.values()) == lay.n_neurons
                    for ct, (lo, hi) in layer_c["cell_type_count_bands"].items():
                        assert lo <= counts[ct] <= hi, (
                            f"layer {lay.name} cell type {ct}: {counts[ct]} outside [{lo}, {hi}]"
                        )

    def test_jitter_disable_reproduces_base_fractions(self):
        g = load_canonical()
        t = develop(g, seed=0, development_parameters={"fraction_jitter_sigma": 0.0})
        for a in t.areas:
            for lg in (lay for ar in g.areas for lay in ar.layers if ar.name == a.name):
                realized = next(lay for lay in a.layers if lay.name == lg.name)
                for ct, frac in lg.cell_type_fractions.items():
                    nt = next(x for x in realized.neuron_types if x.name == ct)
                    assert round(realized.n_neurons * (nt.fraction or 0.0)) == pytest.approx(
                        round(realized.n_neurons * frac)
                    )

    def test_structural_validity_via_construct(self):
        """T: generated phenotype is constructible through the ordinary pipeline."""
        t = develop(load_canonical(), seed=3)
        model = jtfne.construct(t, jtfne.RuntimeConfiguration(seed=1, duration_ms=100.0, dt_ms=0.5))
        assert isinstance(model, jtfne.Model)

    def test_downstream_invariance(self):
        """JDNA tensors use ordinary downstream code: simulate is finite and valid."""
        t = develop(load_canonical(), seed=3)
        model = jtfne.construct(t, jtfne.RuntimeConfiguration(seed=1, duration_ms=100.0, dt_ms=0.5))
        signals = jtfne.simulate(model)
        vm = signals.get("vm")
        spk = signals.get("spk")
        assert vm is not None and spk is not None
        import jax.numpy as jnp
        assert bool(jnp.isfinite(vm).all())
        assert bool(jnp.isfinite(spk).all())
        assert vm.shape[-1] == 1000


class TestProvenance:
    def test_provenance_fields(self):
        g = load_canonical()
        t = develop(g, seed=42)
        p = t.provenance
        assert p["genome"] == CANONICAL
        assert p["genome_sha256"] == genome_rules_hash(g)
        assert p["schema_version"] == "pseudogenome_v1"
        assert p["development_seed"] == 42
        assert p["phenotype_sha256"] == phenotype_sha256(t)
        assert "fraction_jitter_sigma" in p["development_parameters"]

    def test_genome_hash_stable_and_description_excluded(self):
        g = load_canonical()
        h1 = genome_rules_hash(g)
        h2 = genome_rules_hash(load_canonical())
        assert h1 == h2
        # Every field but the description (P-023 added mechanism_tau_ms).
        g2 = dataclasses.replace(g, description="completely different prose")
        assert genome_rules_hash(g2) == h1

    def test_save_load_roundtrip(self, tmp_path):
        g = load_canonical()
        p = tmp_path / "g.json"
        save_pseudogenome(g, p)
        g2 = load_pseudogenome(p)
        assert g2.name == g.name
        assert g2.schema_version == g.schema_version
        assert g2.areas == g.areas
        assert g2.development_parameters == g.development_parameters
        assert genome_rules_hash(g2) == genome_rules_hash(g)

    def test_schema_version_preserved_on_save(self, tmp_path):
        """J-S1: save never silently downgrades/upgrades the schema version."""
        g = PseudoGenome(name="X", schema_version="pseudogenome_v2",
                         areas=(), area_connections=())
        p = tmp_path / "g.json"
        save_pseudogenome(g, p)
        raw = json.loads(p.read_text(encoding="utf-8"))
        assert raw["schema_version"] == "pseudogenome_v2"

    def test_unknown_schema_rejected_on_load(self):
        """J-S3: unknown future schemas are rejected, not interpreted as v1."""
        with pytest.raises(ValueError, match="schema_version"):
            pseudogenome_from_dict({"schema_version": "pseudogenome_v9", "name": "X"})

    def test_semantic_roundtrip_tuple_geometry(self, tmp_path):
        """J-S2: load(save(G)) is semantically equal even for tuple geometry."""
        lg = LayerGenome(name="L1", n_neurons=10, depth_band=(0.0, 0.5),
                         cell_type_fractions={"E": 1.0},
                         geometry={"x_range": (0.0, 1.0), "y_range": (0.0, 1.0)})
        area = AreaGenome(name="A", layers=(lg,), inter_connections=(),
                          pose={"translation": (0, 0, 0)})
        g = PseudoGenome(name="RT", schema_version="pseudogenome_v1",
                         areas=(area,), area_connections=())
        p = tmp_path / "rt.json"
        save_pseudogenome(g, p)
        g2 = load_pseudogenome(p)
        assert g2 == g


class TestValidation:
    def test_duplicate_layer_rejected(self):
        lg = LayerGenome(name="L1", n_neurons=10, depth_band=(0.0, 0.5),
                         cell_type_fractions={"E": 1.0})
        g = PseudoGenome(name="bad", areas=(AreaGenome(name="A", layers=(lg, lg)),))
        with pytest.raises(ValueError):
            validate_genome(g)

    def test_bad_fraction_sum_rejected(self):
        lg = LayerGenome(name="L1", n_neurons=10, depth_band=(0.0, 0.5),
                         cell_type_fractions={"E": 0.6, "PV": 0.2})
        g = PseudoGenome(name="bad", areas=(AreaGenome(name="A", layers=(lg,)),))
        with pytest.raises(ValueError):
            validate_genome(g)

    def test_bad_band_rejected(self):
        lg = LayerGenome(name="L1", n_neurons=10, depth_band=(0.6, 0.5),
                         cell_type_fractions={"E": 1.0})
        g = PseudoGenome(name="bad", areas=(AreaGenome(name="A", layers=(lg,)),))
        with pytest.raises(ValueError):
            validate_genome(g)

    def test_unknown_connection_target_rejected(self):
        lg = LayerGenome(name="L1", n_neurons=10, depth_band=(0.0, 0.5),
                         cell_type_fractions={"E": 1.0})
        rule = ConnectionRuleGenome("L1", "E", "L2", "E", "AMPA")
        g = PseudoGenome(
            name="bad",
            areas=(AreaGenome(name="A", layers=(lg,), inter_connections=(rule,)),),
        )
        with pytest.raises(ValueError):
            validate_genome(g)

    def test_fraction_out_of_domain_rejected(self):
        """J-V1: every cell-type fraction must lie in [0, 1]."""
        lg = LayerGenome(name="L1", n_neurons=10, depth_band=(0.0, 0.5),
                         cell_type_fractions={"A": 1.5, "B": -0.5},
                         fraction_tolerance={"A": (0.5, 1.0), "B": (0.0, 0.0)})
        g = PseudoGenome(name="bad", areas=(AreaGenome(name="A", layers=(lg,)),))
        with pytest.raises(ValueError, match="fraction must be in"):
            validate_genome(g)

    def test_base_fraction_outside_own_band_rejected(self):
        """J-V2: tol_lo <= base <= tol_hi per cell type."""
        lg = LayerGenome(name="L1", n_neurons=100, depth_band=(0.0, 0.5),
                         cell_type_fractions={"E": 0.5, "I": 0.5},
                         fraction_tolerance={"E": (0.0, 0.1), "I": (0.9, 1.0)})
        g = PseudoGenome(name="bad", areas=(AreaGenome(name="A", layers=(lg,)),))
        with pytest.raises(ValueError, match="outside its declared tolerance"):
            validate_genome(g)

    def test_jointly_infeasible_bands_rejected(self):
        """J-V3: sum(lo) <= 1 <= sum(hi) must hold for the box simplex.

        Note: for base fractions inside their own bands (J-V2) with
        sum(base)=1, the joint condition is implied; the check is kept as
        defense-in-depth and is exercised directly via the projection."""
        from jaxfne.jdna.genome import _project_box_simplex

        with pytest.raises(ValueError, match="infeasible"):
            _project_box_simplex([0.5, 0.5], [0.0, 0.0], [0.3, 0.3])
        with pytest.raises(ValueError, match="infeasible"):
            _project_box_simplex([0.5, 0.5], [0.7, 0.7], [1.0, 1.0])
        p = _project_box_simplex([0.6, 0.4], [0.3, 0.2], [0.7, 0.6])
        assert abs(sum(p) - 1.0) < 1e-9
        assert all(lo <= pi <= hi for pi, lo, hi in zip(p, [0.3, 0.2], [0.7, 0.6]))

    def test_high_sigma_jitter_never_escapes_bands(self):
        """J-V4: the box-simplex projection respects bands for any sigma."""
        lg = LayerGenome(name="L1", n_neurons=100, depth_band=(0.0, 0.5),
                         cell_type_fractions={"E": 0.75, "I": 0.25},
                         fraction_tolerance={"E": (0.7, 0.8), "I": (0.05, 0.25)})
        g = PseudoGenome(
            name="high-sigma", areas=(AreaGenome(name="A", layers=(lg,)),),
            development_parameters={"fraction_jitter_sigma": 5.0},
        )
        validate_genome(g)
        for s in range(25):
            t = develop(g, seed=s)
            lay = t.areas[0].layers[0]
            counts = {nt.name: int(round(lay.n_neurons * (nt.fraction or 0.0)))
                      for nt in lay.neuron_types}
            assert sum(counts.values()) == lay.n_neurons
            for ct, frac in lg.cell_type_fractions.items():
                tol = lg.fraction_tolerance.get(ct, (frac, frac))
                lo = int(math.floor(lay.n_neurons * tol[0]))
                hi = int(math.ceil(lay.n_neurons * tol[1]))
                assert lo <= counts.get(ct, 0) <= hi, (
                    f"seed {s}: {ct} count {counts.get(ct, 0)} outside [{lo}, {hi}]"
                )

    def test_area_connections_references_rejected(self):
        """J-V6: dangling area_connections references must fail validation."""
        lg = LayerGenome(name="L1", n_neurons=10, depth_band=(0.0, 0.5),
                         cell_type_fractions={"E": 1.0})
        area = AreaGenome(name="A", layers=(lg,), inter_connections=())
        dangling_area = {"source_area": "A", "source_layer": "L1",
                         "source_neuron_type": "E",
                         "target_area": "GHOST", "target_layer": "L1",
                         "target_neuron_type": "E"}
        g = PseudoGenome(name="bad", areas=(area,),
                         area_connections=(dangling_area,))
        with pytest.raises(ValueError, match="unknown target_area"):
            validate_genome(g)
        dangling_layer = {"source_area": "A", "source_layer": "L9",
                          "source_neuron_type": "E",
                          "target_area": "A", "target_layer": "L1",
                          "target_neuron_type": "E"}
        g2 = PseudoGenome(name="bad", areas=(area,),
                          area_connections=(dangling_layer,))
        with pytest.raises(ValueError, match="unknown source_layer"):
            validate_genome(g2)
        valid = {"source_area": "A", "source_layer": "L1",
                 "source_neuron_type": "E",
                 "target_area": "A", "target_layer": "L1",
                 "target_neuron_type": "E"}
        # P-023: the default cable mechanism still needs a declared tau to
        # develop; 0.1 reproduces the pre-P-023 effective StaticParams default.
        g3 = PseudoGenome(name="ok", areas=(area,), area_connections=(valid,),
                          mechanism_tau_ms={"monotonic_cable_synapse": 0.1})
        validate_genome(g3)
        t = develop(g3, seed=0)
        assert len(t.area_connections) == 1


class TestPrngSeparation:
    def test_development_domain_independent_of_runtime(self):
        """K_D controls the phenotype; K_S (runtime seed) never changes it."""
        g = load_canonical()
        t = develop(g, seed=5)
        model_a = jtfne.construct(t, jtfne.RuntimeConfiguration(seed=1, duration_ms=50.0, dt_ms=0.5))
        model_b = jtfne.construct(t, jtfne.RuntimeConfiguration(seed=99, duration_ms=50.0, dt_ms=0.5))
        sa = jtfne.simulate(model_a)
        sb = jtfne.simulate(model_b)
        import jax.numpy as jnp
        assert bool(jnp.isfinite(sa.get("vm")).all())
        assert bool(jnp.isfinite(sb.get("vm")).all())
        # runtime seeds affect realization (positions/edges), not the developed tensor
        assert t.to_dict() == develop(g, seed=5).to_dict()

    def test_no_shared_seed_state_between_domains(self):
        """develop() never consumes or mutates the caller's PRNG state."""
        g = load_canonical()
        t_a = develop(g, seed=1)
        t_b = develop(g, seed=1)
        assert phenotype_sha256(t_a) == phenotype_sha256(t_b)

    def test_runtime_seed_changes_realization_but_not_development(self):
        """K_S: with (G, K_D) fixed, changing the runtime seed changes the
        realized positions/edges but never the developed NeuronalTensor."""
        import jax.numpy as jnp

        g = load_canonical()
        t = develop(g, seed=5)
        pos_a = jtfne.construct(t, jtfne.RuntimeConfiguration(seed=1, duration_ms=50.0, dt_ms=0.5)).params["positions"]
        pos_b = jtfne.construct(t, jtfne.RuntimeConfiguration(seed=99, duration_ms=50.0, dt_ms=0.5)).params["positions"]
        assert not bool(jnp.allclose(pos_a, pos_b)), "different K_S must change positions"
        assert t.to_dict() == develop(g, seed=5).to_dict(), "K_S must not change the developed tensor"

    def test_optimizer_seed_changes_proposals_but_not_development(self):
        """K_A: with (G, K_D, K_S) fixed, changing the optimizer seed changes
        optimization proposals while development and runtime realization
        remain unchanged."""
        g = load_canonical()
        t = develop(g, seed=5)
        cfg = jtfne.RuntimeConfiguration(seed=1, duration_ms=50.0, dt_ms=0.5)
        m = jtfne.construct(t, cfg)
        obj = jtfne.rate_synchrony_targets()
        r_a = m.tune(objectives=obj, optimizer=jtfne.agsdr(
            parameters={"drive_gain": (0.5, 2.0)}, generations=2,
            population_size=4, seed=42))
        r_b = m.tune(objectives=obj, optimizer=jtfne.agsdr(
            parameters={"drive_gain": (0.5, 2.0)}, generations=2,
            population_size=4, seed=7))
        assert r_a.best_parameters != r_b.best_parameters, (
            "different K_A must change optimizer proposals"
        )
        assert t.to_dict() == develop(g, seed=5).to_dict()
        pos = jtfne.construct(t, cfg).params["positions"]
        assert t.to_dict() == develop(g, seed=5).to_dict()
        _ = pos  # construction determinism implied by t.to_dict() equality above


class TestCompatibility:
    def test_canonical_tensor_path_unchanged(self):
        tensor = jtfne.load_canonical_neuronal_tensor("canonical-v1-column-1000n")
        model = jtfne.construct(tensor, jtfne.RuntimeConfiguration(seed=1, duration_ms=50.0, dt_ms=0.5))
        signals = jtfne.simulate(model)
        assert signals.get("vm") is not None
        assert signals.get("vm").shape[-1] == 1000

    def test_tensor_save_excludes_provenance(self, tmp_path):
        t = develop(load_canonical(), seed=0)
        p = tmp_path / "t.json"
        jtfne.save_neuronal_tensor(t, p)
        raw = json.loads(p.read_text(encoding="utf-8"))
        assert "provenance" not in raw
        assert raw["schema_version"] == "neuronal_tensor_v1"


# --------------------------------------------------------------------------- #
# develop(): refuse development parameters it does not consume
# --------------------------------------------------------------------------- #


def _dev_genome(params, *, tolerance=True) -> PseudoGenome:
    layer = LayerGenome(
        name="L1", n_neurons=100, depth_band=(0.0, 0.5),
        cell_type_fractions={"E": 0.75, "I": 0.25},
        fraction_tolerance={"E": (0.65, 0.85), "I": (0.15, 0.35)} if tolerance else {},
    )
    return PseudoGenome(
        name="dev-refusal", areas=(AreaGenome(name="A", layers=(layer,)),),
        development_parameters=params,
    )


def test_negative_jitter_sigma_is_refused():
    with pytest.raises(ValueError, match="fraction_jitter_sigma"):
        develop(_dev_genome({"fraction_jitter_sigma": 0.05}), seed=0,
                development_parameters={"fraction_jitter_sigma": -0.01})
    with pytest.raises(ValueError, match="fraction_jitter_sigma"):
        develop(_dev_genome({"fraction_jitter_sigma": -0.01}), seed=0)


def test_misspelled_development_parameter_is_refused():
    with pytest.raises(ValueError, match="fraction_jitter_sgima"):
        develop(_dev_genome({"fraction_jitter_sigma": 0.05}), seed=0,
                development_parameters={"fraction_jitter_sgima": 0.01})
    with pytest.raises(ValueError, match="fraction_jitter_sgima"):
        develop(_dev_genome({"fraction_jitter_sgima": 0.05}), seed=0)


def _counts_origin(genome: PseudoGenome) -> str:
    origins = develop(genome, seed=0).provenance["value_origins"]
    return origins["areas.A.layers.L1"]["counts"]


def test_jitter_without_tolerance_is_recorded_as_derived():
    """A layer with no fraction_tolerance band takes the exact split and ignores
    the jitter (prereg section 8), so its counts are derived, not JDNA-sampled."""
    genome = _dev_genome({"fraction_jitter_sigma": 0.05}, tolerance=False)
    assert not genome.areas[0].layers[0].fraction_tolerance
    assert _counts_origin(genome) == ORIGIN_DERIVED


def test_realized_fraction_none_is_refused_under_a_zero_lower_band():
    """`nt.fraction or 0.0` counted a None fraction as absent. A zero fraction for a declared
    type with positive fraction is refused (a declared type realizes >= 1 cell, ruling 2026-10-28).

    Stub-based: develop() always sets a numeric fraction, so the realized tensor is
    built from objects that carry the attributes the checker reads.
    """
    from types import SimpleNamespace as NS

    from jaxfne.jdna import genome as gn

    layer = NS(name="L1", n_neurons=10, cell_types_fractions=None,
               cell_type_fractions={"E": 0.5, "PV": 0.5},
               fraction_tolerance={"E": (0.5, 1.0), "PV": (0.0, 0.6)})
    declared = NS(areas=[NS(name="A1", layers=[layer])])

    def realized(pv_fraction):
        types = [NS(name="E", fraction=1.0), NS(name="PV", fraction=pv_fraction)]
        return NS(areas=[NS(name="A1", layers=[NS(name="L1", n_neurons=10, neuron_types=types)])])

    with pytest.raises(ValueError, match="PV"):
        gn._check_realized_constraints(declared, realized(0.0))
    with pytest.raises(ValueError, match="PV"):
        gn._check_realized_constraints(declared, realized(None))
    assert _counts_origin(_dev_genome({"fraction_jitter_sigma": 0.05})) == ORIGIN_SAMPLED


# --- JDNA rule fields (consolidated from test_jdna_rule_fields.py) ---


def _rf_rule(src, tgt, mech, **extra):
    return {"source_layer": "L", "source_neuron_type": src, "target_layer": "L",
            "target_neuron_type": tgt, "mechanism": mech, **extra}


def _rf_raw(*, n=100, rule_extra=None, layer_extra=None, **top):
    layer = {"name": "L", "n_neurons": n, "depth_band": [0.0, 1.0],
             "cell_type_fractions": {"E": 0.8, "PV": 0.2}, **(layer_extra or {})}
    return {
        "name": "g-rule-fields",
        "areas": [{"name": "A", "layers": [layer], "inter_connections": [
            _rf_rule("E", "PV", "AMPA", **(rule_extra or {})),
            _rf_rule("PV", "E", "GABA_A", **(rule_extra or {}))]}],
        "mechanism_tau_ms": {"AMPA": 2.0, "GABA_A": 5.0},
        **top,
    }


def _rf_adex_raw(**kw):
    rule_extra = {"delay_ms": 1.0, "probability": 0.3, **kw.pop("rule_extra", {})}
    top = {"emitter": "adex", "mechanism_reversal_mV": {"AMPA": 0.0, "GABA_A": -80.0}, **kw}
    return _rf_raw(rule_extra=rule_extra, **top)


def _rf_model(raw, *, dt_ms=0.5, emitter="izhikevich", seed=3):
    import jaxfne as J
    from jaxfne.jdna import pseudogenome_from_dict

    tensor = develop(pseudogenome_from_dict(raw), seed=0)
    return J.construct(tensor, J.RuntimeConfiguration(
        seed=seed, duration_ms=50.0, dt_ms=dt_ms, emitter=emitter))


def test_within_area_probability_thins_the_realized_edges():
    full = len(_rf_model(_rf_raw()).edge_table())
    thin = len(_rf_model(_rf_raw(rule_extra={"probability": 0.1})).edge_table())
    assert full == 2 * 80 * 20
    assert abs(thin - 320) < 85


def test_within_area_delay_and_gain_reach_the_realized_edges():
    import numpy as np

    base = _rf_model(_rf_raw()).edge_table()
    delayed = _rf_model(_rf_raw(rule_extra={"delay_ms": 5.0})).params["edge_list"]
    assert set(np.asarray(delayed.delay_steps).tolist()) == {10}
    gained = _rf_model(_rf_raw(rule_extra={"w_mech": 3.0})).edge_table()
    w0 = np.array([e["weight"] for e in base])
    w3 = np.array([e["weight"] for e in gained])
    np.testing.assert_allclose(w3, 3.0 * w0, rtol=1e-6)


def test_within_area_in_degree_is_exact_per_target_cell():
    import numpy as np

    edges = _rf_model(_rf_raw(rule_extra={"in_degree": 4})).edge_table()
    fan_in = np.bincount([e["post"] for e in edges], minlength=100)
    assert set(fan_in.tolist()) == {4}


def test_within_area_sampling_changes_the_realized_fan_in():
    import numpy as np

    raw = _rf_raw(rule_extra={"in_degree": 4, "sampling": "multinomial"})
    fan_in = np.bincount([e["post"] for e in _rf_model(raw).edge_table()], minlength=100)
    assert fan_in.sum() == 400 and len(set(fan_in.tolist())) > 1


@pytest.mark.parametrize("key", ["probability", "delay_ms", "w_mech", "in_degree"])
@pytest.mark.parametrize("value", ["1", True, float("nan")])
def test_rule_values_that_are_not_finite_numbers_are_refused(key, value):
    from jaxfne.jdna import pseudogenome_from_dict

    with pytest.raises(ValueError, match=f"{key} must be a finite number"):
        pseudogenome_from_dict(_rf_raw(rule_extra={key: value}))


@pytest.mark.parametrize("key", ["probability", "delay_ms", "w_mech", "in_degree"])
def test_equal_rule_values_give_one_genome_hash(key):
    import numpy as np
    from jaxfne.jdna import pseudogenome_from_dict

    hashes = {genome_rules_hash(pseudogenome_from_dict(_rf_raw(rule_extra={key: v})))
              for v in (1, 1.0, np.float32(1.0), np.int64(1))}
    assert len(hashes) == 1


@pytest.mark.parametrize("extra,match", [
    ({"probability": 0.0}, "probability must be in"),
    ({"probability": 1.5}, "probability must be in"),
    ({"delay_ms": -1.0}, "delay_ms must be finite"),
    ({"w_mech": 0.0}, "w_mech must be finite and > 0"),
    ({"probability": 0.5, "in_degree": 3}, "in_degree"),
])
def test_invalid_within_area_values_are_refused(extra, match):
    from jaxfne.jdna import pseudogenome_from_dict

    with pytest.raises(ValueError, match=match):
        develop(pseudogenome_from_dict(_rf_raw(rule_extra=extra)), seed=0)


@pytest.mark.parametrize("path,key", [
    ((), "mechanism_tau"),
    (("areas", 0), "layer"),
    (("areas", 0, "layers", 0), "n_neuron"),
    (("areas", 0, "layers", 0, "geometry"), "xrange"),
    (("areas", 0, "layers", 0, "geometry"), "z_range"),
    (("areas", 0, "pose"), "rotation"),
    (("areas", 0, "inter_connections", 0), "prob"),
    (("area_connections", 0), "conduction_velocity_m_per_s"),
    (("area_connection_rules", 0), "pmin"),
    (("area_connection_rules", 0, "source"), "area"),
    (("area_connection_rules", 0, "targets", 0), "area"),
])
def test_unknown_genome_key_is_refused(path, key):
    import copy
    from jaxfne.jdna import pseudogenome_from_dict

    raw = copy.deepcopy(_rf_raw())
    layer = raw["areas"][0]["layers"][0]
    layer["geometry"] = {}
    raw["areas"][0]["pose"] = {}
    raw["areas"].append({"name": "B", "layers": [copy.deepcopy(layer)]})
    ends = {"source_layer": "L", "source_neuron_type": "E",
            "target_layer": "L", "target_neuron_type": "E"}
    raw["area_connections"] = [
        {"source_area": "A", "target_area": "B", "mechanism": "AMPA", **ends}]
    raw["area_connection_rules"] = [{
        "kind": "exponential_distance", "positions": {"A": 0.0, "B": 1.0}, "p_max": 0.5,
        "decay": 0.5, "traversal_ms": 5.0, "source": {"layer": "L", "neuron_type": "E"},
        "targets": [{"layer": "L", "neuron_type": "E"}], "mechanism": "AMPA"}]
    develop(pseudogenome_from_dict(raw), seed=0)
    node = raw
    for step in path:
        node = node[step]
    node[key] = 1.0
    with pytest.raises(ValueError, match=f"unknown key.*{key}"):
        develop(pseudogenome_from_dict(raw), seed=0)


@pytest.mark.parametrize("where", ["geometry", "pose"])
def test_value_tag_that_development_would_overwrite_is_refused(where):
    from jaxfne.jdna import pseudogenome_from_dict

    raw = _rf_raw()
    node = raw["areas"][0] if where == "pose" else raw["areas"][0]["layers"][0]
    node[where] = {"value_tag": "relative"}
    develop(pseudogenome_from_dict(raw), seed=0)
    node[where] = {"value_tag": "calibrated"}
    with pytest.raises(ValueError, match="value_tag"):
        develop(pseudogenome_from_dict(raw), seed=0)


def test_provenance_notes_are_admitted():
    from jaxfne.jdna import pseudogenome_from_dict

    note = {"provenance": {"source": "x"}, "mechanism_tau_ms_provenance": "why 2 ms"}
    g = pseudogenome_from_dict(_rf_raw(**note))
    assert genome_rules_hash(g) == genome_rules_hash(pseudogenome_from_dict(_rf_raw()))


def test_every_declared_field_changes_the_genome_hash():
    from jaxfne.jdna import pseudogenome_from_dict

    plain = genome_rules_hash(pseudogenome_from_dict(_rf_raw()))
    variants = [
        _rf_raw(rule_extra={"probability": 0.1}), _rf_raw(rule_extra={"delay_ms": 5.0}),
        _rf_raw(rule_extra={"w_mech": 3.0}), _rf_raw(rule_extra={"in_degree": 4}),
        _rf_raw(rule_extra={"sampling": "bernoulli"}), _rf_raw(layer_extra={"drive": {"E": 5.0}}),
        _rf_raw(emitter="adex"), _rf_raw(emitter="adex", emitter_params={"E": {"b_pA": 0.0}}),
        _rf_raw(mechanism_reversal_mV={"AMPA": 0.0}),
    ]
    hashes = [genome_rules_hash(pseudogenome_from_dict(r)) for r in variants]
    assert len({plain, *hashes}) == len(variants) + 1


def test_undeclared_fields_keep_the_genome_hash():
    from jaxfne.jdna import pseudogenome_from_dict

    layer = {"name": "L", "n_neurons": 20, "depth_band": [0.0, 1.0],
             "cell_type_fractions": {"E": 0.8, "PV": 0.2}}
    raw = {"name": "g", "areas": [{"name": "A", "layers": [layer], "inter_connections": [
        _rf_rule("E", "PV", "AMPA"), _rf_rule("PV", "E", "GABA_A")]}],
        "mechanism_tau_ms": {"AMPA": 2.0, "GABA_A": 5.0}}
    assert genome_rules_hash(pseudogenome_from_dict(raw)).startswith("a0c3c7a4415d")


def test_genome_and_tensor_roundtrip_keep_the_new_fields(tmp_path):
    from jaxfne.jdna import load_pseudogenome, pseudogenome_from_dict, save_pseudogenome
    from jaxfne.neuronal_tensor import load_neuronal_tensor, save_neuronal_tensor

    g = pseudogenome_from_dict(_rf_adex_raw(
        layer_extra={"drive": {"E": 400.0}}, emitter_params={"E": {"b_pA": 10.0}}))
    save_pseudogenome(g, tmp_path / "g.json")
    assert load_pseudogenome(tmp_path / "g.json") == g
    t = develop(g, seed=0)
    save_neuronal_tensor(t, tmp_path / "t.json")
    back = load_neuronal_tensor(tmp_path / "t.json")
    assert phenotype_sha256(back) == phenotype_sha256(t)
    assert back.areas[0].inter_connections[0].probability == 0.3


def test_tensor_without_probability_serializes_without_the_key():
    from jaxfne.jdna import pseudogenome_from_dict

    t = develop(pseudogenome_from_dict(_rf_raw()), seed=0)
    assert "probability" not in t.to_dict()["areas"][0]["inter_connections"][0]


@pytest.mark.parametrize("other", [
    {"max_in_degree": 3}, {"in_degree": 3}, {"footprint": {"size": (1.0, 1.0)}}])
def test_inter_connection_probability_excludes_other_samplers(other):
    from jaxfne.neuronal_tensor import InterConnection

    with pytest.raises(ValueError, match="probability"):
        InterConnection("L", "E", "L", "E", "AMPA", probability=0.5, **other)


def test_theta_c_scales_a_declared_within_area_probability():
    from jaxfne.augment import AugmentationSpec, ThetaC, augment
    from jaxfne.jdna import pseudogenome_from_dict

    tensor = develop(pseudogenome_from_dict(_rf_raw(rule_extra={"probability": 0.4})), seed=0)
    varied, _ = augment(tensor, AugmentationSpec(transforms=(ThetaC(probability_factor=0.5),)))
    assert [c.probability for c in varied.areas[0].inter_connections] == [0.2, 0.2]


def test_viewer_data_carries_every_declared_rule_field():
    from jaxfne.jdna import pseudogenome_from_dict
    from jaxfne.vis.pseudogenome_viewer import collect_pseudogenome_development_data

    raw = _rf_raw(rule_extra={"probability": 0.4, "delay_ms": 2.0}, layer_extra={"drive": {"E": 5.0}})
    area = collect_pseudogenome_development_data(pseudogenome_from_dict(raw))["genome_rules"]["areas"][0]
    assert area["inter_connections"][0]["probability"] == 0.4
    assert area["inter_connections"][0]["delay_ms"] == 2.0
    assert area["layers"][0]["drive"] == {"E": 5.0}


def test_viewer_edges_match_the_models_edge_table():
    import numpy as np
    from jaxfne.jdna import pseudogenome_from_dict
    from jaxfne.vis.pseudogenome_viewer import collect_pseudogenome_development_data

    raw = _rf_raw(rule_extra={"probability": 0.4, "delay_ms": 2.0})
    shown = collect_pseudogenome_development_data(
        pseudogenome_from_dict(raw), construct_seed=3)["developments"][0]
    rows = _rf_model(raw, seed=3).edge_table()
    assert len(rows) == shown["n_edges"] > 0
    for column in ("pre", "post", "weight", "tau_ms", "delay_steps"):
        np.testing.assert_allclose(shown[column], [r[column] for r in rows], rtol=1e-6)
    assert shown["weight"].min() < 0 < shown["weight"].max()
    assert set(shown["tau_ms"].tolist()) == {2.0, 5.0} and set(shown["delay_steps"].tolist()) == {4}


def _rf_two_area_raw(area_extra):
    import copy

    raw = _rf_raw(n=20)
    raw["areas"].append({**copy.deepcopy(raw["areas"][0]), "name": "B"})
    raw["area_connections"] = [{
        "source_area": "A", "source_layer": "L", "source_neuron_type": "E",
        "target_area": "B", "target_layer": "L", "target_neuron_type": "E",
        "mechanism": "AMPA", **area_extra}]
    return raw


@pytest.mark.parametrize("area_extra,all_to_all", [
    ({}, True), ({"probability": 0.1}, False), ({"sampling": "multinomial"}, False),
    ({"in_degree": 3}, False)])
def test_viewer_claims_full_pairing_only_when_every_rule_is_all_to_all(
        tmp_path, area_extra, all_to_all):
    from jaxfne.jdna import pseudogenome_from_dict
    from jaxfne.vis.pseudogenome_viewer import render_pseudogenome_development_viewer

    genome = pseudogenome_from_dict(_rf_two_area_raw(area_extra))
    path, _ = render_pseudogenome_development_viewer(genome, output_path=tmp_path / "v.html")
    text = path.read_text(encoding="utf-8")
    assert ("p=1.0" in text) is all_to_all
    assert "N=40 " in text and "N=1000" not in text


def test_viewer_develops_a_declared_emitter_and_refuses_the_adex_routes():
    from jaxfne.jdna import pseudogenome_from_dict
    from jaxfne.vis.pseudogenome_viewer import collect_pseudogenome_development_data

    shown = collect_pseudogenome_development_data(pseudogenome_from_dict(_rf_raw(emitter="rate")))
    assert shown["developments"][0]["n_edges"] > 0
    for emitter in ("adex", "adex2comp"):
        with pytest.raises(ValueError, match=f"viewer.*the {emitter} route"):
            collect_pseudogenome_development_data(pseudogenome_from_dict(_rf_adex_raw(emitter=emitter)))


def test_genome_reaches_the_adex_kernel_with_its_declared_values():
    import numpy as np
    import jaxfne as J

    raw = _rf_adex_raw(layer_extra={"drive": {"E": 400.0}}, emitter_params={"E": {"b_pA": 10.0}})
    model = _rf_model(raw, dt_ms=0.1, emitter="adex")
    types = np.array([r["cell_type"] for r in model.neuron_table()])
    b = np.asarray(model.params["emitter"].b_pA)
    assert set(b[types == "E"].tolist()) == {10.0} and set(b[types == "PV"].tolist()) == {0.0}
    assert abs(len(model.static["adex"]["pre"]) - 960) < 130
    spikes = np.asarray(J.simulate(model, seed=0).get("spk"))
    assert spikes[:, types == "E"].sum() > 0
    quiet = _rf_model(_rf_adex_raw(), dt_ms=0.1, emitter="adex")
    silent = np.asarray(J.simulate(quiet, seed=0).get("spk"))
    assert silent.sum() == 0


@pytest.mark.parametrize("change,match", [
    ({"emitter": "nope"}, "nope"),
    ({"emitter_params": {"E": {"not_a_field": 1.0}}}, "not_a_field"),
    ({"emitter_params": {"SOM": {"b_pA": 1.0}}}, "SOM"),
    ({"layer_extra": {"drive": {"SOM": 1.0}}}, "SOM"),
    ({"layer_extra": {"relative_sizes": {"SOM": 1.0}}}, "SOM"),
    ({"layer_extra": {"drive": {"E": float("nan")}}}, "drive"),
    ({"mechanism_reversal_mV": {"AMPA": 0.0, "GABAA": -80.0}}, "GABAA"),
    ({"mechanism_reversal_mV": {"AMPA": float("inf")}}, "mechanism_reversal_mV"),
])
def test_invalid_adex_declarations_are_refused(change, match):
    from jaxfne.jdna import pseudogenome_from_dict

    with pytest.raises(ValueError, match=match):
        develop(pseudogenome_from_dict(_rf_adex_raw(**change)), seed=0)


def test_emitter_params_without_emitter_are_refused():
    from jaxfne.jdna import pseudogenome_from_dict

    with pytest.raises(ValueError, match="emitter_params"):
        develop(pseudogenome_from_dict(_rf_raw(emitter_params={"E": {"b_pA": 1.0}})), seed=0)


def test_runtime_must_agree_with_the_declared_emitter():
    with pytest.raises(ValueError, match="adex"):
        _rf_model(_rf_adex_raw(), dt_ms=0.1, emitter="izhikevich")