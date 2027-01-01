"""Regression protection for the 0.4.17 AGSDR surface classification.

Locks the CANONICAL / EXPERIMENTAL / COMPATIBILITY / TUTORIAL distinctions
established in the 0.4.17 semantic contract (G1) so docs and API surfaces
cannot silently collapse them again:

- `AGSDR_SURFACE_CLASSIFICATION` registry exists and maps every AGSDR-labelled
  surface to exactly one classification.
- The canonical engines are what `Model.tune(optimizer="AGSDR")` dispatches to;
  `agsdr_transform` (EXPERIMENTAL) is NOT reachable from the string/spec
  dispatch and requires an explicit PRNG key.
- `step_agsdr_transform` / `AGSDRState` remain the documented plain-GD
  misnomer (COMPATIBILITY), not canonical AGSDR.
- Current-facing docs carry the corrected acronym and classification labels;
  the mislabeled patterns found in G1 Review do not reappear.

Truth posture: repository-semantics regression test; no biological claim.
"""

from pathlib import Path

import jax.numpy as jnp
import pytest

from jaxfne.optim import AGSDR_SURFACE_CLASSIFICATION, agsdr_transform
from jaxfne.optim.agsdr import step_agsdr_transform
from jaxfne.optim.core import _resolve_optimizer

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestClassificationRegistry:
    """The registry is the single source of truth for AGSDR surface labels."""

    def test_registry_exists_and_covers_all_surfaces(self):
        assert isinstance(AGSDR_SURFACE_CLASSIFICATION, dict)
        expected = {
            "agsdr": "CANONICAL",
            "agsdr_optax_transform": "CANONICAL",
            "AGSDRStatsState": "CANONICAL",
            "AGSDROptimizerSpec": "CANONICAL",
            "OptimizerSpec": "CANONICAL",
            "_resolve_optimizer": "CANONICAL",
            "_run_agsdr_optimization_loop": "CANONICAL",
            "_agsdr_candidates_from_noise": "CANONICAL",
            "propose_blackbox_candidates": "COMPATIBILITY",
            "_tune_matrix_agsdr_optax": "HYBRID",
            "suite2_tune_noise_agsdr_adam": "HYBRID",
            "agsdr_rate_tuning_panel_grid": "TUTORIAL",
            "agsdr_transform": "EXPERIMENTAL",
            "AGSDR": "COMPATIBILITY",
            "AGSDRState": "COMPATIBILITY",
            "step_agsdr_transform": "COMPATIBILITY",
            "tune_laminar_agsdr": "TUTORIAL",
        }
        assert AGSDR_SURFACE_CLASSIFICATION == expected

    def test_every_registered_name_is_importable(self):
        import jaxfne as jtfne
        import jaxfne.optim as jopt
        import jaxfne.tutorial_utils as jtut

        namespaces = {
            "agsdr": jtfne,
            "agsdr_optax_transform": jopt,
            "AGSDRStatsState": jopt,
            "AGSDROptimizerSpec": jopt,
            "OptimizerSpec": jopt,
            "_resolve_optimizer": jopt,
            "_run_agsdr_optimization_loop": jopt,
            "_agsdr_candidates_from_noise": jopt,
            "propose_blackbox_candidates": jopt,
            "_tune_matrix_agsdr_optax": jopt,
            "suite2_tune_noise_agsdr_adam": jtfne,
            "agsdr_rate_tuning_panel_grid": jtfne.vis,
            "agsdr_transform": jopt,
            "AGSDR": jopt,
            "AGSDRState": jopt,
            "step_agsdr_transform": jopt,
            "tune_laminar_agsdr": jtut,
        }
        for name, ns in namespaces.items():
            assert hasattr(ns, name), f"Registry name {name!r} not importable from {ns.__name__}"

    def test_registry_labels_match_docstring_classifications(self):
        """Each surface's own docstring carries its registry classification."""
        import inspect

        import jaxfne.optim as jopt
        import jaxfne.tutorial_utils as jtut

        surfaces = {
            "agsdr": jopt.agsdr,
            "AGSDROptimizerSpec": jopt.AGSDROptimizerSpec,
            "agsdr_transform": jopt.agsdr_transform,
            "AGSDR": jopt.AGSDR,
            "AGSDRState": jopt.AGSDRState,
            "step_agsdr_transform": jopt.step_agsdr_transform,
            "tune_laminar_agsdr": jtut.tune_laminar_agsdr,
        }
        for name, obj in surfaces.items():
            doc = inspect.getdoc(obj) or ""
            classification = AGSDR_SURFACE_CLASSIFICATION[name]
            if classification in {"EXPERIMENTAL", "COMPATIBILITY", "TUTORIAL"}:
                assert classification in doc, (
                    f"{name} docstring missing {classification} classification label"
                )
            elif classification == "CANONICAL":
                assert ("canonical" in doc.lower()) or ("AGSDR" in doc), (
                    f"{name} docstring missing canonical AGSDR reference"
                )


class TestCanonicalDispatch:
    """Canonical AGSDR is what Model.tune dispatches; EXPERIMENTAL is not."""

    def test_agsdr_string_dispatch_resolves_to_canonical_spec(self):
        spec = _resolve_optimizer("AGSDR")
        assert spec.optimizer == "AGSDR"
        assert spec.optimizer_class == "blackbox"
        assert spec.is_blackbox()

    def test_agsdr_transform_requires_explicit_prng_key(self):
        """EXPERIMENTAL transform must not silently run without a key."""
        pytest.importorskip("optax")
        transform = agsdr_transform()
        with pytest.raises(ValueError, match="PRNG key"):
            transform.update(None, transform.init(1.0))

    def test_raw_transform_object_not_dispatchable_by_string(self):
        """A raw GradientTransformation resolves to optax_custom, not Model.tune's blackbox AGSDR path."""
        pytest.importorskip("optax")
        transform = agsdr_transform()
        resolved = _resolve_optimizer(transform)
        assert resolved.optimizer == "optax_custom"
        assert resolved.optimizer != "AGSDR"


class TestCompatMisnomerLocks:
    """step_agsdr_transform stays the documented plain-GD misnomer."""

    def test_step_agsdr_transform_is_plain_gradient_descent(self):
        u_t = jnp.array([1.0, -2.0])
        grad_l = jnp.array([0.5, 0.25])
        state = object()
        hyper = {"eta": 0.1}
        u_next, state_out = step_agsdr_transform(u_t, grad_l, state, hyper)
        expected = u_t - 0.1 * grad_l
        assert jnp.allclose(u_next, expected)
        assert state_out is state  # state passed through unchanged

    def test_step_agsdr_transform_state_fields_never_read(self):
        """Genetic/adaptive fields exist but are inert (documented misnomer)."""
        u_t = jnp.array([1.0])
        grad_l = jnp.array([1.0])
        hyper = {"eta": 0.1}
        u_next, _ = step_agsdr_transform(u_t, grad_l, None, hyper)
        assert jnp.allclose(u_next, 0.9)


class TestDocsClassification:
    """Current-facing docs carry the corrected acronym and labels."""

    def test_acronym_canonical_in_current_facing_docs(self):
        canonical = "Adaptive Genetic Stochastic Delta Rule"
        for rel in ["docs/reference/api/readout/objectives.md"]:
            text = (REPO_ROOT / rel).read_text(encoding="utf-8")
            assert canonical in text, f"{rel} missing canonical AGSDR expansion"

    def test_mislabeled_grid_search_relabeled(self):
        text = (REPO_ROOT / "docs/theory/notes/BASELINE_DRIVE_REFERENCE.md").read_text(encoding="utf-8")
        assert "grid search" in text.lower()
        assert "separate from the AGSDR" in text

    def test_objective_grammar_uses_factory_not_legacy_class(self):
        text = (REPO_ROOT / "docs/guides/grammar/objective_grammar.md").read_text(encoding="utf-8")
        assert "jtfne.agsdr(" in text
        assert "COMPATIBILITY" in text
        assert "jtfne.AGSDR(" not in text

    def test_objectives_page_annotates_classifications(self):
        text = (REPO_ROOT / "docs/reference/api/readout/objectives.md").read_text(encoding="utf-8")
        for label in ["CANONICAL", "EXPERIMENTAL", "COMPATIBILITY", "TUTORIAL"]:
            assert label in text
        assert "Adaptive GSDR" not in text

    def test_sharding_docs_reference_canonical_loop(self):
        text = (REPO_ROOT / "docs/reference/api/core/sharding.md").read_text(encoding="utf-8")
        assert "_run_agsdr_optimization_loop" in text

    def test_source_uses_canonical_acronym_only(self):
        """No hyphenated 'Genetic-Stochastic' variant survives in jaxfne/."""
        hits = []
        for py_path in (REPO_ROOT / "jaxfne").rglob("*.py"):
            text = py_path.read_text(encoding="utf-8", errors="ignore")
            if "Genetic-Stochastic" in text:
                hits.append(str(py_path))
        assert hits == [], f"Found non-canonical acronym variant in: {hits}"


class TestOptaxAndCanonicalAGSDROptaxV0518:
    """Native optax.GradientTransformation dispatch & Optax-compliant agsdr_optax_transform."""

    def test_resolve_optimizer_accepts_adamw_and_raw_optax_transform(self):
        optax = pytest.importorskip("optax")
        from jaxfne.optim import optax_adamw
        from jaxfne.optim.core import _resolve_optax_tx

        sp_aw = _resolve_optimizer("OPTAX_ADAMW")
        assert sp_aw.optimizer == "optax_adamw"
        assert sp_aw.is_differentiable_path()

        sp_aw2 = optax_adamw(learning_rate=2e-3, weight_decay=5e-4, differentiability_status="differentiable")
        assert sp_aw2.gradient_path_safe()
        tx_aw2 = _resolve_optax_tx(sp_aw2)
        assert hasattr(tx_aw2, "init") and hasattr(tx_aw2, "update")

        chain_tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(1e-2, weight_decay=1e-4))
        sp_custom = _resolve_optimizer(chain_tx)
        assert sp_custom.optimizer == "optax_custom"
        assert sp_custom.differentiability_status == "not_checked"
        assert sp_custom.surrogate_status == "not_applicable"
        assert sp_custom.to_dict()["metadata"]["optax_transform"] == type(chain_tx).__name__
        assert _resolve_optax_tx(sp_custom) is chain_tx

        with pytest.raises(ValueError) as exc_info:
            _resolve_optimizer("SDR")
        assert "'SDR'" not in str(exc_info.value).split("expected one of", 1)[1]

    def test_agsdr_optax_transform_alpha1_identity_and_adaptive_kr(self):
        optax = pytest.importorskip("optax")
        import jax
        from jaxfne.optim import agsdr_optax_transform

        p = jnp.array([1.0, -2.0, 0.5], dtype=jnp.float32)
        g = jnp.array([0.2, -0.3, 0.4], dtype=jnp.float32)
        r = jnp.array([-5.0, 5.0, -5.0], dtype=jnp.float32)

        for base in (optax.sgd(0.05, momentum=0.9), optax.adamw(1e-2, weight_decay=1e-3)):
            ag = agsdr_optax_transform(base, mode="supervised")
            u_ref, _ = base.update(g, base.init(p), p)
            u_ag, _ = ag.update(g, ag.init(p), p, aux_updates=r)
            assert jnp.array_equal(u_ref, u_ag)

        tx = agsdr_optax_transform(optax.adamw(0.05), mode="AGSDR-H", adaptive_kr=True, eps_budget=0.5, k_min=1, k_max=6)
        st0 = tx.init(p)

        def _step(carry, _):
            w, st = carry
            u, st_n = tx.update(0.1 * w, st, w, aux_updates=0.1 * w)
            return (optax.apply_updates(w, u), st_n), None

        (_, st_f), _ = jax.lax.scan(_step, (p, st0), jnp.arange(10))
        assert 1 <= int(st_f.aux_evals) < 10


def test_r01_optax_adamw_and_chain_pass_params_with_weight_decay() -> None:
    import jax.numpy as jnp
    optax = pytest.importorskip("optax")
    from jaxfne.optim.core import _run_optax_clipped_loop

    def loss_fn(th):
        return jnp.sum((th - 2.0) ** 2)

    tx_wd = optax.chain(optax.clip_by_global_norm(10.0), optax.adamw(learning_rate=0.05, weight_decay=0.5))
    tx_no_wd = optax.chain(optax.clip_by_global_norm(10.0), optax.adamw(learning_rate=0.05, weight_decay=0.0))
    th_wd, _, _, fb_wd = _run_optax_clipped_loop(
        loss_fn=loss_fn, init_theta=jnp.asarray([0.5, 0.5], dtype=jnp.float32), lo=0.0, hi=5.0, tx=tx_wd, n_steps=20, scalar=False
    )
    th_no, _, _, fb_no = _run_optax_clipped_loop(
        loss_fn=loss_fn, init_theta=jnp.asarray([0.5, 0.5], dtype=jnp.float32), lo=0.0, hi=5.0, tx=tx_no_wd, n_steps=20, scalar=False
    )
    assert fb_wd == 0 and fb_no == 0
    # Weight decay pulls parameters closer to zero than zero-WD AdamW
    assert float(th_wd[0]) < float(th_no[0])


def test_r04_agsdr_transform_refused_on_model_tune_path() -> None:
    import pytest
    optax = pytest.importorskip("optax")
    from jaxfne.optim.agsdr import agsdr_optax_transform
    from jaxfne.optim.core import _resolve_optimizer

    tx = agsdr_optax_transform(optax.adam(1e-2), mode="AGSDR-H")
    with pytest.raises(ValueError, match="aux_updates"):
        _resolve_optimizer(tx)

    # mode='supervised' is allowed
    tx_sup = agsdr_optax_transform(optax.adam(1e-2), mode="supervised")
    spec = _resolve_optimizer(tx_sup)
    assert spec.optimizer == "optax_custom"


def test_optimizer_spec_refuses_non_supervised_agsdr_transform() -> None:
    """OptimizerSpec(optax_transform=...) must reject non-supervised AGSDR transforms."""
    optax = pytest.importorskip("optax")
    from jaxfne.optim import OptimizerSpec
    from jaxfne.optim.agsdr import VALID_AGSDR_MODES, agsdr_optax_transform
    from jaxfne.optim.core import _resolve_optax_tx, _resolve_optimizer

    non_supervised = sorted(VALID_AGSDR_MODES - {"supervised"})
    assert non_supervised
    for mode in non_supervised:
        tx = agsdr_optax_transform(optax.adam(1e-2), mode=mode)
        spec = OptimizerSpec(
            optimizer="optax_custom",
            optimizer_class="differentiable",
            differentiability_status="differentiable",
            surrogate_status="not_applicable",
            optax_transform=tx,
        )
        with pytest.raises(ValueError, match="aux_updates"):
            _resolve_optimizer(spec)
        with pytest.raises(ValueError, match="aux_updates"):
            _resolve_optax_tx(spec)

    tx_sup = agsdr_optax_transform(optax.adam(1e-2), mode="supervised")
    spec_sup = OptimizerSpec(
        optimizer="optax_custom",
        optimizer_class="differentiable",
        differentiability_status="differentiable",
        surrogate_status="not_applicable",
        optax_transform=tx_sup,
    )
    assert _resolve_optimizer(spec_sup) is spec_sup
    assert _resolve_optax_tx(spec_sup) is tx_sup


def test_optax_chain_refuses_non_supervised_agsdr_transform() -> None:
    """optax.chain (flat or nested) wrapping non-supervised AGSDR must be refused."""
    optax = pytest.importorskip("optax")
    from jaxfne.optim import OptimizerSpec
    from jaxfne.optim.agsdr import VALID_AGSDR_MODES, agsdr_optax_transform
    from jaxfne.optim.core import _resolve_optax_tx, _resolve_optimizer

    def _make_spec(tx):
        return OptimizerSpec(
            optimizer="optax_custom",
            optimizer_class="differentiable",
            differentiability_status="differentiable",
            surrogate_status="not_applicable",
            optax_transform=tx,
        )

    non_supervised = sorted(VALID_AGSDR_MODES - {"supervised"})
    assert non_supervised
    for mode in non_supervised:
        flat_chain = optax.chain(
            optax.clip_by_global_norm(1.0),
            agsdr_optax_transform(optax.adam(1e-2), mode=mode),
        )
        nested_chain = optax.chain(
            optax.clip_by_global_norm(1.0),
            optax.chain(
                optax.adam(1e-2),
                agsdr_optax_transform(optax.sgd(1e-2), mode=mode),
            ),
        )
        for tx in (flat_chain, nested_chain):
            spec = _make_spec(tx)
            with pytest.raises(ValueError, match="aux_updates"):
                _resolve_optimizer(tx)
            with pytest.raises(ValueError, match="aux_updates"):
                _resolve_optimizer(spec)
            with pytest.raises(ValueError, match="aux_updates"):
                _resolve_optax_tx(spec)

    # Controls: supervised chain (flat and nested) and plain optax chain pass unchanged.
    flat_sup = optax.chain(
        optax.clip_by_global_norm(1.0),
        agsdr_optax_transform(optax.adam(1e-2), mode="supervised"),
    )
    nested_sup = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.chain(
            optax.adam(1e-2),
            agsdr_optax_transform(optax.sgd(1e-2), mode="supervised"),
        ),
    )
    plain_chain = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(1e-2))
    for tx in (flat_sup, nested_sup, plain_chain):
        resolved = _resolve_optimizer(tx)
        assert resolved.optimizer == "optax_custom"
        assert resolved.optax_transform is tx
        spec = _make_spec(tx)
        assert _resolve_optimizer(spec) is spec
        assert _resolve_optax_tx(spec) is tx


def test_optax_named_chain_and_multi_transform_refuse_non_supervised_agsdr() -> None:
    """optax.named_chain, partition, and multi_transform wrapping non-supervised AGSDR must be refused."""
    optax = pytest.importorskip("optax")
    from jaxfne.optim import OptimizerSpec
    from jaxfne.optim.agsdr import VALID_AGSDR_MODES, agsdr_optax_transform
    from jaxfne.optim.core import _resolve_optax_tx, _resolve_optimizer

    def _make_spec(tx):
        return OptimizerSpec(
            optimizer="optax_custom",
            optimizer_class="differentiable",
            differentiability_status="differentiable",
            surrogate_status="not_applicable",
            optax_transform=tx,
        )

    non_supervised = sorted(VALID_AGSDR_MODES - {"supervised"})
    assert non_supervised
    for mode in non_supervised:
        ag_tx = agsdr_optax_transform(optax.adam(1e-2), mode=mode)
        named_tx = optax.named_chain(("clip", optax.clip_by_global_norm(1.0)), ("ag", ag_tx))
        multi_tx = optax.multi_transform({"a": optax.sgd(1e-2), "b": ag_tx}, param_labels="b")
        part_tx = optax.partition({"a": optax.sgd(1e-2), "b": ag_tx}, param_labels="b")
        for tx in (named_tx, multi_tx, part_tx):
            spec = _make_spec(tx)
            with pytest.raises(ValueError, match="aux_updates"):
                _resolve_optimizer(tx)
            with pytest.raises(ValueError, match="aux_updates"):
                _resolve_optimizer(spec)
            with pytest.raises(ValueError, match="aux_updates"):
                _resolve_optax_tx(spec)

    # Controls: supervised mode and plain wrappers pass unchanged.
    sup_ag = agsdr_optax_transform(optax.adam(1e-2), mode="supervised")
    controls = (
        optax.named_chain(("clip", optax.clip_by_global_norm(1.0)), ("ag", sup_ag)),
        optax.named_chain(("clip", optax.clip_by_global_norm(1.0)), ("adam", optax.adam(1e-2))),
        optax.multi_transform({"a": optax.sgd(1e-2), "b": sup_ag}, param_labels="b"),
        optax.multi_transform({"a": optax.sgd(1e-2), "b": optax.adam(1e-2)}, param_labels="b"),
        optax.partition({"a": optax.sgd(1e-2), "b": sup_ag}, param_labels="b"),
    )
    for tx in controls:
        resolved = _resolve_optimizer(tx)
        assert resolved.optimizer == "optax_custom"
        assert resolved.optax_transform is tx
        spec = _make_spec(tx)
        assert _resolve_optimizer(spec) is spec
        assert _resolve_optax_tx(spec) is tx


def test_optax_wrapper_combinators_refuse_non_supervised_agsdr() -> None:
    """Optax 0.2.9 wrapper combinators nesting non-supervised AGSDR must be refused."""
    optax = pytest.importorskip("optax")
    from jaxfne.optim import OptimizerSpec
    from jaxfne.optim.agsdr import agsdr_optax_transform
    from jaxfne.optim.core import _resolve_optax_tx, _resolve_optimizer

    def _make_spec(tx):
        return OptimizerSpec(
            optimizer="optax_custom",
            optimizer_class="differentiable",
            differentiability_status="differentiable",
            surrogate_status="not_applicable",
            optax_transform=tx,
        )

    def _wrap_cases(inner):
        ms = optax.MultiSteps(inner, every_k_schedule=2)
        return [
            ("masked", optax.masked(inner, {"a": True})),
            ("flatten", optax.flatten(inner)),
            ("apply_if_finite", optax.apply_if_finite(inner, 5)),
            ("conditionally_transform", optax.conditionally_transform(inner, lambda step: step >= 0)),
            ("conditionally_mask", optax.conditionally_mask(inner, lambda step: step >= 0)),
            ("with_extra_args_support", optax.with_extra_args_support(inner)),
            ("lookahead", optax.lookahead(inner, sync_period=2, slow_step_size=0.5)),
            ("MultiSteps", ms),
            ("MultiSteps.gt", ms.gradient_transformation()),
            ("monitor", optax.monitor({"m": inner})),
            ("selective_transform", optax.selective_transform(inner, freeze_mask={"a": True})),
            ("contrib.schedule_free", optax.contrib.schedule_free(inner, learning_rate=1e-2)),
            ("contrib.mechanize", optax.contrib.mechanize(inner)),
            ("contrib.sam_opaque_false", optax.contrib.sam(inner, optax.sgd(1e-2), sync_period=2, opaque_mode=False)),
            ("contrib.sam_opaque_true", optax.contrib.sam(inner, optax.sgd(1e-2), sync_period=2, opaque_mode=True)),
            ("contrib.sam_adv", optax.contrib.sam(optax.sgd(1e-2), inner, sync_period=2)),
            ("contrib.split_real_and_imaginary", optax.contrib.split_real_and_imaginary(inner)),
            ("contrib.galore", optax.contrib.galore(1e-2, base_optimizer=inner)),
            ("contrib.scale_by_galore", optax.contrib.scale_by_galore(base_optimizer=inner)),
            ("contrib.sophia", optax.contrib.sophia(1e-2, hessian_diagonal_fn=inner)),
            ("lbfgs_linesearch", optax.lbfgs(linesearch=inner)),
            (
                "inject_hyperparams_closure",
                optax.inject_hyperparams(lambda lr: optax.chain(optax.scale(lr), inner))(lr=1e-2),
            ),
            (
                "inject_hyperparams_other_hp",
                optax.inject_hyperparams(lambda base_tx, lr: optax.chain(optax.scale(lr), base_tx))(
                    base_tx=inner, lr=1e-2
                ),
            ),
            (
                "inject_stateful_hyperparams_closure",
                optax.inject_stateful_hyperparams(lambda lr: optax.chain(optax.scale(lr), inner))(lr=1e-2),
            ),
            ("supervised_wrapping_inner", agsdr_optax_transform(inner, mode="supervised")),
            (
                "nested_wrappers",
                optax.masked(
                    optax.flatten(optax.apply_if_finite(optax.chain(optax.clip_by_global_norm(1.0), inner), 3)),
                    {"a": True},
                ),
            ),
        ]

    ag_tx = agsdr_optax_transform(optax.adam(1e-2), mode="AGSDR-H")
    bad_cases = _wrap_cases(ag_tx) + [
        (
            "inject_hyperparams_direct_factory",
            optax.inject_hyperparams(agsdr_optax_transform)(inner_optimizer=optax.adam(1e-2), mode="AGSDR-H"),
        ),
        (
            "inject_hyperparams_direct_default_mode",
            optax.inject_hyperparams(agsdr_optax_transform)(inner_optimizer=optax.adam(1e-2)),
        ),
        (
            "inject_stateful_hyperparams_direct_factory",
            optax.inject_stateful_hyperparams(agsdr_optax_transform)(
                inner_optimizer=optax.adam(1e-2), mode="AGSDR-H"
            ),
        ),
    ]

    failures: list[str] = []
    for label, tx in bad_cases:
        spec = _make_spec(tx)
        for path_name, fn in (
            ("_resolve_optimizer(tx)", lambda tx=tx: _resolve_optimizer(tx)),
            ("_resolve_optimizer(spec)", lambda spec=spec: _resolve_optimizer(spec)),
            ("_resolve_optax_tx(spec)", lambda spec=spec: _resolve_optax_tx(spec)),
        ):
            try:
                fn()
            except ValueError as exc:
                if "aux_updates" not in str(exc):
                    failures.append(f"{label} via {path_name}: unexpected ValueError {exc!r}")
            else:
                failures.append(f"{label} via {path_name}: did NOT raise ValueError")
    assert not failures, "Non-supervised AGSDR bypassed guard:\n" + "\n".join(failures)

    # Controls: supervised AGSDR, plain adam/sgd wrapped, and standalone reduce_on_plateau must pass.
    sup_ag = agsdr_optax_transform(optax.adam(1e-2), mode="supervised")
    good_cases = (
        _wrap_cases(sup_ag)
        + _wrap_cases(optax.adam(1e-2))
        + [
            ("plain_sgd", optax.sgd(1e-2)),
            ("contrib.reduce_on_plateau", optax.contrib.reduce_on_plateau(patience=2)),
            (
                "inject_hyperparams_supervised_factory",
                optax.inject_hyperparams(agsdr_optax_transform)(
                    inner_optimizer=optax.adam(1e-2), mode="supervised"
                ),
            ),
            (
                "inject_hyperparams_plain_adam",
                optax.inject_hyperparams(optax.adam)(learning_rate=1e-2),
            ),
        ]
    )
    for label, tx in good_cases:
        resolved = _resolve_optimizer(tx)
        assert resolved.optimizer == "optax_custom", f"{label}: unexpected optimizer {resolved.optimizer!r}"
        assert resolved.optax_transform is tx, f"{label}: transform identity changed"
        spec = _make_spec(tx)
        assert _resolve_optimizer(spec) is spec, f"{label}: spec identity changed"
        assert _resolve_optax_tx(spec) is tx, f"{label}: resolved tx identity changed"

    # Plain GradientTransformation wrapped by with_extra_args_support still gets inspected.
    def _plain_init(params):
        return ()

    def _plain_update(updates, state, params=None):
        return updates, state

    _plain_update._is_jaxfne_agsdr = True  # type: ignore[attr-defined]
    _plain_update._agsdr_mode = "AGSDR-H"  # type: ignore[attr-defined]
    wrapped_plain = optax.with_extra_args_support(optax.GradientTransformation(_plain_init, _plain_update))
    with pytest.raises(ValueError, match="aux_updates"):
        _resolve_optimizer(wrapped_plain)

    # Cycle safety and dict-before-.update handling.
    from jaxfne.optim.core import _reject_unwired_agsdr_transform

    cyclic: dict[str, object] = {}
    cyclic["self"] = cyclic
    cyclic["bad"] = ag_tx
    with pytest.raises(ValueError, match="aux_updates"):
        _reject_unwired_agsdr_transform(cyclic)

    cyclic_clean: dict[str, object] = {}
    cyclic_clean["self"] = cyclic_clean
    cyclic_clean["ok"] = optax.adam(1e-2)
    _reject_unwired_agsdr_transform(cyclic_clean)


def test_supervised_agsdr_transform_in_documented_spec_runs_in_model_tune() -> None:
    """The spec shown in the docs (with surrogate_status) builds, and Model.tune runs it."""
    import math

    import pytest
    optax = pytest.importorskip("optax")
    import jaxfne
    from jaxfne.optim import OptimizerSpec
    from jaxfne.optim.agsdr import agsdr_optax_transform

    tx = agsdr_optax_transform(optax.adam(0.05), mode="supervised")
    # Control: without surrogate_status the spec is refused.
    with pytest.raises(TypeError, match="surrogate_status"):
        OptimizerSpec(
            optimizer="optax_custom",
            optimizer_class="differentiable",
            differentiability_status="differentiable",
            optax_transform=tx,
        )
    spec = OptimizerSpec(
        optimizer="optax_custom",
        optimizer_class="differentiable",
        differentiability_status="differentiable",
        surrogate_status="not_applicable",
        optax_transform=tx,
    )

    cfg = (
        jaxfne.configuration()
        .network(n=20, cell_types={"E": 0.8, "PV": 0.2})
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann")
        .probe(name="probe", modes=["spikes", "V_m"])
    )
    model = jaxfne.construct(cfg)
    sim = jaxfne.simulation(duration_ms=20.0, dt_ms=0.1, seed=0)
    baseline = model.simulate(sim)
    target = float(abs(baseline.field.source_proxy).mean()) * 2.0
    objective = jaxfne.objective().loss("hit_target", metric="source_proxy_abs_mean", target=target)
    res = model.tune(objectives=objective, optimizer=spec, simulation=sim, steps=10)
    assert res.summary["tuning_status"] == "differentiable_source_scale_loop_v0.1"
    assert math.isfinite(res.best_score)
    assert res.history[-1]["loss"] < res.history[0]["loss"]


def test_agsdr_update_without_aux_updates_is_the_inner_update_in_every_mode() -> None:
    import numpy as np
    optax = pytest.importorskip("optax")
    from jaxfne.optim.agsdr import agsdr_optax_transform

    params = jnp.asarray([1.0, -0.5], dtype=jnp.float32)
    grad = jnp.asarray([0.3, 0.1], dtype=jnp.float32)
    inner = optax.adam(0.05)
    expected, _ = inner.update(grad, inner.init(params), params)
    for mode in ("supervised", "AGSDR-H", "static_gsdr"):
        tx = agsdr_optax_transform(optax.adam(0.05), mode=mode)
        got, _ = tx.update(grad, tx.init(params), params)
        np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))


def test_r07_agsdr_x64_lax_scan_preserves_float64_leaf_dtypes() -> None:
    import jax
    import jax.numpy as jnp
    optax = pytest.importorskip("optax")
    from jaxfne.optim.agsdr import agsdr_optax_transform

    with jax.enable_x64():
        tx = agsdr_optax_transform(optax.adam(1e-2), mode="AGSDR-H")
        p0 = jnp.asarray([1.0, -0.5], dtype=jnp.float64)
        st0 = tx.init(p0)
        assert st0.cached_alpha.dtype == jnp.float64
        assert st0.v_s.dtype == jnp.float64

        def _body(carry, i):
            p, st = carry
            gs = jnp.asarray([0.1 * i, -0.2], dtype=jnp.float64)
            gr = jnp.asarray([0.05, -0.1 * i], dtype=jnp.float64)
            upd, st_n = tx.update(gs, st, p, aux_updates=gr)
            return (optax.apply_updates(p, upd), st_n), st_n.cached_alpha

        (pf, stf), alphas = jax.lax.scan(_body, (p0, st0), jnp.arange(1, 6, dtype=jnp.float64))
        assert pf.dtype == jnp.float64
        assert stf.cached_alpha.dtype == jnp.float64
        assert alphas.dtype == jnp.float64


def test_r09_k_alpha_debias_converges_on_constant_variance_stream() -> None:
    import jax
    import jax.numpy as jnp
    optax = pytest.importorskip("optax")
    from jaxfne.optim.agsdr import agsdr_optax_transform

    tx = agsdr_optax_transform(optax.adam(1e-2), mode="AGSDR-B", ema_decay=0.9, k_alpha=3)
    p = jnp.zeros((4,), dtype=jnp.float32)
    st = tx.init(p)
    key = jax.random.PRNGKey(0)
    for _ in range(300):
        key, k1, k2 = jax.random.split(key, 3)
        gs = jax.random.normal(k1, (4,), dtype=jnp.float32)
        gr = jax.random.normal(k2, (4,), dtype=jnp.float32)
        _, st = tx.update(gs, st, p, aux_updates=gr)
    # 99 EMA updates at d=0.9 -> ema_step == 99, v_s near E[||gs - mu||^2] ~ 4.0 (not biased down)
    assert int(st.ema_step) == 99
    assert 2.5 < float(st.v_s) < 6.5


def test_r16_optax_adamw_config_and_duck_type_status() -> None:
    optax = pytest.importorskip("optax")
    from jaxfne._config import Configuration
    from jaxfne.optim.core import _resolve_optimizer

    cfg = Configuration().optimizer(optimizer_family="optax_adamw")
    assert cfg is not None
    spec = _resolve_optimizer(optax.adam(1e-3))
    assert spec.differentiability_status == "not_checked"
    assert spec.surrogate_status == "not_applicable"


def test_agsdr_alpha_one_mixing_equals_inner_optimizer_exactly() -> None:
    """With alpha_t == 1 the mixed gradient is the plain one, whatever aux_updates say."""
    import numpy as np
    optax = pytest.importorskip("optax")
    from jaxfne.optim.agsdr import agsdr_optax_transform

    params = jnp.asarray([1.0, -0.5, 0.25], dtype=jnp.float32)
    grads = [jnp.asarray(v, dtype=jnp.float32) for v in ([0.3, 0.1, -0.2], [0.1, -0.4, 0.5], [-0.2, 0.2, 0.1])]
    auxes = [jnp.asarray(v, dtype=jnp.float32) for v in ([9.0, -9.0, 9.0], [-7.0, 3.0, 1.0], [5.0, 5.0, -5.0])]
    inner = optax.adam(0.05)
    tx = agsdr_optax_transform(optax.adam(0.05), mode="static_gsdr", static_alpha=1.0)
    st_ref, st_tx = inner.init(params), tx.init(params)
    for g, r in zip(grads, auxes):
        u_ref, st_ref = inner.update(g, st_ref, params)
        u_tx, st_tx = tx.update(g, st_tx, params, aux_updates=r)
        assert float(st_tx.cached_alpha) == 1.0
        np.testing.assert_array_equal(np.asarray(u_tx), np.asarray(u_ref))


def test_agsdr_v_mixing_follows_documented_alpha_formula() -> None:
    """AGSDR-V: alpha = clip((v_r - c)/(v_s + v_r - 2c)) with c = 0, EMA-debiased variances, by hand."""
    import numpy as np
    optax = pytest.importorskip("optax")
    from jaxfne.optim.agsdr import agsdr_optax_transform

    s0, s1 = np.array([1.0, 0.0, 0.0]), np.array([1.0, 1.0, 0.0])
    r0, r1 = np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 3.0])
    # Step 0 has no variance yet: fallback alpha = 1 (v_s <= v_r). At step 1 the EMA is debiased
    # by (1 - decay), so v_s = |s1 - s0|^2 = 1 and v_r = |r1 - r0|^2 = 4 exactly; c = 0 by definition.
    v_s, v_r = float(np.sum((s1 - s0) ** 2)), float(np.sum((r1 - r0) ** 2))
    alpha1 = v_r / (v_s + v_r)
    assert alpha1 == pytest.approx(0.8)
    expected_step0 = -s0
    expected_step1 = -(alpha1 * s1 + (1.0 - alpha1) * r1)

    tx = agsdr_optax_transform(optax.sgd(1.0), mode="AGSDR-V", ema_decay=0.9)
    params = jnp.zeros(3, dtype=jnp.float32)
    st = tx.init(params)

    def f32(a):
        return jnp.asarray(a, dtype=jnp.float32)

    u0, st = tx.update(f32(s0), st, params, aux_updates=f32(r0))
    np.testing.assert_allclose(np.asarray(u0), expected_step0, rtol=1e-6, atol=1e-7)
    assert float(st.cached_alpha) == 1.0
    u1, st = tx.update(f32(s1), st, params, aux_updates=f32(r1))
    # The debiased EMA variances themselves (without the debias they would be (1 - 0.9) times these).
    assert float(st.v_s) == pytest.approx(v_s, rel=1e-5)
    assert float(st.v_r) == pytest.approx(v_r, rel=1e-5)
    assert float(st.cached_alpha) == pytest.approx(alpha1, rel=1e-5)
    np.testing.assert_allclose(np.asarray(u1), expected_step1, rtol=1e-5, atol=1e-6)
