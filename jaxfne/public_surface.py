"""0.4.13 public semantic / API contract (Pass 1).

Classifies root exports into CANONICAL, ADVANCED, COMPATIBILITY, and
EXPERIMENTAL_INTERNAL tiers. ``hdp_params`` is a compatibility transport;
semantic groups are validated separately from flat key presence.

This module is the authority for ``jaxfne.__all__`` after 0.4.13 Pass 1.
"""

from __future__ import annotations

from typing import Any, Final, Literal

Tier = Literal["CANONICAL", "ADVANCED", "COMPATIBILITY", "EXPERIMENTAL_INTERNAL"]

PUBLIC_SURFACE_VERSION: Final[str] = "0.4.13-pass1"

# Internal dispatch identifiers: not public vocabulary.
INTERNAL_HDP_RULE_IDS: Final[frozenset[str]] = frozenset({"population_vector_restoring"})

# --- hdp_params semantic groups (compatibility transport, not conceptual API) ---

HDP_PARAM_GROUP_H_STATE: Final[frozenset[str]] = frozenset(
    {
        "h_state_dim",
        "h_state_locality",
        "h_state_readout",
        "h_state_coupling",
    }
)

HDP_PARAM_GROUP_H_DYNAMICS: Final[frozenset[str]] = frozenset(
    {
        "hdp_rule",
        "K_HDP",
        "tau_0_ms",
        "alpha",
        "beta",
        "gamma",
        "delta",
        "C_spike",
        "K_ctrl",
        "K_w_ctrl",
        "rho_passive",
        "barrier_c",
        "barrier_d",
        "barrier_eps",
        "H_min",
        "H_max",
        "H_boost_gain",
        "size_scale_by_cell_type",
        "size_scale_override",
        "noise_scale",
        "record_dH_components",
        "record_edge_current",
        "record_weight_trace",
        "w_floor",
        "w_ceiling",
        "v_floor",
        "v_ceiling",
        "u_abs_max",
        "syn_abs_max",
        "enable_boundary_stabilization",
        "tau_r_s",
        "tau_H_E_s",
        "tau_H_I_s",
        "K_H",
        "g_H",
        "k_L",
        "k_H",
        "beta_softplus",
        "r_L",
        "r_H",
        "r_bar_init",
        "record_boundary_components",
        # Transport for registered-rule coefficients, consumed by the
        # registrable kernel via hdp_rule_params (0.5.3 item 7b: previously
        # flagged as unrecognized although execution relies on it).
        "hdp_rule_params",
        # Per-edge plasticity gate consumed by both HDP kernels (0.5.3
        # item 5: enable/disable/clamp per projection).
        "plasticity_mask",
    }
)

HDP_PARAM_GROUP_THETA_ADAPTATION: Final[frozenset[str]] = frozenset(
    {
        "controller_B",
        "controller_lambda",
        "controller_tau_H_s",
        "controller_tau_theta_s",
        "controller_rate_setpoint_E_hz",
        "controller_rate_setpoint_I_hz",
        "controller_theta_S_init",
        "m_ei_edge_mask",
        "e_neuron_mask",
        "theta_m_EI_bounds",
        "theta_eta_a_bounds",
    }
)

HDP_PARAM_GROUPS: Final[dict[str, frozenset[str]]] = {
    "h_state": HDP_PARAM_GROUP_H_STATE,
    "h_dynamics": HDP_PARAM_GROUP_H_DYNAMICS,
    "theta_adaptation": HDP_PARAM_GROUP_THETA_ADAPTATION,
}

KNOWN_HDP_PARAM_KEYS: Final[frozenset[str]] = frozenset().union(*HDP_PARAM_GROUPS.values())

# Population-H public semantics use locality, not MVC dispatch names.
PUBLIC_H_STATE_LOCALITIES: Final[frozenset[str]] = frozenset({"node", "population"})

COMPATIBILITY_DEPRECATIONS: Final[dict[str, str]] = {
    "Net": "Use Model instead; Net is a deprecated compatibility alias (retained; removal unscheduled).",
    "Config": "Use Configuration instead; Config is a deprecated compatibility alias (retained; removal unscheduled).",
    "AGSDR": "Use agsdr() instead; AGSDR is a legacy adapter.",
    "construct_neuronal_tensor": "Use construct(tensor, RuntimeConfiguration(...)) instead.",
    "load_neuronal_tensor": "Use load(path) instead.",
    "agsdr_transform": "Advanced Optax transform; prefer agsdr() spec at root.",
    "gsdr_transform": "Advanced Optax transform; prefer gsdr() spec at root.",
    "sdr_transform": "Advanced Optax transform.",
    "step_gsgd_transform": "Advanced Optax transform; prefer gsgd() spec at root.",
}

# --- Tier classification (260 symbols at 0.4.13 baseline) ---

_CANONICAL: Final[frozenset[str]] = frozenset(
    {
        # CircuitSpec → Model → Signals
        "AxisSpec",
        "BasisSpec",
        "Configuration",
        "ContinuationState",
        "DatasetSpec",
        "DynamicState",
        "LaminarPopulation",
        "LaminarSourceGeometry",
        "Model",
        "NodeIdentity",
        "Objective",
        "ObjectiveReport",
        "Paradigm",
        "ParadigmCondition",
        "ParadigmEvent",
        "Probe",
        "ReadoutResult",
        "ReadoutSpec",
        "RunReceipt",
        # Runtime ownership (2026-08-22 W4 scoping): RuntimeConfig is the single
        # owner of execution-policy semantics (backend/dtype/jit/vmap/kernels)
        # for the Configuration path; RuntimeConfiguration is the tensor-workflow
        # execution config consumed by construct(tensor, runtime) and bridged
        # into the same resolved semantics. One concept, one owner per path;
        # structural merge deferred past the 0.4.17 freeze.
        "RuntimeConfig",
        "RuntimeConfiguration",
        "SelectorSpec",
        "Signal",
        "Signals",
        "Simulation",
        "StimulusSchedule",
        "TrialBatch",
        "TrialBatchResult",
        "TrialResult",
        "TrialSpec",
        "TuneResult",
        "checkpoint_state",
        "compile_step_fn",
        "configuration",
        "connect",
        "construct",
        "dataset_spec",
        "default_basis_spec",
        "dynamic_state_from_model",
        "enable_x64",
        "ensemble_edge_ownership",
        "ensemble_member_seed",
        "evoked_l4_drive_paradigm",
        "get_signal",
        "laminar_source_geometry",
        "migrate_schema",
        "objective",
        "operator_status",
        "paradigm",
        "rate_targets",
        "rate_synchrony_targets",
        "readout_spec",
        "restore_state",
        "run_continuation",
        "run_receipt",
        "provenance_receipt",
        "run_trials",
        "runtime",
        "runtime_report",
        "scan_network",
        "simulate",
        "simulation",
        "stimulus_schedule",
        "trial_batch",
        "with_emitter_parameters",
        # NeuronalTensor
        "Area",
        "AreaConnection",
        "BackgroundNoise",
        "Geometry3D",
        "InterConnection",
        "Layer",
        "NEURONAL_TENSOR_SCHEMA_VERSION",
        "NeuronType",
        "NeuronalTensor",
        "PlasticParams",
        "Pose3D",
        "StaticParams",
        "configs_dir",
        "default_relative_size",
        "list_canonical_neuronal_tensors",
        "load",
        "load_canonical_neuronal_tensor",
        "make_minimal_ei_tensor",
        "merge_neuronal_tensors",
        "neuronal_tensor_to_configuration",
        "save_neuronal_tensor",
        # JDNA (PseudoGenome / development)
        "PseudoGenome",
        "develop",
        "load_pseudogenome",
        "load_canonical_pseudogenome",
        "list_canonical_pseudogenomes",
        # Augmentation (controlled NeuronalTensor transforms, pre-construct)
        "AugmentationRecord",
        "AugmentationSpec",
        "GeometryTransform",
        "H0",
        "PoseEdit",
        "ProvenanceEntry",
        "RangeEdit",
        "ScaleN",
        "ThetaC",
        "ThetaX",
        "W0",
        "augment",
        "clone_tensor",
        # Source / field / probe
        "FieldOutput",
        "LinearReadout",
        "cable_filter_report",
        "cable_filter_sources",
        "cable_filter_tau",
        "compute_fields",
        "construct_source_tensor",
        "csd_tensor",
        "eeg_proxy_transform",
        "emm_proxy_transform",
        "meg_proxy_transform",
        "probe_laminar_modes",
        "project_laminar_sources",
        "project_sources_to_laminar_field",
        "validate_projection_invariants",
        "validate_source_field_status",
        # Objectives / optimizers
        "AGSDROptimizerSpec",
        "EdgeParameterSpec",
        "MatrixParameterSpec",
        "OptimizerSpec",
        "agsdr",
        "edge_parameter",
        "gsdr",
        "gsgd",
        "matrix_parameter",
        "optax_adam",
        "optax_adamw",
        "optax_sgd",
        "random_search",
        "require_optax",
        # HDP family (RBS / h_state_* are compatibility API names for hidden state)
        "DEFAULT_HDP",
        # Emitters (family types, not low-level kernels)
        "Emitter",
        "IzhikevichEmitter",
        # Builders / presets used in grammar tutorials
        "CANONICAL_LAYERS_6L",
        "CANONICAL_LAYER_CELL_TYPE_FRACTIONS",
        "CANONICAL_LAYER_CELL_TYPE_FRACTIONS_5L",
        "CANONICAL_Z_BANDS",
        "CANONICAL_Z_BANDS_5L",
        "CELL_TYPE_PRESETS",
        "DEFAULT_LAYERS",
        "DEFAULT_SPIKE_IMPULSE_GAIN",
        "FLAT_CELL_TYPE_FRACTIONS",
        "RECEPTOR_KINETICS",
        "build_laminar_column",
        "build_multi_area_columns",
        "build_tutorial_laminar_column",
        "compile_connection_rules",
        "ConnectionCompileResult",
        "default_complete_configuration",
        "default_cortical_column_config",
        "laminar_cortex_config",
        # Paradigms
        "coop_omission_oddball_for_model",
        "coop_omission_oddball_for_neuronal_tensor",
        "coop_omission_oddball_paradigm",
        "general_delayed_match_to_sample_paradigm",
        "general_sequential_oddball_paradigm",
        "omission_oddball_paradigm",
        "paradigm_target_indices_from_model",
        "standard_visual_omission",
        # Suite 2 (tutorial grammar presets; canonical tutorial surface)
        "suite2_celltype_presets",
        "suite2_four_celltype_config",
        "suite2_net1_config",
        "suite2_run_bundle",
        "suite2_simulation",
        "suite2_single_neuron_config",
        "suite2_tune_noise_agsdr_adam",
        "suite2_v1_v4_config",
        # Evidence / I/O
        "asset_hashes",
        "config_hash",
        "export_report",
        "export_tutorial_artifacts",
        "json_safe",
        "manifest",
        "probe_report",
        "save_figure",
        "save_figures",
        "save_json",
        "save_receipt",
        "sha256_file",
        "sha256_text",
        "validation_report",
        # Tutorial / analysis helpers on critical paths
        "kappa_synchrony",
        "activity_regime",
        "activity_regimes",
        "wang_buzsaki_kappa",
        "select_neurons",
        "spectrolaminar_motif_score",
        # Validation (runtime contract checks)
        "validate_runtime_config",
        "validate_neuronal_tensor",
        "validate_model",
        # Lazy / optional graphics (discoverable, optional dep)
        "plot_raster",
        "plot_spectrolaminar_suite",
        "vis",
    }
)

_ADVANCED: Final[frozenset[str]] = frozenset(
    {
        # TFNE specification-language compiler. The module is the advanced
        # symbol: its own names (parse, resolve, realize, ...) are generic and
        # stay inside it rather than being hoisted to the root namespace.
        "tfne",
        # Low-level emitter kernels and wiring primitives
        "EdgeList",
        "EIGNetwork",
        "IzhikevichParams",
        "ReceptorSpec",
        "SynapseLayer",
        "SynapseSpec",
        "SynapseState",
        "izhikevich_params_from_labels",
        "make_edge_list_from_dense",
        "make_eig_network",
        "simulate_edge_recurrent_izhikevich",
        "simulate_eig_izhikevich",
        "simulate_receptor_exponential_izhikevich",
        "standard_receptor_specs",
        "standard_receptor_tau_table",
        "synaptic_current_tensor",
        "synaptic_tau_from_mechanism",
        "synaptic_tensor_report",
        # AdEx conductance kernel (jaxfne/emitters_adex.py; Hamm 2026-10-12)
        "ADEX_CELL_TYPE_DEFAULTS",
        "AdExParams",
        "adex_step",
        "make_adex_params",
        "simulate_adex",
        # Bridges / optional interop
        "BridgeSpec",
        "JaxFemFieldBridge",
        "JaxleyBridge",
        "JaxleyEmitterBridge",
        "JaxleyTraceSpec",
        "hh_jaxley_reference_trace",
        "hh_numpy_reference_trace",
        "jaxley_to_signals",
        "jaxley_trace_to_signals",
        "require_jax_fem",
        "require_jaxley",
        # Solvers / integrators
        "DiffraxSolver",
        "EulerSolver",
        "SolverConfig",
        "euler_scan",
        "euler_step",
        "solve_ode",
        # Spectral analysis kernels
        "bandpower_jax",
        "spectrolaminar_psd_jax",
        "spectrolaminar_readout_kernel_jax",
        "spectrolaminar_similarity_candidates_jax",
        "spectrolaminar_similarity_candidates_seeds_jax",
        "spectrolaminar_similarity_kernel_jax",
        # STDP / streaming plasticity
        "STDPPlasticityConfig",
        "STDPState",
        "plot_stdp_adaptation_suite",
        "run_stdp_stream",
        "summarize_stdp_adaptation",
        "update_stdp_weights_jax",
        # Registrable HDP rules (generic extension surface; configured via
        # hdp_params["hdp_rule"], not a mechanism-specific branch)
        "HDPRuleContext",
        "HDPRuleDescriptor",
        "HDPRuleUpdate",
        "QuantityKind",
        "register_hdp_rule",
        # Named registered rules: the module is the symbol (as with tfne
        # above), so rule math stays namespaced instead of hoisted to root.
        "istdp_vogels2011",
        # Spike-train reader clamp: explicit per-neuron forced-spike input
        # realized only by the registered-rule kernel (via Model.simulate);
        # root-reachable, outside __all__ like the other engine utilities.
        "SpikeTrainInput",
        # Frozen trained-W0 provenance (T-25: root attrs, not __all__)
        "W0Provenance",
        "with_trained_weights",
        # Dev / QA utilities
        "compilation_registry",
        "compile_connection_rules_jax",
        "compute_conservation_proxy_diagnostics",
        "configuration_diff",
        "is_valid_signal",
        "make_ei_cloud_network",
        "model_diff",
        "merge_runtime_configs",
        "runtime_config_diff",
        "tensor_summary",
        "triangular_drive",
        # Long-horizon H-space diagnostics (R5 H-space assay): the boundedness /
        # stability twin assay for scenario scripts, root-reachable but
        # outside __all__ like the other engine utilities above.
        "boundedness_report",
        "stability_report",
        # Opt-in persistent JAX compilation cache (off unless called).
        "enable_compilation_cache",
    }
)

_COMPATIBILITY: Final[frozenset[str]] = frozenset(
    {
        "AGSDR",
        "AGSDRState",
        "Config",
        "GSDRState",
        "GSGDState",
        "Net",
        "SDRState",
        "agsdr_transform",
        "construct_neuronal_tensor",
        "gsdr_transform",
        "load_neuronal_tensor",
        "sdr_transform",
        "step_gsgd_transform",
    }
)

_EXPERIMENTAL_INTERNAL: Final[frozenset[str]] = frozenset(
    {
        "BackupState",
        "BehaviorGate",
        "HierarchicalOddballParadigm",
        "Manifest",
        "SanityDeltaConfig",
        "SanityDeltaModel",
        "SurrogateConfig",
        "surrogate_config",
        "TaskEpisode",
        "get_sharding_context",
        "make_candidate_sharding",
        "make_population_mesh",
        "make_replicated_sharding",
    }
)

_ALL_CLASSIFIED: Final[frozenset[str]] = (
    _CANONICAL | _ADVANCED | _COMPATIBILITY | _EXPERIMENTAL_INTERNAL
)

PUBLIC_EXPORTS: Final[tuple[str, ...]] = tuple(sorted(_CANONICAL | _COMPATIBILITY))

ADVANCED_NAMESPACE: Final[dict[str, str]] = {
    "tfne": "jaxfne.tfne",
    "simulate_edge_recurrent_izhikevich": "jaxfne.emitters",
    "simulate_eig_izhikevich": "jaxfne.emitters",
    "simulate_receptor_exponential_izhikevich": "jaxfne.emitters",
    "EdgeList": "jaxfne.emitters",
    "EIGNetwork": "jaxfne.emitters",
    "IzhikevichParams": "jaxfne.emitters",
    "ADEX_CELL_TYPE_DEFAULTS": "jaxfne.emitters",
    "AdExParams": "jaxfne.emitters",
    "adex_step": "jaxfne.emitters",
    "make_adex_params": "jaxfne.emitters",
    "simulate_adex": "jaxfne.emitters",
    "BridgeSpec": "jaxfne.bridges",
    "JaxleyEmitterBridge": "jaxfne.bridges",
    "STDPPlasticityConfig": "jaxfne.plasticity",
    "update_stdp_weights_jax": "jaxfne.plasticity",
    "register_hdp_rule": "jaxfne.hdp_rule",
    "istdp_vogels2011": "jaxfne.istdp_vogels2011",
    "HDPRuleDescriptor": "jaxfne.hdp_rule",
    "HDPRuleUpdate": "jaxfne.hdp_rule",
    "HDPRuleContext": "jaxfne.hdp_rule",
    "QuantityKind": "jaxfne.hdp_rule",
    "W0Provenance": "jaxfne.neuronal_tensor",
    "with_trained_weights": "jaxfne.neuronal_tensor",
    "spectrolaminar_psd_jax": "jaxfne.analysis.spectral",
    "get_sharding_context": "jaxfne.sharding_utils",
    "boundedness_report": "jaxfne._long_diagnostics",
    "stability_report": "jaxfne._long_diagnostics",
    "XSource": "jaxfne.inputs",
    "SpikeTrainInput": "jaxfne._signals",
    "enable_compilation_cache": "jaxfne.compilation_cache",
    "SanityDeltaConfig": "jaxfne.sanity_delta",
    "SurrogateConfig": "jaxfne._runtime_config",
    "surrogate_config": "jaxfne._runtime_config",
}


def symbol_tier(name: str) -> Tier | None:
    if name in _CANONICAL:
        return "CANONICAL"
    if name in _ADVANCED:
        return "ADVANCED"
    if name in _COMPATIBILITY:
        return "COMPATIBILITY"
    if name in _EXPERIMENTAL_INTERNAL:
        return "EXPERIMENTAL_INTERNAL"
    return None


def validate_hdp_params_semantics(
    hdp_params: dict[str, Any],
    *,
    strict: bool = False,
) -> list[str]:
    """Validate ``hdp_params`` semantic grouping and public RBS (``h_state_*``) contracts."""
    issues: list[str] = []
    if not isinstance(hdp_params, dict):
        # 0.5.3 item 7b: non-dict input fails closed in BOTH modes. A silent
        # pass here would let malformed plasticity params reach item-5
        # controls appearing valid.
        msg = "hdp_params must be a dict (compatibility transport for RBS/h_state groups)"
        if strict:
            raise ValueError(f"validate_hdp_params_semantics: {msg}")
        return [msg]

    def _is_hashable(value: Any) -> bool:
        try:
            hash(value)
            return True
        except TypeError:
            return False

    unknown = set(hdp_params) - KNOWN_HDP_PARAM_KEYS
    if unknown:
        issues.append(
            f"hdp_params contains unrecognized keys (not in semantic groups): {sorted(unknown, key=str)}"
        )

    rule = hdp_params.get("hdp_rule")
    rule_hashable = _is_hashable(rule)
    if rule_hashable and rule in INTERNAL_HDP_RULE_IDS:
        issues.append(
            f"hdp_rule={rule!r} is an internal dispatch identifier; "
            "public population-H semantics should use "
            "h_state_locality='population' with theta-adaptation coefficients"
        )

    locality = hdp_params.get("h_state_locality")
    locality_hashable = _is_hashable(locality)
    if locality is not None and (not locality_hashable or locality not in PUBLIC_H_STATE_LOCALITIES):
        issues.append(
            f"h_state_locality must be one of {sorted(PUBLIC_H_STATE_LOCALITIES)}; got {locality!r}"
        )

    if locality_hashable and locality == "population":
        missing_theta = sorted(
            k for k in ("controller_B", "m_ei_edge_mask") if hdp_params.get(k) is None
        )
        if missing_theta:
            issues.append(
                f"population h_state_locality requires theta-adaptation keys: {missing_theta}"
            )

    node_rules = {"signed_linear", "signed_quadratic", "hebbian_product"}
    if locality_hashable and locality in (None, "node") and rule is not None:
        if not rule_hashable:
            issues.append(
                f"node hdp_rule must be one of {sorted(node_rules)} or a "
                f"registered rule; got {rule!r}"
            )
        elif rule not in node_rules and rule not in INTERNAL_HDP_RULE_IDS:
            # 0.5.3 item 7b: registered public rules are valid node-locality
            # rules; only refuse names neither builtin, nor registered, nor
            # internal-dispatch (lazy import: hdp_rule pulls in emitters).
            from .hdp_rule import is_registered_hdp_rule

            if not is_registered_hdp_rule(rule):
                issues.append(
                    f"node hdp_rule must be one of {sorted(node_rules)} or a "
                    f"registered rule; got {rule!r}"
                )

    if strict and issues:
        raise ValueError(f"validate_hdp_params_semantics: {issues[0]}")
    return issues


def classify_hdp_params(hdp_params: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Partition ``hdp_params`` into semantic groups for receipts/manifests."""
    grouped: dict[str, dict[str, Any]] = {k: {} for k in HDP_PARAM_GROUPS}
    grouped["unclassified"] = {}
    for key, value in hdp_params.items():
        placed = False
        for group_name, keys in HDP_PARAM_GROUPS.items():
            if key in keys:
                grouped[group_name][key] = value
                placed = True
                break
        if not placed:
            grouped["unclassified"][key] = value
    return grouped


def public_surface_summary() -> dict[str, Any]:
    """Machine-readable contract summary for 0.4.13 receipts."""
    return {
        "schema": "jaxfne.public_surface_contract.v0.4.13-pass1",
        "version": PUBLIC_SURFACE_VERSION,
        "counts": {
            "canonical": len(_CANONICAL),
            "advanced": len(_ADVANCED),
            "compatibility": len(_COMPATIBILITY),
            "experimental_internal": len(_EXPERIMENTAL_INTERNAL),
            "public_exports": len(PUBLIC_EXPORTS),
            "baseline_all": len(_ALL_CLASSIFIED),
        },
        "public_exports": list(PUBLIC_EXPORTS),
        "compatibility_deprecations": dict(COMPATIBILITY_DEPRECATIONS),
        "hdp_param_groups": {k: sorted(v) for k, v in HDP_PARAM_GROUPS.items()},
        "internal_hdp_rule_ids": sorted(INTERNAL_HDP_RULE_IDS),
        "public_h_state_localities": sorted(PUBLIC_H_STATE_LOCALITIES),
    }


def _symbol_signature_and_doc(obj: Any) -> tuple[str, str]:
    """Return compact ``(signature, first_doc_line)`` for a live object."""
    import inspect

    sig = ""
    if callable(obj):
        try:
            sig = str(inspect.signature(obj))
        except (TypeError, ValueError):
            sig = "(...)"
    doc = inspect.getdoc(obj) or ""
    first_line = doc.splitlines()[0].strip() if doc else ""
    return sig, first_line


_REQUIRED_ADVANCED_SUBMODULES: tuple[str, ...] = (
    "jaxfne.multiscale",
    "jaxfne.fields",
    "jaxfne.analysis",
    "jaxfne.tutorial_utils",
)
_OPTIONAL_ADVANCED_SUBMODULES: tuple[tuple[str, str], ...] = (
    ("jaxfne.vis.tutorial_panels", "viz"),
)
_OPTIONAL_ROOT_EXPORTS: dict[str, str] = {
    "vis": "viz",
    "visualize": "viz",
    "plot_raster": "viz",
    "plot_stdp_adaptation_suite": "viz",
    "plot_spectrolaminar_suite": "viz",
}
_CURATED_SUBMODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    "jaxfne.tutorial_utils": (
        "ConfigSummary",
        "CellTypePreset",
        "LaminarColumnConfig",
        "make_laminar_column_config",
        "build_laminar_column",
        "build_laminar_connections",
        "select_cells",
        "select_neurons",
        "make_stimulus",
        "simulate_laminar_trials",
        "spectrolaminar_from_trials",
        "spectrolaminar_motif_score",
        "summarize_spectrolaminar_similarity",
        "population_rate_hz",
        "kappa_synchrony",
        "hann_absolute_psd",
        "log_log_power_law_exponent",
        "absolute_band_power",
    ),
    "jaxfne.vis.tutorial_panels": (
        "spectrolaminar_suite_3panel",
        "activity_trace_suite",
        "visualize_laminar_column_3d",
    ),
}
_EXCLUDED_ADVANCED_SYMBOLS: frozenset[str] = frozenset(
    {
        "LegacyMultiAreaSpectrolaminarObjective",
        "teaching_control_spectrolaminar_resonance_source",
    }
)


def _is_jaxfne_owned(obj: Any) -> bool:
    """Return True only if ``obj`` is defined in ``jaxfne`` or ``jaxfne.*``."""
    import functools
    import types

    if isinstance(obj, types.ModuleType):
        name = getattr(obj, "__name__", "")
        return name == "jaxfne" or name.startswith("jaxfne.")
    target = obj.func if isinstance(obj, functools.partial) else obj
    mod = getattr(target, "__module__", None)
    return isinstance(mod, str) and (mod == "jaxfne" or mod.startswith("jaxfne."))


def capability_catalog_diagnostics(*, include_advanced: bool = True) -> dict[str, Any]:
    """Build the live capability catalog plus explicit optional-extra availability diagnostics.

    Required core submodules and core root exports fail loudly on import or
    runtime error; declared optional-extra root exports and submodules catch
    ``ImportError`` only and record explicit availability diagnostics in
    ``unavailable_optional_exports``, ``skipped_optional_modules``, and
    ``availability``.
    """
    import importlib
    import jaxfne as jtfne

    entries: list[dict[str, Any]] = []
    skipped_optional: list[dict[str, str]] = []
    unavailable_optional_exports: list[dict[str, str]] = []
    tiers: list[tuple[str, tuple[str, ...]]] = [
        ("CANONICAL", tuple(sorted(_CANONICAL))),
        ("COMPATIBILITY", tuple(sorted(_COMPATIBILITY))),
    ]
    if include_advanced:
        tiers.append(("ADVANCED", tuple(sorted(_ADVANCED))))

    seen: set[str] = set()
    for tier_name, names in tiers:
        for name in names:
            seen.add(name)
            optional_extra = _OPTIONAL_ROOT_EXPORTS.get(name)
            if optional_extra is not None:
                try:
                    obj = getattr(jtfne, name, None)
                except ImportError as exc:
                    unavailable_optional_exports.append(
                        {
                            "name": name,
                            "tier": tier_name,
                            "extra": optional_extra,
                            "error": str(exc),
                        }
                    )
                    entries.append(
                        {
                            "name": name,
                            "tier": tier_name,
                            "root_export": name in PUBLIC_EXPORTS,
                            "module": "jaxfne.vis",
                            "kind": "optional_export",
                            "signature": "",
                            "summary": f"Requires optional extra [{optional_extra}]: {exc}",
                            "available": False,
                            "optional_extra": optional_extra,
                            "unavailable_reason": str(exc),
                        }
                    )
                    continue
            else:
                obj = getattr(jtfne, name, None)
                if obj is None and name in ADVANCED_NAMESPACE:
                    obj = getattr(importlib.import_module(ADVANCED_NAMESPACE[name]), name, None)
            # Non-callable data exports (e.g. dict ADEX_CELL_TYPE_DEFAULTS) have no __module__ and intentionally leave module == "".
            module_name = getattr(obj, "__module__", "") if obj is not None else ""
            sig, summary = _symbol_signature_and_doc(obj)
            entries.append(
                {
                    "name": name,
                    "tier": tier_name,
                    "root_export": name in PUBLIC_EXPORTS,
                    "module": module_name,
                    "kind": "type" if isinstance(obj, type) else ("callable" if callable(obj) else "value"),
                    "signature": sig,
                    "summary": summary,
                    "available": obj is not None,
                    "optional_extra": optional_extra,
                }
            )
    if include_advanced:
        loaded_submods: list[tuple[str, Any, str | None]] = []
        for submod_name in _REQUIRED_ADVANCED_SUBMODULES:
            loaded_submods.append((submod_name, importlib.import_module(submod_name), None))
        for submod_name, extra_name in _OPTIONAL_ADVANCED_SUBMODULES:
            try:
                loaded_submods.append((submod_name, importlib.import_module(submod_name), extra_name))
            except ImportError as exc:
                skipped_optional.append(
                    {"module": submod_name, "extra": extra_name, "error": str(exc)}
                )
                for name in sorted(_CURATED_SUBMODULE_EXPORTS.get(submod_name, ())):
                    if name.startswith("_") or name in _EXCLUDED_ADVANCED_SYMBOLS or name in _EXPERIMENTAL_INTERNAL or name in seen:
                        continue
                    seen.add(name)
                    unavailable_optional_exports.append(
                        {
                            "name": name,
                            "tier": "ADVANCED",
                            "extra": extra_name,
                            "error": str(exc),
                        }
                    )
                    entries.append(
                        {
                            "name": name,
                            "tier": "ADVANCED",
                            "root_export": False,
                            "module": submod_name,
                            "kind": "optional_export",
                            "signature": "",
                            "summary": f"Requires optional extra [{extra_name}]: {exc}",
                            "available": False,
                            "optional_extra": extra_name,
                            "unavailable_reason": str(exc),
                        }
                    )

        for submod_name, submod, extra_name in loaded_submods:
            sub_names = _CURATED_SUBMODULE_EXPORTS.get(submod_name)
            if sub_names is None:
                sub_names = getattr(submod, "__all__", ())
            for name in sorted(sub_names):
                if name.startswith("_") or name in _EXCLUDED_ADVANCED_SYMBOLS or name in _EXPERIMENTAL_INTERNAL or name in seen:
                    continue
                obj = getattr(submod, name, None)
                if obj is None or not _is_jaxfne_owned(obj):
                    continue
                sig, summary = _symbol_signature_and_doc(obj)
                if summary.startswith("DEPRECATED:"):
                    continue
                seen.add(name)
                entries.append(
                    {
                        "name": name,
                        "tier": "ADVANCED",
                        "root_export": False,
                        "module": submod_name,
                        "kind": "type" if isinstance(obj, type) else ("callable" if callable(obj) else "value"),
                        "signature": sig,
                        "summary": summary,
                        "available": True,
                        "optional_extra": extra_name,
                    }
                )
    available_count = sum(1 for e in entries if e["available"])
    unavailable_count = len(entries) - available_count
    viz_available = not unavailable_optional_exports and not any(
        m["extra"] == "viz" for m in skipped_optional
    )
    return {
        "entries": entries,
        "skipped_optional_modules": skipped_optional,
        "unavailable_optional_exports": unavailable_optional_exports,
        "availability": {
            "base_ready": True,
            "viz_available": viz_available,
            "available_count": available_count,
            "unavailable_count": unavailable_count,
        },
    }


def capability_catalog(*, include_advanced: bool = True) -> list[dict[str, Any]]:
    """Build a reproducible capability catalog directly from the live package.

    Derives every entry from ``PUBLIC_EXPORTS``, ``_CANONICAL``,
    ``_COMPATIBILITY``, and ``_ADVANCED`` plus live signatures and docstrings,
    so consumer agents can discover native JaxFNE operations from an installed
    wheel without any gitignored or repository-only catalog file.
    """
    return capability_catalog_diagnostics(include_advanced=include_advanced)["entries"]


def discover_capabilities(
    query: str | None = None,
    *,
    tier: Tier | None = None,
    include_advanced: bool = True,
) -> list[dict[str, Any]]:
    """Filter the live capability catalog by case-insensitive keyword and/or tier."""
    rows = capability_catalog(include_advanced=include_advanced)
    if tier is not None:
        rows = [r for r in rows if r["tier"] == tier]
    if query:
        q = query.strip().lower()
        rows = [
            r
            for r in rows
            if q in r["name"].lower() or q in r["module"].lower() or q in r["summary"].lower()
        ]
    return rows


def render_capability_catalog_markdown(*, include_advanced: bool = False) -> str:
    """Render a compact markdown capability table from ``capability_catalog()``."""
    lines = [
        "# JaxFNE Capability Catalog (Generated from `jaxfne.public_surface`)",
        "",
        "| Symbol | Tier | Module | Summary |",
        "|---|---|---|---|",
    ]
    for row in capability_catalog(include_advanced=include_advanced):
        summary = row["summary"].replace("|", "\\|")
        mod = row["module"] or "jaxfne"
        lines.append(f"| `{row['name']}` | {row['tier']} | `{mod}` | {summary} |")
    return "\n".join(lines) + "\n"


def _bundled_skills_root() -> "tuple[Any, tuple[str, ...]] | None":
    """The folder holding the bundled skills and their names, or None when there is none.

    An installed wheel carries ``jaxfne/_skills``. A source checkout reads
    ``artifacts/control/skills`` but keeps only the folders that ``pyproject.toml`` copies
    into the wheel (``[tool.hatch.build.targets.wheel.force-include]``), so both list the same skills.
    """
    import tomllib
    from pathlib import Path

    here = Path(__file__).resolve()
    pkg_skills = here.parent / "_skills"
    if pkg_skills.is_dir():
        return pkg_skills, tuple(sorted(p.name for p in pkg_skills.iterdir() if (p / "SKILL.md").is_file()))
    repo_skills = here.parents[1] / "artifacts" / "control" / "skills"
    if not repo_skills.is_dir():
        return None
    names = [p.name for p in repo_skills.iterdir() if (p / "SKILL.md").is_file()]
    pyproject = here.parents[1] / "pyproject.toml"
    if pyproject.is_file():
        config = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        wheel = config.get("tool", {}).get("hatch", {}).get("build", {}).get("targets", {}).get("wheel", {})
        bundled = {
            Path(dest).name
            for dest in wheel.get("force-include", {}).values()
            if str(dest).startswith("jaxfne/_skills/")
        }
        names = [n for n in names if n in bundled]
    return repo_skills, tuple(sorted(names))


def list_bundled_skills() -> tuple[str, ...]:
    """Return sorted names of the consumer skills bundled in the wheel.

    A source checkout lists the same skills, read from ``artifacts/control/skills``.
    """
    found = _bundled_skills_root()
    return () if found is None else found[1]


def read_bundled_skill(name: str) -> str:
    """Read the markdown text of a bundled consumer skill by directory name."""
    if not isinstance(name, str) or not name or "/" in name or "\\" in name or ".." in name:
        raise ValueError(f"Invalid skill name: {name!r}")
    found = _bundled_skills_root()
    if found is not None and name in found[1]:
        return (found[0] / name / "SKILL.md").read_text(encoding="utf-8")
    raise FileNotFoundError(f"Bundled skill {name!r} not found; available: {list_bundled_skills()}")
