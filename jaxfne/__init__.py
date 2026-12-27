"""jaxfne: JAX Field Neural Equations.

A compact source-to-field neurophysiology engine for Tensor-Field Neural
Equations (TFNE).  Public API is object-oriented; numerical kernels are JAX-first.
"""

from .core import (
    AxisSpec,
    BasisSpec,
    Configuration,
    Config,
    ContinuationState,
    EdgeParameterSpec,
    edge_parameter,
    MatrixParameterSpec,
    matrix_parameter,
    DatasetSpec,
    LaminarPopulation,
    LaminarSourceGeometry,
    Model,
    NodeIdentity,
    SelectorSpec,
    Objective,
    Paradigm,
    ParadigmCondition,
    ParadigmEvent,
    Probe,
    ObjectiveReport,
    ReadoutResult,
    ReadoutSpec,
    RunReceipt,
    RuntimeConfig,
    Signal,
    Signals,
    Simulation,
    StimulusSchedule,
    SurrogateConfig,
    TrialBatch,
    TrialBatchResult,
    TrialResult,
    TrialSpec,
    TuneResult,
    configuration,
    connect,
    construct,
    compute_fields,
    migrate_schema,
    dataset_spec,
    enable_x64,
    ensemble_edge_ownership,
    ensemble_member_seed,
    get_signal,
    evoked_l4_drive_paradigm,
    laminar_source_geometry,
    objective,
    omission_oddball_paradigm,
    coop_omission_oddball_paradigm,
    coop_omission_oddball_for_model,
    coop_omission_oddball_for_neuronal_tensor,
    paradigm_target_indices_from_model,
    general_sequential_oddball_paradigm,
    general_delayed_match_to_sample_paradigm,
    operator_status,
    rate_targets,
    runtime_report,
    _JAXFNE_VERSION,
    _KNOWN_READOUT_METRICS,
    readout_spec,
    run_receipt,
    provenance_receipt,
    run_trials,
    simulate,
    simulation,
    standard_visual_omission,
    suite2_celltype_presets,
    suite2_single_neuron_config,
    suite2_four_celltype_config,
    suite2_net1_config,
    suite2_v1_v4_config,
    suite2_simulation,
    suite2_tune_noise_agsdr_adam,
    suite2_run_bundle,
    stimulus_schedule,
    surrogate_config,
    trial_batch,
    with_emitter_parameters,
    default_basis_spec,
)

from . import paradigm
from . import emitters_hh
from . import tutorial_utils

# Per-NeuronType emitter declaration registry, ADVANCED tier: reachable as
# jaxfne.emitter_registry (module attribute only, not in __all__), mirroring
# the jaxfne.tfne pattern below.
from . import emitter_registry

# TFNE specification-language compiler, ADVANCED tier: reachable as
# jaxfne.tfne so the documented entry point can actually get to it. Module
# level imports are stdlib plus numpy, so this costs nothing at import time;
# neuronal_tensor and connectivity are imported inside its functions.
from . import tfne
# Destexhe 2009 aeIF cell types for the AdEx route (ADVANCED tier, same
# pattern: the module is the symbol, reached as jaxfne.adex_destexhe).
from . import adex_destexhe
# Vogels 2011 inhibitory STDP rule for the AdEx registered-HDP kernel
# (ADVANCED tier, same pattern: the module is the symbol, reached as
# jaxfne.istdp_vogels2011; importing it registers the rule).
from . import istdp_vogels2011
# Distance-weighted lateral voltage coupling (registry name ``ephaptic_field``) for the
# Izhikevich and LIF registered-HDP
# kernels (ADVANCED tier, same pattern; importing it registers the rule).
from . import hdp_rules_ephaptic
# Chen et al. (2023) macaque cortical composition & 6-layer presets (ADVANCED tier,
# reachable as jaxfne.anatomy_chen2023 without widening __all__).
from . import anatomy_chen2023
from . import multiscale
from . import hdp_rules_pkpd
from . import hdp_rules_multiscale
from . import export as _export_module
from .jdna import (
    PseudoGenome,
    develop,
    load_pseudogenome,
    load_canonical_pseudogenome,
    list_canonical_pseudogenomes,
)
from .tutorial_utils import (
    select_neurons,
    kappa_synchrony,
    rate_synchrony_targets,
    # Etude No. 1 laminar column helpers.
    # The tutorial scaffold builder lives at jtfne.tutorial_utils.build_laminar_column
    # and is also exposed at root as the unambiguous alias build_tutorial_laminar_column
    # (defined below). Root-level build_laminar_column remains the established
    # builders.build_laminar_column API.
    LaminarColumnConfig,
    CellTypePreset,
    make_cell_dist,
    make_cell_type_catalog,
    cell_catalog_frame,
    make_laminar_column_config,
    config_summary_frame,
    make_izhikevich_control_panel,
    collect_izhikevich_control,
    make_stimulus,
    build_laminar_connections,
    select_cells,
    simulate_laminar_trials,
    spectrolaminar_from_trials,
    spectrolaminar_motif_score,
    summarize_spectrolaminar_similarity,
)
from .export import (
    save_figure,
    save_figures,
    export_report,
    export_tutorial_artifacts,
)

# Unambiguous root-level alias for the tutorial scaffold builder. Root-level
# build_laminar_column (from builders, imported below) is the established API;
# this alias avoids confusion for tutorial users.
build_tutorial_laminar_column = tutorial_utils.build_laminar_column

from .bridges import (
    BridgeSpec,
    JaxleyEmitterBridge,
    JaxleyTraceSpec,
    jaxley_trace_to_signals,
    jaxley_to_signals,
    require_jaxley,
    JaxleyBridge,
    hh_numpy_reference_trace,
    hh_jaxley_reference_trace,
    JaxFemFieldBridge,
    require_jax_fem,
)
from . import analysis

# T-23 activity-regime classifier (Hamm 2026-10-14): canonical root surface.
from .analysis.metrics import (
    activity_regime,
    activity_regimes,
    wang_buzsaki_kappa,
)

# `vis` (and its plot_* convenience re-exports) is NOT imported here -- it
# pulls in the full jaxfne.vis.plotly tree (matplotlib/plotly). Importing it
# eagerly would mean `import jaxfne.core` alone loads graphics libraries,
# which test_v0321_migration_boundaries.py::test_simulation_engine_has_zero_graphics_overhead
# enforces against. It is resolved lazily on first attribute access via
# _RuntimeModuleWrapper.__getattr__ below instead.
from .emitters import (
    EdgeList,
    EIGNetwork,
    IzhikevichParams,
    ReceptorSpec,
    SynapseSpec,
    make_edge_list_from_dense,
    make_eig_network,
    izhikevich_params_from_labels,
    simulate_edge_recurrent_izhikevich,
    simulate_eig_izhikevich,
    simulate_receptor_exponential_izhikevich,
    standard_receptor_specs,
    standard_receptor_tau_table,
    synaptic_tau_from_mechanism,
    synaptic_current_tensor,
    synaptic_tensor_report,
    Emitter,
    IzhikevichEmitter,
    SynapseState,
    SynapseLayer,
)
from .hdp_network import DEFAULT_HDP
from .presets import (
    CELL_TYPE_PRESETS,
    DEFAULT_SPIKE_IMPULSE_GAIN,
    RECEPTOR_KINETICS,
)
from .builders import (
    default_cortical_column_config,
    default_complete_configuration,
    laminar_cortex_config,
    build_laminar_column,
    build_multi_area_columns,
    CANONICAL_LAYER_CELL_TYPE_FRACTIONS,
    CANONICAL_LAYER_CELL_TYPE_FRACTIONS_5L,
    CANONICAL_Z_BANDS,
    CANONICAL_Z_BANDS_5L,
    CANONICAL_LAYERS_6L,
    FLAT_CELL_TYPE_FRACTIONS,
    DEFAULT_LAYERS,
    connect_columns,
    sparse_intercolumn_connectivity,
    all_to_all_intercolumn_connectivity,
    layer_celltype_count_table,
    column_density_table,
    configuration_table,
    validate_configuration,
)
from .connectivity import (
    compile_connection_rules,
    ConnectionCompileResult,
    compile_connection_rules_jax,
)
from .fields import (
    FieldOutput,
    compute_conservation_proxy_diagnostics,
    construct_source_tensor,
    eeg_proxy_transform,
    emm_proxy_transform,
    meg_proxy_transform,
    project_laminar_sources,
    project_sources_to_laminar_field,
    probe_laminar_modes,
    validate_projection_invariants,
    validate_source_field_status,
    LinearReadout,
    cable_filter_tau,
    cable_filter_sources,
    cable_filter_report,
    csd_tensor,
)
from .io import (
    config_hash,
    json_safe,
    manifest,
    save_json,
    save_receipt,
    sha256_file,
    sha256_text,
    validation_report,
    probe_report,
    asset_hashes,
)
from .neuronal_tensor import (
    NeuronalTensor,
    BackgroundNoise,
    Area,
    AreaConnection,
    Layer,
    InterConnection,
    NeuronType,
    Geometry3D,
    Pose3D,
    StaticParams,
    PlasticParams,
    save_neuronal_tensor,
    load_neuronal_tensor,
    load,
    RuntimeConfiguration,
    default_relative_size,
    neuronal_tensor_to_configuration,
    merge_neuronal_tensors,
    construct_neuronal_tensor,
    configs_dir,
    list_canonical_neuronal_tensors,
    load_canonical_neuronal_tensor,
    NEURONAL_TENSOR_SCHEMA_VERSION,
    make_minimal_ei_tensor,
)
from .augment import (
    AugmentationRecord,
    AugmentationSpec,
    GeometryTransform,
    H0,
    PoseEdit,
    ProvenanceEntry,
    RangeEdit,
    ScaleN,
    ThetaC,
    ThetaX,
    W0,
    augment,
    clone_tensor,
)
from ._pipeline import (
    DynamicState,
    dynamic_state_from_model,
    checkpoint_state,
    restore_state,
    compile_step_fn,
    scan_network,
    run_continuation,
)
from .util import (
    validate_runtime_config,
    runtime_config_diff,
    merge_runtime_configs,
    validate_neuronal_tensor,
    tensor_summary,
    validate_model,
    model_diff,
    configuration_diff,
    canonical_compact_summary,
    format_canonical_text_bundle,
)
from .optim import (
    AGSDR,
    AGSDROptimizerSpec,
    AGSDRState,
    GSDRState,
    GSGDState,
    OptimizerSpec,
    SDRState,
    agsdr,
    agsdr_transform,
    gsdr,
    gsdr_transform,
    gsgd,
    optax_adam,
    optax_adamw,
    optax_sgd,
    random_search,
    require_optax,
    sdr_transform,
    step_gsgd_transform,
)

# Lane 8 named parameter handles (ADVANCED tier: root attrs, not __all__).
from ._param_handles import (
    get_parameter,
    is_differentiable_handle,
    is_handle_path,
    list_parameters,
    set_parameter,
)
from .optim.handles import tune_handles

# v0.3.18: sharding stubs; imported lazily so single-device users have no overhead.
from .sharding_utils import (
    get_sharding_context,
    make_candidate_sharding,
    make_population_mesh,
    make_replicated_sharding,
)

# v0.3.20: compilation registry
from .validation import compilation_registry, is_valid_signal

# v0.3.31: state integrators
from .solvers import (
    euler_step,
    euler_scan,
    SolverConfig,
    EulerSolver,
    DiffraxSolver,
    solve_ode,
)

# v0.3.32: Hierarchical global-local oddball API hardening
from .sanity_delta import (
    SanityDeltaConfig,
    SanityDeltaModel,
    HierarchicalOddballParadigm,
    BehaviorGate,
    BackupState,
    TaskEpisode,
    Manifest,
)
from . import sanity_runtime

# v0.3.34: STDP network plasticity API
from .plasticity import (
    STDPPlasticityConfig,
    STDPState,
    summarize_stdp_adaptation,
    update_stdp_weights_jax,
)

# Registrable HDP extension surface (ADVANCED tier: root attrs, not __all__)
from .hdp_rule import (
    HDPRuleContext,
    HDPRuleDescriptor,
    HDPRuleUpdate,
    QuantityKind,
    register_hdp_rule,
)
# T-25 frozen trained-W0 provenance (ADVANCED tier: root attrs, not __all__).
from .neuronal_tensor import (
    W0Provenance,
    with_trained_weights,
)
# Lane 7 (G3/G8): AdEx registered-HDP entry and model-aware field positions
# (ADVANCED tier: root attrs, not __all__).
from .emitters_adex import simulate_adex_hdp_registered
from .fields.proxy import project_model_sources
from .analysis.spectral import (
    spectrolaminar_psd_jax,
    bandpower_jax,
    spectrolaminar_readout_kernel_jax,
    spectrolaminar_similarity_kernel_jax,
    spectrolaminar_similarity_candidates_jax,
    spectrolaminar_similarity_candidates_seeds_jax,
)
from .geometry import make_ei_cloud_network
from .stimulus import triangular_drive
from .streaming import run_stdp_stream
# Long-horizon H-space diagnostics (ADVANCED tier: root attrs, not __all__).
# Pure-numpy module: no engine imports, so no cycle risk wherever placed.
from ._long_diagnostics import (
    boundedness_report,
    stability_report,
)
# T-24 frozen input sources (ADVANCED tier: root attrs, not __all__).
from .inputs import XSource
# Spike-train reader clamp (ADVANCED tier: root attr, not __all__).
from ._signals import SpikeTrainInput
# Opt-in persistent compilation cache (ADVANCED tier: root attr, not __all__).
from .compilation_cache import enable_compilation_cache

from .public_surface import PUBLIC_EXPORTS

__all__ = list(PUBLIC_EXPORTS)

__version__ = _JAXFNE_VERSION


import sys as _sys
from types import ModuleType as _ModuleType


class _RuntimeModuleWrapper(_ModuleType):
    """Custom module wrapper to handle jaxfne.runtime() function / module collision.

    Problem: Python doesn't allow having both a function called 'runtime' and a
    module called 'runtime' in the same package. When 'import jaxfne.runtime' is
    executed, it replaces jaxfne.runtime (the function) with jaxfne.runtime (the
    module), breaking code that calls jaxfne.runtime().

    Solution: Override __setattr__ to prevent Python from storing the jaxfne.runtime
    module in this module's __dict__. Override __getattr__ to return the function
    instead when runtime is accessed.
    """

    def __setattr__(self, name, value):
        """Prevent 'runtime' module from being stored in __dict__."""
        if name == "runtime" and isinstance(value, _ModuleType):
            # Python is trying to add the jaxfne.runtime module to __dict__.
            # We ignore this to prevent the collision.
            return
        # For all other attributes, use normal assignment
        super().__setattr__(name, value)

    def __getattr__(self, name):
        """Dynamically resolve attributes to handle the runtime name collision
        and to defer the graphics-heavy `vis` import until actually used."""
        if name == "runtime":
            # Return the runtime function from core, not the module
            from .core import runtime as _runtime_fn

            return _runtime_fn
        if name == "Net":
            import warnings

            warnings.warn(
                "Use Model instead; Net is a deprecated compatibility alias (retained; removal unscheduled).",
                DeprecationWarning,
                stacklevel=2,
            )
            from .core import Model as _Model

            return _Model
        if name in (
            "vis",
            "visualize",
            "plot_raster",
            "plot_stdp_adaptation_suite",
            "plot_spectrolaminar_suite",
        ):
            # importlib.import_module (not `from . import vis`) deliberately --
            # `from . import vis` triggers hasattr(self, "vis") internally,
            # which re-enters this __getattr__ and recurses infinitely since
            # "vis" isn't in __dict__ yet.
            import importlib

            if name == "visualize":
                _viz_mod = importlib.import_module(".vis.visualize", __name__)
                return _viz_mod.visualize
            _vis_mod = importlib.import_module(".vis", __name__)
            if name == "vis":
                return _vis_mod
            if name == "plot_spectrolaminar_suite":
                return _vis_mod.spectrolaminar_suite
            return getattr(_vis_mod, name)
        # Delegate to the original module's __dict__ for other attributes
        if name in self.__dict__:
            return self.__dict__[name]
        raise AttributeError(f"module {self.__name__!r} has no attribute {name!r}")


# Replace jaxfne module in sys.modules with the wrapper to handle attribute access
_current_module = _sys.modules[__name__]
_wrapper = _RuntimeModuleWrapper(__name__)
_wrapper.__dict__.update(_current_module.__dict__)
_wrapper.__file__ = __file__
_sys.modules[__name__] = _wrapper
