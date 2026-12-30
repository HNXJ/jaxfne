"""General-purpose multiscale foundations for jaxfne.

Provides four composable, model-agnostic building blocks:
1. Custom pure-JAX ion channels and population equations (:mod:`.mechanisms`)
2. Modular pharmacokinetic/pharmacodynamic operators (:mod:`.pkpd`)
3. Bidirectional multirate delayed coupling (:mod:`.coupling`)
4. Conserved physical-dipole and typed proxy-dipole field observation (:mod:`.observation`)
"""

from .coupling import CouplingEdge, SubsystemNode, hdp_rule_to_subsystem_node, simulate_coupled_system
from .mechanisms import (
    ChannelSpec,
    CustomPopulationSpec,
    ION_NERNST_RULE_NAME,
    IonPoolSpec,
    build_conductance_cell_step,
    nernst_potential_mV,
    register_ion_nernst_hdp_rule,
    simulate_voltage_clamp,
    step_ion_concentration,
    step_kinetic_synapse,
    step_neurotransmitter_pool,
)
from .observation import (
    combine_multiscale_eeg,
    conserved_dipole_sources,
    laminar_csd_from_dipole,
    onesided_psd_and_bandpower,
    population_dipole_from_psp,
)
from .pkpd import (
    CompartmentPKParams,
    allosteric_modulation,
    hill_occupancy,
    make_pkpd_node,
    step_compartment_pk,
    validate_pk_params,
)

__all__ = [
    "ChannelSpec",
    "CustomPopulationSpec",
    "build_conductance_cell_step",
    "step_kinetic_synapse",
    "IonPoolSpec",
    "nernst_potential_mV",
    "step_ion_concentration",
    "step_neurotransmitter_pool",
    "simulate_voltage_clamp",
    "ION_NERNST_RULE_NAME",
    "register_ion_nernst_hdp_rule",
    "CompartmentPKParams",
    "validate_pk_params",
    "step_compartment_pk",
    "hill_occupancy",
    "allosteric_modulation",
    "make_pkpd_node",
    "SubsystemNode",
    "CouplingEdge",
    "simulate_coupled_system",
    "hdp_rule_to_subsystem_node",
    "conserved_dipole_sources",
    "laminar_csd_from_dipole",
    "onesided_psd_and_bandpower",
    "population_dipole_from_psp",
    "combine_multiscale_eeg",
]
