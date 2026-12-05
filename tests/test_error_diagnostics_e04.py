"""E04 diagnostic tests: refusal messages name field, received value, and fix guidance."""

from __future__ import annotations

import numpy as np
import pytest

from jaxfne._config import _counts_from_fractions
from jaxfne.emitters import GLIFEmitter, IzhikevichEmitter, LIFEmitter, edge_delay_steps_from_ms
from jaxfne.fields.proxy import construct_source_tensor
from jaxfne.objectives import compute_synchrony_metric
from jaxfne.optim.core import _resolve_optimizer
from jaxfne.solvers import SolverConfig, solve_ode


def test_e04_synchrony_and_solver_refusals_include_field_value_fix():
    spk = np.ones((120, 4), dtype=float)
    with pytest.raises(ValueError, match=r"Unknown synchrony method: method='bad'.*expected"):
        compute_synchrony_metric(spk, method="bad")

    with pytest.raises(ValueError, match=r"Unknown solver method: config\.method='bad'.*expected"):
        solve_ode(SolverConfig(method="bad"), lambda y, t: -y, np.zeros(2), 0.0, 1.0)


def test_e04_emitter_and_delay_refusals_include_field_value_fix():
    with pytest.raises(ValueError, match=r"IzhikevichEmitter\(n=0\).*>= 1"):
        IzhikevichEmitter(n=0)

    with pytest.raises(ValueError, match=r"edge delay_ms must be >= 0.*got min=-1\.0"):
        edge_delay_steps_from_ms(-1.0, 0.1)

    with pytest.raises(NotImplementedError, match=r"RuntimeConfiguration\(emitter='lif'\)"):
        GLIFEmitter()

    with pytest.raises(NotImplementedError, match=r"RuntimeConfiguration\(emitter='lif'\)"):
        LIFEmitter()


def test_e04_config_fractions_and_source_proxy_refusals():
    with pytest.raises(ValueError, match=r"network\(n=-1\).*>= 0"):
        _counts_from_fractions(-1, {"E": 1.0})

    with pytest.raises(ValueError, match=r"network\(cell_types=\{\}\).*must not be empty"):
        _counts_from_fractions(10, {})

    with pytest.raises(ValueError, match=r"network\(cell_types=\{'E': -0\.5\}\).*non-negative"):
        _counts_from_fractions(10, {"E": -0.5})

    with pytest.raises(ValueError, match=r"network\(cell_types=\{'E': 0\.0\}\).*positive total mass"):
        _counts_from_fractions(10, {"E": 0.0})

    with pytest.raises(ValueError, match=r"total_membrane_current=None.*pass a non-None array"):
        construct_source_tensor(mode="total_membrane_current_proxy")

    with pytest.raises(ValueError, match=r"spike_proxy=None.*pass a non-None array"):
        construct_source_tensor(mode="spike_proxy")


def test_e04_unknown_optimizer_refusal():
    with pytest.raises(ValueError, match=r"Unknown optimizer='not_a_real_optimizer'.*expected one of"):
        _resolve_optimizer("not_a_real_optimizer")
