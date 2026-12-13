"""Tests verifying public-API extensibility (custom channels, PK/PD, macro bridge) without internal imports."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.hstate_public_api_extensions import (  # noqa: E402
    demo_custom_channel_and_population,
    demo_hstate_pkpd_and_macro_bridge,
)


def test_public_api_hstate_extensions():
    res_ch = demo_custom_channel_and_population()
    assert res_ch["channel_registered"] == 1.0
    assert abs(res_ch["v_soma_mV"]) < 200.0
    assert res_ch["pop_feedback"] == 0.0  # first step outputs prior state s0=0 before update

    res_h = demo_hstate_pkpd_and_macro_bridge()
    assert abs(res_h["inh_w_base_nS"] - 3.0) < 1e-4
    assert res_h["inh_w_dosed_nS"] > res_h["inh_w_base_nS"] + 0.1
    assert res_h["macro_fb_max_dV_mV"] > 1e-3
