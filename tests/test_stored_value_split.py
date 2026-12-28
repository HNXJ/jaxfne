"""Tests for the stored-value split policy and planted-error negative controls.

Verifies the HN (2026-12-25) ruling: exact checks run on the recording target
(Linux x86_64 FMA CPU, jax < 0.12), while non-recording targets keep exact
spikes/counts/shapes/topology and a measured rounding bound that rejects small
planted errors (wrong counts, small parameter drift, sign flips).
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

from _shared_fixtures import load_score
from _stored_value_policy import is_recording_target
import test_canary_chains as canary
import test_consolidation_emitters as emitters
import test_neuronal_tensor_lane6b as lane6b
import test_score_field_invariant_checks as field_scores


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        (dict(system="Linux", machine="x86_64", backend="cpu", jax_version="0.10.2", xla_flags=""), True),
        (
            dict(
                system="Linux", machine="x86_64", backend="cpu",
                jax_version="0.11.5", xla_flags="--xla_cpu_max_isa=AVX2",
            ),
            True,
        ),
        (
            dict(
                system="Linux", machine="x86_64", backend="cpu",
                jax_version="0.10.2", xla_flags="--xla_cpu_max_isa=AVX",
            ),
            False,
        ),
        (
            dict(
                system="Linux", machine="x86_64", backend="cpu",
                jax_version="0.10.2", xla_flags="--xla_cpu_max_isa=SSE4_2",
            ),
            False,
        ),
        (dict(system="Linux", machine="x86_64", backend="cpu", jax_version="0.12.0", xla_flags=""), False),
        (dict(system="Linux", machine="x86_64", backend="cpu", jax_version="0.12.0rc1", xla_flags=""), False),
        (dict(system="Linux", machine="x86_64", backend="cpu", jax_version="1.0.0", xla_flags=""), False),
        (dict(system="Darwin", machine="arm64", backend="cpu", jax_version="0.10.2", xla_flags=""), False),
        (dict(system="Linux", machine="aarch64", backend="cpu", jax_version="0.10.2", xla_flags=""), False),
        (dict(system="Windows", machine="AMD64", backend="cpu", jax_version="0.10.2", xla_flags=""), False),
        (dict(system="Linux", machine="x86_64", backend="gpu", jax_version="0.10.2", xla_flags=""), False),
    ],
)
def test_is_recording_target_classification(kwargs, expected):
    assert is_recording_target(**kwargs) is expected


def test_canary_fallback_allows_sha_drift_and_rejects_planted_errors():
    reg = canary._read_register()["chains"]

    # hdp_plastic_w: changed raster_sha256 with identical counts and within-bound floats passes.
    entry3 = reg["hdp_plastic_w"]
    exact3 = dict(entry3["exact"], raster_sha256="0" * 64)
    floats3 = dict(entry3["floats"], mean_V_m_mV=entry3["floats"]["mean_V_m_mV"] + 0.008)
    canary.check_chain_fallback(
        "hdp_plastic_w", exact3, floats3, entry3, float_rtol=5e-4, float_atol_mv=2e-2,
    )

    # Planted wrong spike count fails.
    bad_count = dict(exact3)
    bad_count["spikes/E"] += 1
    with pytest.raises(AssertionError, match="spikes/E"):
        canary.check_chain_fallback(
            "hdp_plastic_w", bad_count, floats3, entry3, float_rtol=5e-4, float_atol_mv=2e-2,
        )

    # Planted 0.5% weight perturbation fails.
    bad_weight = dict(entry3["floats"], final_weight_sum=entry3["floats"]["final_weight_sum"] * 1.005)
    with pytest.raises(AssertionError, match="final_weight_sum"):
        canary.check_chain_fallback(
            "hdp_plastic_w", exact3, bad_weight, entry3, float_rtol=5e-4, float_atol_mv=2e-2,
        )

    # Planted 0.1 mV shift fails.
    bad_vm = dict(entry3["floats"], mean_V_m_mV=entry3["floats"]["mean_V_m_mV"] + 0.1)
    with pytest.raises(AssertionError, match="mean_V_m_mV"):
        canary.check_chain_fallback(
            "hdp_plastic_w", exact3, bad_vm, entry3, float_rtol=5e-4, float_atol_mv=2e-2,
        )

    # field_lfp_csd: planted 0.5% LFP perturbation and sign flip on CSD both fail.
    entry5 = reg["field_lfp_csd"]
    exact5 = dict(entry5["exact"], raster_sha256="f" * 64)
    bad_lfp = dict(entry5["floats"], lfp_rms=entry5["floats"]["lfp_rms"] * 1.005)
    with pytest.raises(AssertionError, match="lfp_rms"):
        canary.check_chain_fallback("field_lfp_csd", exact5, bad_lfp, entry5, float_rtol=5e-4)

    bad_csd = dict(entry5["floats"], csd_rms=-entry5["floats"]["csd_rms"])
    with pytest.raises(AssertionError, match="csd_rms"):
        canary.check_chain_fallback("field_lfp_csd", exact5, bad_csd, entry5, float_rtol=5e-4)


def test_consolidation_emitters_fallback_rejects_planted_errors():
    pinned = emitters.PINNED["plain"]

    # Exact spikes remain mandatory on non-recording targets.
    bad_spikes = pinned["spikes"].copy()
    bad_spikes[0, 0] = 1.0 - bad_spikes[0, 0]
    with pytest.raises(AssertionError, match="spikes"):
        emitters.check_pinned_array("spikes", bad_spikes, pinned["spikes"], recording_target=False)

    # Small AVX-sized drift (2e-4) passes fallback but fails recording target.
    avx_v = pinned["voltages"].copy()
    avx_v[0, 0] += np.float32(2e-4)
    emitters.check_pinned_array("voltages", avx_v, pinned["voltages"], recording_target=False)
    with pytest.raises(AssertionError, match="voltages"):
        emitters.check_pinned_array("voltages", avx_v, pinned["voltages"], recording_target=True)

    # Planted 5e-3 voltage perturbation fails fallback.
    bad_v = pinned["voltages"].copy()
    bad_v[0, 0] += np.float32(5e-3)
    with pytest.raises(AssertionError, match="voltages"):
        emitters.check_pinned_array("voltages", bad_v, pinned["voltages"], recording_target=False)

    # Sign flip fails fallback.
    with pytest.raises(AssertionError, match="voltages"):
        emitters.check_pinned_array("voltages", -pinned["voltages"], pinned["voltages"], recording_target=False)

    # Non-voltage arrays keep tight 1e-6 bound on fallback.
    bad_u = pinned["u"].copy()
    bad_u[0] += np.float32(5e-5)
    with pytest.raises(AssertionError, match="u"):
        emitters.check_pinned_array("u", bad_u, pinned["u"], recording_target=False)


def test_lane6b_positions_fallback_rejects_planted_errors():
    # Obtain the live canonical positions on this target as a clean baseline.
    import jaxfne as jtfne

    tensor = jtfne.load_canonical_neuronal_tensor("default-column")
    model = lane6b._construct(tensor)
    pos = np.ascontiguousarray(np.asarray(model.params["positions"]))
    lane6b.check_canonical_positions_fallback(pos)

    # Planted small perturbation (1e-4 on a single coordinate) fails.
    bad_pos = pos.copy()
    bad_pos[0, 0] += np.float32(1e-4)
    with pytest.raises(AssertionError):
        lane6b.check_canonical_positions_fallback(bad_pos)

    # Sign flip fails.
    with pytest.raises(AssertionError):
        lane6b.check_canonical_positions_fallback(-pos)

    # Wrong shape fails.
    with pytest.raises(AssertionError):
        lane6b.check_canonical_positions_fallback(pos[:-1])

    # NaN fails.
    nan_pos = pos.copy()
    nan_pos[0, 0] = np.nan
    with pytest.raises(AssertionError):
        lane6b.check_canonical_positions_fallback(nan_pos)


def test_field_score_fallback_rejects_planted_errors():
    want_doc = load_score(field_scores.SCORE)
    field_scores.check_field_score_fallback(want_doc, copy.deepcopy(want_doc))

    for cid in field_scores.FIELD_FALLBACK_ABS_TOL:
        bad = copy.deepcopy(want_doc)
        bad["checks"][cid]["error"] = float(bad["checks"][cid]["error"]) + 5e-7
        with pytest.raises(AssertionError, match=cid):
            field_scores.check_field_score_fallback(want_doc, bad)

    # pass=False fails.
    bad_pass = copy.deepcopy(want_doc)
    bad_pass["checks"]["csd_flat_potential_zero"]["pass"] = False
    with pytest.raises(AssertionError, match="csd_flat_potential_zero"):
        field_scores.check_field_score_fallback(want_doc, bad_pass)

    # Non-drifting check stays tight at rtol=1e-9.
    bad_exact = copy.deepcopy(want_doc)
    bad_exact["checks"]["operator_superposition"]["error"] += 1e-8
    with pytest.raises(AssertionError, match="operator_superposition"):
        field_scores.check_field_score_fallback(want_doc, bad_exact)
