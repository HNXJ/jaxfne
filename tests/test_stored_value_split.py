"""Tests for the stored-value split policy and planted-error negative controls.

Verifies the HN (2026-12-25) ruling: exact checks run on the recording target
(Linux x86_64 FMA CPU, jax < 0.12), while non-recording targets keep exact
spikes (raster hashes included)/counts/shapes/topology and a measured rounding
bound that rejects small planted errors (moved spikes, wrong counts, small
parameter drift, row swaps, sign flips).
"""

from __future__ import annotations

import copy
import hashlib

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
        # An unparsable jax version selects the strict branch.
        (dict(system="Linux", machine="x86_64", backend="cpu", jax_version="unknown", xla_flags=""), True),
        (dict(system="Linux", machine="x86_64", backend="cpu", jax_version="", xla_flags=""), True),
        # With repeated ISA flags the last one counts.
        (
            dict(
                system="Linux", machine="x86_64", backend="cpu", jax_version="0.10.2",
                xla_flags="--xla_cpu_max_isa=AVX --xla_cpu_max_isa=AVX2",
            ),
            True,
        ),
        (
            dict(
                system="Linux", machine="x86_64", backend="cpu", jax_version="0.10.2",
                xla_flags="--xla_cpu_max_isa=AVX2 --xla_cpu_max_isa=AVX",
            ),
            False,
        ),
    ],
)
def test_is_recording_target_classification(kwargs, expected):
    assert is_recording_target(**kwargs) is expected


# Limits written out here, so a loosened constant in the canary module fails below.
CANARY_LIMITS = [
    ("hdp_plastic_w", "mean_V_m_mV", 0.0, 3 * 7.62e-3),
    ("hdp_plastic_w", "final_weight_sum", 1e-5, 0.0),
    ("field_lfp_csd", "lfp_rms", 3 * 6.18e-5, 0.0),
    ("field_lfp_csd", "csd_rms", 3 * 1.04e-4, 0.0),
]


@pytest.mark.parametrize(("chain", "key", "rtol", "atol"), CANARY_LIMITS)
def test_canary_fallback_float_limit_is_tight(chain, key, rtol, atol):
    entry = canary._read_register()["chains"][chain]
    want = entry["floats"][key]
    limit = atol + rtol * abs(want)
    for sign in (1.0, -1.0):
        inside = dict(entry["floats"], **{key: want + sign * 0.9 * limit})
        canary.check_chain_fallback(chain, dict(entry["exact"]), inside, entry)
        outside = dict(entry["floats"], **{key: want + sign * 1.1 * limit})
        with pytest.raises(AssertionError, match=key):
            canary.check_chain_fallback(chain, dict(entry["exact"]), outside, entry)


@pytest.mark.parametrize("chain", ["hdp_plastic_w", "field_lfp_csd"])
def test_canary_fallback_rejects_changed_raster_and_count(chain):
    entry = canary._read_register()["chains"][chain]
    floats = dict(entry["floats"])
    canary.check_chain_fallback(chain, dict(entry["exact"]), floats, entry)

    # Moved spikes with identical counts and floats fail.
    moved = dict(entry["exact"], raster_sha256="0" * 64)
    with pytest.raises(AssertionError, match="raster_sha256"):
        canary.check_chain_fallback(chain, moved, floats, entry)

    bad_count = dict(entry["exact"])
    bad_count["spikes/E"] += 1
    with pytest.raises(AssertionError, match="spikes/E"):
        canary.check_chain_fallback(chain, bad_count, floats, entry)


def test_canary_fallback_rejects_csd_sign_flip():
    entry = canary._read_register()["chains"]["field_lfp_csd"]
    bad_csd = dict(entry["floats"], csd_rms=-entry["floats"]["csd_rms"])
    with pytest.raises(AssertionError, match="csd_rms"):
        canary.check_chain_fallback("field_lfp_csd", dict(entry["exact"]), bad_csd, entry)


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
    # The stored array is the recorded one: it hashes to the pinned digest.
    ref = lane6b.CANONICAL_POS_REF
    assert hashlib.sha256(ref.tobytes()).hexdigest() == (
        "94cb0202cb49e7b504ccd716ef1bee1b4f6530dac7135c084127338b4df60080")

    # The live canonical positions on this target pass.
    import jaxfne as jtfne

    tensor = jtfne.load_canonical_neuronal_tensor("default-column")
    model = lane6b._construct(tensor)
    pos = np.ascontiguousarray(np.asarray(model.params["positions"]))
    lane6b.check_canonical_positions_fallback(pos)

    # Controls start from the stored array, so they mean the same on every target.
    check = lane6b.check_canonical_positions_fallback

    def rejected(bad):
        with pytest.raises(AssertionError):
            check(bad)

    # One ULP of a z value passes, two ULPs fail.
    one_ulp = ref.copy()
    one_ulp[0, 2] = np.nextafter(one_ulp[0, 2], np.float32(1.0))
    check(one_ulp)
    two_ulp = one_ulp.copy()
    two_ulp[0, 2] = np.nextafter(two_ulp[0, 2], np.float32(1.0))
    rejected(two_ulp)

    # Swapped and shuffled rows keep every column summary and still fail.
    swapped = ref.copy()
    swapped[[0, 1]] = swapped[[1, 0]]
    rejected(swapped)
    shuffled = ref[np.random.default_rng(0).permutation(len(ref))]
    assert not np.array_equal(shuffled, ref)
    rejected(shuffled)

    # Small perturbation, sign flip, wrong shape and NaN fail.
    bad_pos = ref.copy()
    bad_pos[0, 0] += np.float32(1e-4)
    rejected(bad_pos)
    rejected(-ref)
    rejected(ref[:-1])
    nan_pos = ref.copy()
    nan_pos[0, 0] = np.nan
    rejected(nan_pos)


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
