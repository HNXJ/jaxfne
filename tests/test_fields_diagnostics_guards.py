"""Regression tests for guards and status reporting in jaxfne.fields.diagnostics."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from jaxfne.fields import diagnostics


def _valid_projection_inputs(
    t_steps: int = 4,
    n_emitters: int = 3,
    n_contacts: int = 5,
    kernel: jax.Array | None = None,
) -> dict[str, jax.Array]:
    if kernel is None:
        kernel = jnp.full((n_contacts, n_emitters), 1.0 / n_emitters, dtype=jnp.float32)
    return {
        "sources": jnp.ones((t_steps, n_emitters), dtype=jnp.float32),
        "positions": jnp.zeros((n_emitters, 3), dtype=jnp.float32),
        "kernel": kernel,
        "source_proxy": jnp.ones((t_steps, n_contacts), dtype=jnp.float32),
        "phi_e_proxy": jnp.ones((t_steps, n_contacts), dtype=jnp.float32),
        "csd_proxy": jnp.ones((t_steps, n_contacts), dtype=jnp.float32),
        "lfp_proxy": jnp.ones((t_steps, n_contacts), dtype=jnp.float32),
    }


def test_row_stochastic_status_reflects_row_normalization_validity() -> None:
    valid_report = diagnostics.validate_projection_invariants(
        **_valid_projection_inputs(),
        mode="row_normalize",
    )
    assert valid_report["field_admissibility"]["kernel_row_normalization_valid"] is True
    assert valid_report["field_admissibility"]["kernel_row_stochastic_status"] == "row_sum_valid"

    bad_kernel = jnp.full((5, 3), 2.0, dtype=jnp.float32)
    invalid_report = diagnostics.validate_projection_invariants(
        **_valid_projection_inputs(kernel=bad_kernel),
        mode="row_normalize",
    )
    assert invalid_report["field_admissibility"]["kernel_row_normalization_valid"] is False
    assert (
        invalid_report["field_admissibility"]["kernel_row_stochastic_status"]
        == "row_sum_invalid"
    )

    density_report = diagnostics.validate_projection_invariants(
        **_valid_projection_inputs(kernel=bad_kernel),
        mode="density_preserving",
    )
    assert density_report["field_admissibility"]["kernel_row_normalization_valid"] is None
    assert (
        density_report["field_admissibility"]["kernel_row_stochastic_status"]
        == "mode_valid_density_preserving"
    )


def test_row_stochastic_status_reports_traced_under_jit() -> None:
    seen: list[str] = []

    def fn(kernel: jax.Array) -> jax.Array:
        report = diagnostics.validate_projection_invariants(
            **_valid_projection_inputs(kernel=kernel),
            mode="row_normalize",
        )
        seen.append(report["field_admissibility"]["kernel_row_stochastic_status"])
        return report["field_admissibility"]["kernel_row_sum_max_abs_error_v024"]

    k = jnp.full((5, 3), 1.0 / 3.0, dtype=jnp.float32)
    jax.jit(fn)(k)
    assert seen == ["traced"]


def test_validate_projection_invariants_rejects_invalid_mode() -> None:
    with pytest.raises(ValueError, match="mode"):
        diagnostics.validate_projection_invariants(
            **_valid_projection_inputs(),
            mode="bogus_mode",
        )


def test_test_kernel_row_normalization_fixed_kernel_inside_jit() -> None:
    valid_kernel = jnp.full((5, 3), 1.0 / 3.0, dtype=jnp.float32)
    invalid_kernel = jnp.full((5, 3), 2.0, dtype=jnp.float32)

    def check_fixed(x: jax.Array, kernel: jax.Array) -> jax.Array:
        res = diagnostics._test_kernel_row_normalization(kernel)
        assert type(res["kernel_row_normalization_valid"]) is bool
        assert type(res["kernel_row_sum_max_abs_error"]) is float
        return x * float(res["kernel_row_normalization_valid"])

    assert float(jax.jit(lambda x: check_fixed(x, valid_kernel))(2.0)) == 2.0
    assert float(jax.jit(lambda x: check_fixed(x, invalid_kernel))(2.0)) == 0.0


def test_test_kernel_row_normalization_empty_kernel() -> None:
    empty = jnp.zeros((0, 3), dtype=jnp.float32)
    res = diagnostics._test_kernel_row_normalization(empty)
    assert res["kernel_row_normalization_valid"] is True
    assert res["kernel_row_sum_max_abs_error"] == 0.0
    assert res["kernel_row_stochastic_valid"] is True

    # Also safe under jit with traced empty kernel.
    out = jax.jit(
        lambda k: diagnostics._test_kernel_row_normalization(k)["kernel_row_sum_max_abs_error"]
    )(empty)
    assert float(out) == 0.0


def test_test_kernel_row_normalization_rejects_non_2d_kernel() -> None:
    with pytest.raises(ValueError, match="kernel must be 2D"):
        diagnostics._test_kernel_row_normalization(jnp.ones((3,), dtype=jnp.float32))
    with pytest.raises(ValueError, match="kernel must be 2D"):
        diagnostics._test_kernel_row_normalization(jnp.ones((2, 2, 2), dtype=jnp.float32))


def test_observation_operator_chain_rejects_extra_key_collisions() -> None:
    for key in (
        "execution_form",
        "operator_chain",
        "amplitude_semantics",
        "validation_status",
        "physical_claim",
    ):
        with pytest.raises(ValueError, match="override core receipt keys"):
            diagnostics.observation_operator_chain(
                execution_form="fused",
                source={"identity": "s"},
                field={"identity": "f"},
                probe={"identity": "p"},
                extra={key: "spoofed"},
            )

    ok = diagnostics.observation_operator_chain(
        execution_form="fused",
        source={"identity": "s"},
        field={"identity": "f"},
        probe={"identity": "p"},
        extra={"output_identity": "custom"},
    )
    assert ok["output_identity"] == "custom"


@pytest.mark.parametrize(
    "name,expected_identity",
    [
        ("meg_proxy", "meg_relative_proxy"),
        ("eeg_proxy", "eeg_proxy"),
        ("MEG", "meg_relative_proxy"),
        ("my-eeg-out", "eeg_proxy"),
        ("eeg_meg_proxy", "meg_relative_proxy"),
        ("omega_band", "omega_band"),
        ("peeg_test", "peeg_test"),
        ("omega", "omega"),
        ("peeg", "peeg"),
    ],
)
def test_linear_readout_observation_receipt_word_boundary_matching(
    name: str, expected_identity: str
) -> None:
    receipt = diagnostics.linear_readout_observation_receipt(
        name=name,
        leadfield_status="proxy",
        matrix_shape=(4, 3),
    )
    assert receipt["output_identity"] == expected_identity


def test_validate_projection_invariants_guards_ndim_2() -> None:
    base = _valid_projection_inputs()
    with pytest.raises(ValueError, match="sources must be 2D"):
        diagnostics.validate_projection_invariants(**{**base, "sources": jnp.ones((3,))})
    with pytest.raises(ValueError, match="kernel must be 2D"):
        diagnostics.validate_projection_invariants(**{**base, "kernel": jnp.ones((5,))})


@pytest.mark.parametrize(
    "field_name,expected_warning",
    [
        ("sources", "non_finite_sources"),
        ("positions", "non_finite_positions"),
        ("kernel", "non_finite_kernel"),
        ("source_proxy", "non_finite_source_proxy"),
        ("phi_e_proxy", "non_finite_phi_e_proxy"),
        ("csd_proxy", "non_finite_csd_proxy"),
        ("lfp_proxy", "non_finite_lfp_proxy"),
    ],
)
def test_validate_projection_invariants_warns_on_all_non_finite_arrays(
    field_name: str, expected_warning: str
) -> None:
    inputs = _valid_projection_inputs()
    arr = inputs[field_name]
    inputs[field_name] = arr.at[0, 0].set(jnp.nan)
    report = diagnostics.validate_projection_invariants(**inputs, mode="row_normalize")
    assert expected_warning in report["warnings"]


def test_validate_projection_invariants_warns_on_all_shape_mismatches() -> None:
    base = _valid_projection_inputs()

    bad_kernel = jnp.full((5, 2), 0.5, dtype=jnp.float32)
    assert "kernel_shape_mismatch" in diagnostics.validate_projection_invariants(
        **{**base, "kernel": bad_kernel}
    )["warnings"]

    assert "positions_shape_not_N_by_3" in diagnostics.validate_projection_invariants(
        **{**base, "positions": jnp.zeros((2, 3), dtype=jnp.float32)}
    )["warnings"]

    for name, expected in (
        ("source_proxy", "source_proxy_shape_mismatch"),
        ("phi_e_proxy", "phi_e_proxy_shape_mismatch"),
        ("csd_proxy", "csd_proxy_shape_mismatch"),
        ("lfp_proxy", "lfp_proxy_shape_mismatch"),
    ):
        report = diagnostics.validate_projection_invariants(
            **{**base, name: jnp.ones((4, 2), dtype=jnp.float32)}
        )
        assert expected in report["warnings"]
