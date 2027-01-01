"""Regression tests for sanity_delta, sanity_runtime, and public_surface fixes."""

from __future__ import annotations

import dataclasses
import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne import sanity_runtime
from jaxfne.public_surface import (
    capability_catalog_diagnostics,
    read_bundled_skill,
    validate_hdp_params_semantics,
)


class TestSanityDeltaFixes:
    """Regression coverage for jaxfne.sanity_delta."""

    def test_resume_unknown_segment_raises_value_error(self):
        cfg = jtfne.SanityDeltaConfig.hierarchical_global_local_oddball(
            runtime_mode="full", duration_ms=100.0
        )
        paradigm = cfg.make_paradigm()
        model = cfg.construct()
        backup = model.initialize_backup(paradigm)
        episode = model.run_task(paradigm, paradigm.make_fixation_gate(), backup)

        with pytest.raises(ValueError, match="Unknown segment"):
            episode.resume(from_segment="does_not_exist")

    def test_resume_prefix_initializes_from_backup_not_last_step(self):
        cfg = jtfne.SanityDeltaConfig.hierarchical_global_local_oddball(
            runtime_mode="full", duration_ms=600.0
        )
        paradigm = cfg.make_paradigm()
        model = cfg.construct()
        backup = model.initialize_backup(paradigm)
        episode = model.run_task(paradigm, paradigm.make_fixation_gate(), backup)

        # Ensure the final step differs from backup state so using index -1 is detectable.
        assert not jnp.allclose(episode.vm[-1], backup.vm)
        resumed = episode.resume(from_segment="prefix")

        assert jnp.allclose(resumed.vm, episode.vm, atol=1e-6)
        assert int(jnp.sum(jnp.abs(resumed.spikes - episode.spikes))) == 0
        assert jnp.array_equal(resumed.backup.vm, backup.vm)
        assert jnp.array_equal(resumed.backup.recovery, backup.recovery)

    def test_validate_checks_all_arrays_not_just_first_16_elements(self):
        cfg = jtfne.SanityDeltaConfig.hierarchical_global_local_oddball(
            runtime_mode="scaffold", duration_ms=10.0
        )
        paradigm = cfg.make_paradigm()
        model = cfg.construct()
        backup = model.initialize_backup(paradigm)
        base = model.run_task(paradigm, paradigm.make_fixation_gate(), backup)

        # Corrupt element beyond index 16 in vm.
        bad_vm = base.vm.at[-1, -1].set(jnp.nan)
        ep_vm = dataclasses.replace(base, vm=bad_vm)
        res_vm = ep_vm.validate(checks=("finite_outputs", "strict_json"))
        assert res_vm["finite_outputs"] is False
        assert res_vm["strict_json"] is False

        # Corrupt recovery_arr, synapse_arr, source_terms, final_weights individually.
        bad_rec = base.recovery_arr.at[-1, 0].set(jnp.inf)
        assert dataclasses.replace(base, recovery_arr=bad_rec).validate(
            checks=("finite_outputs",)
        )["finite_outputs"] is False

        bad_syn = base.synapse_arr.at[-1, 0].set(jnp.nan)
        assert dataclasses.replace(base, synapse_arr=bad_syn).validate(
            checks=("finite_outputs",)
        )["finite_outputs"] is False

        bad_terms = dict(base.source_terms)
        bad_terms["lfp_proxy"] = bad_terms["lfp_proxy"].at[-1, 0].set(jnp.nan)
        assert dataclasses.replace(base, source_terms=bad_terms).validate(
            checks=("finite_outputs",)
        )["finite_outputs"] is False

        bad_w = np.zeros((model.n_neurons, model.n_neurons), dtype=np.float32)
        bad_w[0, 0] = np.nan
        assert dataclasses.replace(base, final_weights=bad_w).validate(
            checks=("finite_outputs",)
        )["finite_outputs"] is False

    def test_behavior_gate_slices_requested_area_and_rejects_non_positive_window(self):
        cfg = jtfne.SanityDeltaConfig.hierarchical_global_local_oddball()
        paradigm = cfg.make_paradigm()

        # Activity only in V1a (cols 0..99) at 10 Hz (0.001 spikes per 0.1 ms step).
        spikes = jnp.zeros((1000, 500)).at[:, 0:100].set(0.001)

        pfc_gate = paradigm.make_fixation_gate(area="PFC", window_ms=100.0)
        pfc_pass, pfc_report = pfc_gate.evaluate(spikes, dt_ms=0.1)
        assert pfc_pass is False
        assert pfc_report["observed_rate_hz"] == pytest.approx(0.0, abs=1e-6)

        v1a_gate = paradigm.make_fixation_gate(area="V1a", window_ms=100.0)
        v1a_pass, v1a_report = v1a_gate.evaluate(spikes, dt_ms=0.1)
        assert v1a_pass is True
        assert v1a_report["observed_rate_hz"] == pytest.approx(10.0, abs=1e-5)

        bad_window = paradigm.make_fixation_gate(window_ms=0.0)
        with pytest.raises(ValueError, match="window"):
            bad_window.evaluate(spikes, dt_ms=0.1)

        neg_window = paradigm.make_fixation_gate(window_ms=-5.0)
        with pytest.raises(ValueError, match="window"):
            neg_window.evaluate(spikes, dt_ms=0.1)

        bad_area = paradigm.make_fixation_gate(area="NO_SUCH_AREA", window_ms=100.0)
        with pytest.raises(ValueError, match="area"):
            bad_area.evaluate(spikes, dt_ms=0.1)

    def test_export_honors_strict_json_flag(self, tmp_path):
        cfg = jtfne.SanityDeltaConfig.hierarchical_global_local_oddball(
            runtime_mode="scaffold", duration_ms=10.0
        )
        paradigm = cfg.make_paradigm()
        model = cfg.construct()
        backup = model.initialize_backup(paradigm)
        ep = model.run_task(paradigm, paradigm.make_fixation_gate(), backup)

        bad_sched = dict(ep.task_schedule)
        bad_sched["nan_probe"] = float("nan")
        ep_nan = dataclasses.replace(ep, task_schedule=bad_sched)

        with pytest.raises(ValueError):
            ep_nan.export(artifact_dir=tmp_path / "strict", strict_json=True)

        ep_nan.export(artifact_dir=tmp_path / "relaxed", strict_json=False)
        raw = (tmp_path / "relaxed" / "task_schedule.json").read_text(encoding="utf-8")
        assert "NaN" in raw
        parsed = json.loads(raw)
        assert math.isnan(parsed["nan_probe"])

    def test_config_post_init_raises_value_error_and_validates_scalars(self):
        with pytest.raises(ValueError):
            jtfne.SanityDeltaConfig.hierarchical_global_local_oddball(areas=("V1a", "V4"))
        with pytest.raises(ValueError):
            jtfne.SanityDeltaConfig.hierarchical_global_local_oddball(duration_ms=0.0)
        with pytest.raises(ValueError):
            jtfne.SanityDeltaConfig.hierarchical_global_local_oddball(duration_ms=float("nan"))
        with pytest.raises(ValueError):
            jtfne.SanityDeltaConfig.hierarchical_global_local_oddball(duration_ms=True)
        with pytest.raises(ValueError):
            jtfne.SanityDeltaConfig.hierarchical_global_local_oddball(dt_ms=-0.1)
        with pytest.raises(ValueError):
            jtfne.SanityDeltaConfig.hierarchical_global_local_oddball(dt_ms=True)
        with pytest.raises(ValueError):
            jtfne.SanityDeltaConfig.hierarchical_global_local_oddball(
                cell_counts={"E": 110, "PV": -10}
            )
        with pytest.raises(ValueError):
            jtfne.SanityDeltaConfig.hierarchical_global_local_oddball(
                cell_counts={"E": 70, "PV": 30, "SST": True}
            )

        # Direct construction must also clamp field_solver_status to "linear_solver".
        cfg = jtfne.SanityDeltaConfig(
            seed=0,
            duration_ms=10.0,
            dt_ms=0.1,
            neurons_per_area=100,
            areas=("V1a", "V1b", "V4", "MT", "PFC"),
            hierarchy=(("V1a", "V4"), ("V1b", "V4"), ("V4", "MT"), ("MT", "PFC")),
            cell_counts={"E": 70, "PV": 12, "SST": 10, "VIP": 8},
            stimulus_frequency_hz=100.0,
            stimulus_map={
                "A": {"orientation_deg": 45.0, "V1a": 0.75, "V1b": 0.25},
                "B": {"orientation_deg": 135.0, "V1a": 0.25, "V1b": 0.75},
            },
            field_solver_status="pde_solver",
        )
        assert cfg.field_solver_status == "linear_solver"

    def test_t_ms_length_matches_n_steps(self):
        # 0.3 / 0.1 rounding can make arange(0, 0.3, 0.1) have length 4 instead of 3.
        cfg = jtfne.SanityDeltaConfig.hierarchical_global_local_oddball(
            runtime_mode="scaffold", duration_ms=0.3, dt_ms=0.1
        )
        paradigm = cfg.make_paradigm()
        model = cfg.construct()
        backup = model.initialize_backup(paradigm)
        ep = model.run_task(paradigm, paradigm.make_fixation_gate(), backup)
        assert ep.t_ms.shape == (model.n_steps,)

    def test_validation_raises_value_error_under_optimize(self, tmp_path):
        # All four input-validation guards must raise ValueError even under `python -O`.
        repo_root = Path(__file__).resolve().parent.parent
        driver = tmp_path / "check_sanity_delta_opt.py"
        driver.write_text(
            "\n".join([
                "import sys",
                "from types import SimpleNamespace",
                f"sys.path.insert(0, {str(repo_root)!r})",
                "import jaxfne as jtfne",
                "from jaxfne.sanity_delta import HierarchicalOddballParadigm",
                "",
                "assert not __debug__, 'must run under python -O'",
                "cfg = jtfne.SanityDeltaConfig.hierarchical_global_local_oddball(",
                "    runtime_mode='scaffold', duration_ms=10.0",
                ")",
                "failures = []",
                "",
                "# 1. Invalid sequence in HierarchicalOddballParadigm.__post_init__",
                "try:",
                "    HierarchicalOddballParadigm(",
                "        config=cfg, name='bad_seq', sequence=('A', 'B', 'A', 'B'),",
                "        prefix_ms=0.0, fixation_required_ms=0.0, presentation_ms=1.0,",
                "        delay_ms=1.0, review_ms=1.0,",
                "    )",
                "    failures.append('sequence_no_raise')",
                "except ValueError as exc:",
                "    if 'Expected AAAB' not in str(exc):",
                "        failures.append(f'sequence_msg:{exc}')",
                "",
                "# 2. Sequence symbol missing from stimulus_map",
                "try:",
                "    HierarchicalOddballParadigm(",
                "        config=SimpleNamespace(stimulus_map={'A': {}}), name='bad_map',",
                "        sequence=('A', 'A', 'A', 'B'), prefix_ms=0.0,",
                "        fixation_required_ms=0.0, presentation_ms=1.0,",
                "        delay_ms=1.0, review_ms=1.0,",
                "    )",
                "    failures.append('stimulus_map_no_raise')",
                "except ValueError as exc:",
                "    if 'B' not in str(exc):",
                "        failures.append(f'stimulus_map_msg:{exc}')",
                "",
                "paradigm = cfg.make_paradigm()",
                "model = cfg.construct()",
                "backup = model.initialize_backup(paradigm)",
                "episode = model.run_task(paradigm, paradigm.make_fixation_gate(), backup)",
                "",
                "# 3. Invalid readout in TaskEpisode.probe",
                "try:",
                "    episode.probe(readouts=('raw_voltage',))",
                "    failures.append('probe_no_raise')",
                "except ValueError as exc:",
                "    if 'Invalid readout' not in str(exc):",
                "        failures.append(f'probe_msg:{exc}')",
                "",
                "# 4. Invalid visualization kind in TaskEpisode.visualize",
                "try:",
                "    episode.visualize(kind='unknown_kind')",
                "    failures.append('visualize_no_raise')",
                "except ValueError as exc:",
                "    if 'unknown_kind' not in str(exc):",
                "        failures.append(f'visualize_msg:{exc}')",
                "",
                "if failures:",
                "    print('FAILURES:', ', '.join(failures), file=sys.stderr)",
                "    raise SystemExit(1)",
                "print('OK')",
            ]) + "\n",
            encoding="utf-8",
        )
        proc = subprocess.run(
            [sys.executable, "-O", str(driver)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, (
            f"python -O validation check failed (rc={proc.returncode}): "
            f"stdout={proc.stdout!r} stderr={proc.stderr!r}"
        )
        assert proc.stdout.strip() == "OK"


class TestSanityRuntimeFixes:
    """Regression coverage for jaxfne.sanity_runtime."""

    @staticmethod
    def _mock_episode(
        vm,
        spikes,
        weights=None,
        task_state=None,
        reward_state=None,
    ):
        src = vm
        terms = {
            "source": src,
            "lfp_proxy": jnp.zeros((vm.shape[0], 2)),
            "csd_proxy": jnp.zeros((vm.shape[0], 2)),
            "eeg_proxy": jnp.zeros((vm.shape[0], 2)),
            "meg_proxy": jnp.zeros((vm.shape[0], 2)),
        }
        return SimpleNamespace(
            runtime_mode="full",
            vm=vm,
            spikes=spikes,
            source_terms=terms,
            final_weights=weights,
            backup=SimpleNamespace(
                task_state=task_state if task_state is not None else {"segment": "d4"},
                reward_state=reward_state if reward_state is not None else {"eligible": True},
            ),
        )

    def test_compare_backup_resume_fails_on_all_defect_classes(self):
        vm = jnp.zeros((4, 3))
        spk = jnp.zeros((4, 3))
        w = np.zeros((3, 3), dtype=np.float32)

        ep_ok = self._mock_episode(vm, spk, weights=w)
        rep_exact = sanity_runtime._compare_backup_resume(ep_ok, ep_ok, 0, "d4")
        assert rep_exact["status"] == "pass_exact"

        # Non-finite vm and spikes must not crash int(sum(...)) and must fail.
        ep_nan = self._mock_episode(vm.at[1, 0].set(jnp.nan), spk.at[1, 0].set(jnp.nan), weights=w)
        rep_nan = sanity_runtime._compare_backup_resume(ep_ok, ep_nan, 0, "d4")
        assert rep_nan["status"].startswith("fail")
        assert rep_nan["spk_mismatch_count"] is None

        # Exceeding tolerance must fail.
        ep_tol = self._mock_episode(vm + 1.0, spk, weights=w)
        rep_tol = sanity_runtime._compare_backup_resume(ep_ok, ep_tol, 0, "d4")
        assert rep_tol["status"].startswith("fail")

        # Spike mismatch must fail.
        ep_spk = self._mock_episode(vm, spk.at[0, 0].set(1.0), weights=w)
        rep_spk = sanity_runtime._compare_backup_resume(ep_ok, ep_spk, 0, "d4")
        assert rep_spk["status"].startswith("fail")
        assert rep_spk["spk_mismatch_count"] == 1

        # task_state mismatch must fail.
        ep_task = self._mock_episode(vm, spk, weights=w, task_state={"segment": "prefix"})
        rep_task = sanity_runtime._compare_backup_resume(ep_ok, ep_task, 0, "d4")
        assert rep_task["task_state_match"] is False
        assert rep_task["status"].startswith("fail")

        # Missing final_weights must report None honestly and fail_missing_weights.
        ep_now = self._mock_episode(vm, spk, weights=None)
        rep_now = sanity_runtime._compare_backup_resume(ep_ok, ep_now, 0, "d4")
        assert rep_now["weight_max_abs_error"] is None
        assert rep_now["status"] == "fail_missing_weights"

    def test_export_full_mode_backup_resume_report_passes_exact(self, tmp_path):
        cfg = jtfne.SanityDeltaConfig.hierarchical_global_local_oddball(
            runtime_mode="full", duration_ms=2600.0
        )
        paradigm = cfg.make_paradigm()
        model = cfg.construct()
        backup = model.initialize_backup(paradigm)
        episode = model.run_task(paradigm, paradigm.make_fixation_gate(), backup)
        episode.export(artifact_dir=tmp_path)

        br = json.loads((tmp_path / "backup_resume_report.json").read_text(encoding="utf-8"))
        assert br["from_segment"] == "d4"
        assert br["task_state_match"] is True
        assert br["reward_state_match"] is True
        assert br["status"] == "pass_exact"

    def test_scan_task_runtime_uses_exponential_decay_and_validates_dt(self):
        n = 2
        v = jnp.full((n,), -65.0)
        u = jnp.zeros((n,))
        s = jnp.ones((n,))
        W = jnp.zeros((n, n))
        stim = jnp.zeros((1, n))
        noise = jnp.zeros((1, n))
        base = jnp.zeros((n,))
        a = jnp.full((n,), 0.02)
        b = jnp.full((n,), 0.2)
        c = jnp.full((n,), -65.0)
        d = jnp.full((n,), 8.0)

        # dt_ms=10.0 would go negative under Euler (1 - 10/5 = -1.0), positive under exp(-2.0).
        _, _, _, syn_seg = sanity_runtime._scan_task_runtime(
            v, u, s, W, stim, noise, base, a, b, c, d, dt_ms=10.0
        )
        assert float(syn_seg[0, 0]) == pytest.approx(math.exp(-2.0), rel=1e-5)

        with pytest.raises(ValueError, match="dt_ms"):
            sanity_runtime._scan_task_runtime(
                v, u, s, W, stim, noise, base, a, b, c, d, dt_ms=0.0
            )
        with pytest.raises(ValueError, match="dt_ms"):
            sanity_runtime._scan_task_runtime(
                v, u, s, W, stim, noise, base, a, b, c, d, dt_ms=-0.5
            )
        with pytest.raises(ValueError, match="dt_ms"):
            sanity_runtime._scan_task_runtime(
                v, u, s, W, stim, noise, base, a, b, c, d, dt_ms=np.bool_(True)
            )

    def test_make_plasticity_metrics_derives_status_and_int_count(self):
        w = np.array([[0.0, 0.1], [-0.1, 0.0]], dtype=np.float32)

        bad_exc = sanity_runtime._make_plasticity_metrics(
            enabled=True, mode="full", rule="r", target=10.0, eta=0.01,
            pre_w=w, post_w=w, clip_count=0, updated_count=np.int64(2),
            exc_preserved=False, inh_preserved=True, inh_modified=False,
        )
        assert bad_exc["status"] == "fail"
        assert type(bad_exc["updated_connection_count"]) is int

        bad_inh = sanity_runtime._make_plasticity_metrics(
            enabled=True, mode="full", rule="r", target=10.0, eta=0.01,
            pre_w=w, post_w=w, clip_count=0, updated_count=0,
            exc_preserved=True, inh_preserved=False, inh_modified=True,
        )
        assert bad_inh["status"] == "fail"

        bad_fin = sanity_runtime._make_plasticity_metrics(
            enabled=True, mode="full", rule="r", target=10.0, eta=0.01,
            pre_w=w, post_w=np.array([[np.nan, 0.0], [0.0, 0.0]]), clip_count=0, updated_count=0,
            exc_preserved=True, inh_preserved=True, inh_modified=False,
        )
        assert bad_fin["finite_status"] is False
        assert bad_fin["status"] == "fail"

        missing_w = sanity_runtime._make_plasticity_metrics(
            enabled=True, mode="full", rule="r", target=10.0, eta=0.01,
            pre_w=None, post_w=None, clip_count=0, updated_count=0,
            exc_preserved=True, inh_preserved=True, inh_modified=False,
        )
        assert missing_w["status"] == "fail"


class TestPublicSurfaceFixes:
    """Regression coverage for jaxfne.public_surface."""

    def test_validate_hdp_params_semantics_edge_cases(self):
        # Unhashable rule and locality must report issues instead of crashing with TypeError.
        issues_rule = validate_hdp_params_semantics({"hdp_rule": ["bad"]})
        assert issues_rule

        issues_loc = validate_hdp_params_semantics({"h_state_locality": {"bad": 1}})
        assert issues_loc

        # Mixed-type unknown keys must sort cleanly without TypeError.
        issues_mixed = validate_hdp_params_semantics({1: "a", "z_unknown": "b"})
        assert any("unrecognized keys" in msg for msg in issues_mixed)

        # None values for required population keys must be rejected.
        issues_pop = validate_hdp_params_semantics(
            {
                "h_state_locality": "population",
                "controller_B": None,
                "m_ei_edge_mask": None,
            }
        )
        assert any("controller_B" in msg and "m_ei_edge_mask" in msg for msg in issues_pop)

    def test_capability_catalog_marks_missing_non_optional_unavailable(self, monkeypatch):
        monkeypatch.setattr(jtfne, "Configuration", None, raising=True)
        diag = capability_catalog_diagnostics(include_advanced=False)
        row = next(e for e in diag["entries"] if e["name"] == "Configuration")
        assert row["available"] is False

    def test_read_bundled_skill_rejects_non_string_name(self):
        for bad in (None, 123, ["jaxfne-workflow"]):
            with pytest.raises(ValueError, match="Invalid skill name"):
                read_bundled_skill(bad)
