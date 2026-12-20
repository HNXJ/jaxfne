"""True installed-wheel consumer qualification (R3).

Verifies that an installed ``jaxfne`` wheel works end-to-end from a clean
working directory with ``PYTHONPATH`` unset and no repository checkout on
``sys.path``:
1. Distribution isolation proof (``jaxfne.__file__`` in ``site-packages``).
2. Live capability discovery (``capability_catalog_diagnostics``, zero external leaks).
3. End-to-end ``Configuration -> agent.simulate -> inspect -> observe -> verify``
   including joint values/units/epistemic-level/calibration checks & refusal.
4. Multiscale PK/PD workflow (``OneCompartmentPK``, ``HillPD``, ``allosteric_modulation``).
5. Fields & spectral workflow (``experimental_poisson_1d`` compatible vs
   incompatible refusal, ``signed_power_decomposition``, ``ephaptic``).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path
from typing import Any


def check_distribution_isolation(
    *,
    jaxfne_file: str | Path,
    require_site_packages: bool = True,
    forbid_repo_root: str | Path | None = None,
    cwd: Path | None = None,
    pythonpath: str | None = None,
    sys_path: list[str] | None = None,
) -> dict[str, Any]:
    """Verify ``jaxfne`` was imported from an installed wheel, not a repo checkout."""
    cwd_path = (cwd or Path.cwd()).resolve()
    env_pp = os.environ.get("PYTHONPATH", "") if pythonpath is None else pythonpath
    if env_pp.strip():
        raise RuntimeError(f"PYTHONPATH must be empty for wheel isolation; got {env_pp!r}")
    if (cwd_path / "artifacts").exists() or (cwd_path / "jaxfne").exists():
        raise RuntimeError(f"CWD {cwd_path} looks like a repo checkout (contains artifacts/ or jaxfne/)")

    resolved_file = Path(jaxfne_file).resolve()
    if require_site_packages and "site-packages" not in resolved_file.parts and "dist-packages" not in resolved_file.parts:
        raise RuntimeError(f"jaxfne.__file__ is not in site-packages: {resolved_file}")

    if forbid_repo_root is not None:
        forbidden = Path(forbid_repo_root).resolve()
        if resolved_file.is_relative_to(forbidden):
            raise RuntimeError(f"jaxfne.__file__ {resolved_file} resolves inside forbidden repo {forbidden}")
        for p in (sys.path if sys_path is None else sys_path):
            if not p:
                continue
            try:
                if Path(p).resolve().is_relative_to(forbidden):
                    raise RuntimeError(f"sys.path entry {p!r} resolves inside forbidden repo {forbidden}")
            except OSError:
                continue

    return {
        "jaxfne_file": str(resolved_file),
        "cwd": str(cwd_path),
        "pythonpath": env_pp,
        "site_packages_verified": True,
    }


def check_install_profile_diagnostics(
    diag: dict[str, Any],
    *,
    install_profile: str = "auto",
    matplotlib_present: bool | None = None,
) -> str:
    """Validate explicit optional-[viz] availability diagnostics for ``base`` or ``viz`` installs."""
    import importlib.util

    if install_profile not in {"auto", "base", "viz"}:
        raise ValueError(f"Unsupported install_profile {install_profile!r}; expected 'auto', 'base', or 'viz'")
    has_mpl = (
        importlib.util.find_spec("matplotlib") is not None
        if matplotlib_present is None
        else bool(matplotlib_present)
    )
    resolved_profile = ("viz" if has_mpl else "base") if install_profile == "auto" else install_profile

    avail = diag["availability"]
    if not avail.get("base_ready"):
        raise AssertionError(f"Expected availability.base_ready=True, got {avail!r}")

    unavail_names = {x["name"] for x in diag["unavailable_optional_exports"]}
    skipped_mods = {m["module"] for m in diag["skipped_optional_modules"]}

    if resolved_profile == "base":
        if has_mpl:
            raise AssertionError("base profile requires matplotlib to be absent")
        expected_unavail = {
            "plot_raster",
            "plot_spectrolaminar_suite",
            "plot_stdp_adaptation_suite",
            "vis",
            "activity_trace_suite",
            "spectrolaminar_suite_3panel",
            "visualize_laminar_column_3d",
        }
        if unavail_names != expected_unavail:
            raise AssertionError(f"base profile expected unavailable_optional_exports={sorted(expected_unavail)}, got {sorted(unavail_names)}")
        if "jaxfne.vis.tutorial_panels" not in skipped_mods:
            raise AssertionError(f"base profile expected jaxfne.vis.tutorial_panels in skipped_optional_modules, got {diag['skipped_optional_modules']!r}")
        if avail.get("viz_available") is not False:
            raise AssertionError(f"base profile expected availability.viz_available=False, got {avail!r}")
        for row in diag["entries"]:
            if row["name"] in expected_unavail:
                assert row["available"] is False and row["optional_extra"] == "viz"
            else:
                assert row["available"] is True, f"core entry unexpectedly unavailable: {row!r}"
    else:
        if not has_mpl:
            raise AssertionError("viz profile requires matplotlib to be installed")
        if unavail_names:
            raise AssertionError(f"viz profile expected empty unavailable_optional_exports, got {diag['unavailable_optional_exports']!r}")
        if diag["skipped_optional_modules"]:
            raise AssertionError(f"viz profile expected empty skipped_optional_modules, got {diag['skipped_optional_modules']!r}")
        if avail.get("viz_available") is not True:
            raise AssertionError(f"viz profile expected availability.viz_available=True, got {avail!r}")
        for row in diag["entries"]:
            assert row["available"] is True, f"viz profile entry unavailable: {row!r}"

    return resolved_profile


def run_consumer_workflows(
    *,
    require_site_packages: bool = True,
    forbid_repo_root: str | None = None,
    install_profile: str = "auto",
) -> dict[str, Any]:
    """Execute representative consumer workflows against the active ``jaxfne`` package."""
    import jax.numpy as jnp
    import jaxfne as jtfne
    import numpy as np
    from jaxfne import agent
    from jaxfne.analysis.field_spectral import decompose_extracellular_power_4comp
    from jaxfne.fields.ephaptic import disc_potential_matrix, kirchhoff_planar_source_matrix
    from jaxfne.fields.probes import (
        CalibrationTransform,
        EPISTEMIC_CALIBRATED,
        EPISTEMIC_RELATIVE_PROXY,
        EpistemicRefusal,
        apply_calibration,
    )
    from jaxfne.fields.solvers import experimental_poisson_1d
    from jaxfne.multiscale.pkpd import (
        CompartmentPKParams,
        allosteric_modulation,
        hill_occupancy,
        step_compartment_pk,
    )
    from jaxfne.public_surface import (
        PUBLIC_EXPORTS,
        _is_jaxfne_owned,
        capability_catalog_diagnostics,
        discover_capabilities,
    )

    isolation = check_distribution_isolation(
        jaxfne_file=jtfne.__file__,
        require_site_packages=require_site_packages,
        forbid_repo_root=forbid_repo_root,
    )

    # 1. Capability discovery & ownership
    diag = capability_catalog_diagnostics(include_advanced=True)
    resolved_profile = check_install_profile_diagnostics(diag, install_profile=install_profile)
    entries = diag["entries"]
    assert len(PUBLIC_EXPORTS) >= 209
    assert len(PUBLIC_EXPORTS) == len(set(PUBLIC_EXPORTS))
    assert set(jtfne.__all__) == set(PUBLIC_EXPORTS)
    assert discover_capabilities("poisson")
    for row in entries:
        if not row["root_export"] and row.get("available", True):
            import importlib
            mod = importlib.import_module(row["module"]) if row["module"] else jtfne
            obj = getattr(mod, row["name"], None)
            if obj is not None:
                assert _is_jaxfne_owned(obj), f"external leak: {row['name']}"
    if resolved_profile == "viz":
        assert callable(jtfne.plot_raster)
        assert callable(jtfne.plot_spectrolaminar_suite)
        assert callable(jtfne.plot_stdp_adaptation_suite)
        assert callable(jtfne.visualize)

    # 2. Core simulation + joint epistemic/unit/calibration observation
    cfg = (
        jtfne.configuration()
        .network(name="V1", kind="cortical_column", n=8, cell_types={"E": 0.75, "PV": 0.25})
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann", gauge="mean_zero")
        .probe(name="p", modes=["spikes", "V_m", "CSD", "LFP"])
    )
    run = agent.simulate(cfg, duration_ms=10.0, dt_ms=0.5, seed=0)
    info = agent.inspect(run)
    assert info["n_neurons"] == 8
    assert agent.verify(run, "finite")["verdict"] == "PASS"
    assert agent.verify(run, "time_identity")["verdict"] == "PASS"

    obs_vm = agent.observe(run, "V_m")
    assert obs_vm.units == "mV" and obs_vm.level == "NATIVE_UNCALIBRATED" and obs_vm.calibration is None
    assert np.all(np.isfinite(obs_vm.values))

    obs_lfp_proxy = agent.observe(run, "lfp_proxy")
    assert obs_lfp_proxy.units == "relative" and obs_lfp_proxy.level == EPISTEMIC_RELATIVE_PROXY
    assert obs_lfp_proxy.calibration is None

    raw_lfp = np.asarray(run.signals.field.lfp_proxy)
    tx = CalibrationTransform(
        units="uV",
        conductivity=0.33,
        distance=100.0,
        target_level=EPISTEMIC_CALIBRATED,
        declared_by="wheel_qual",
        scale=1e3,
    )
    fld_cal = apply_calibration(run.signals.field, tx)
    run_cal = dataclasses.replace(run, signals=dataclasses.replace(run.signals, field=fld_cal))
    obs_lfp_cal = agent.observe(run_cal, "lfp_proxy")
    assert obs_lfp_cal.units == "uV" and obs_lfp_cal.level == EPISTEMIC_CALIBRATED
    assert obs_lfp_cal.calibration is fld_cal.calibration
    assert np.allclose(obs_lfp_cal.values, raw_lfp * 1e3, rtol=1e-6, atol=1e-12)
    obs_csd_uncal = agent.observe(run_cal, "csd_proxy")
    assert obs_csd_uncal.units == "relative" and obs_csd_uncal.level == EPISTEMIC_RELATIVE_PROXY
    assert obs_csd_uncal.calibration is None

    refused = False
    try:
        dataclasses.replace(run.signals.field, epistemic_level=EPISTEMIC_CALIBRATED)
    except EpistemicRefusal:
        refused = True
    assert refused, "EpistemicRefusal was not raised on uncalibrated relabeling"

    # 3. Multiscale PK/PD
    pk_params = CompartmentPKParams(
        rate_matrix_per_s=jnp.array([[-0.1]]),
        input_scale=1.0,
        k_e0_per_s=0.2,
        volumes_L=jnp.array([1.0]),
    )
    pk_state = jnp.array([2.0, 0.0])
    next_state, ce = step_compartment_pk(pk_state, jnp.array(0.0), dt_s=0.5, params=pk_params)
    occ = hill_occupancy(jnp.array([0.5, 2.0]), ec50=1.0, hill_n=1.5)
    # B4 explicit gradient semantics at c_e == 0
    import jax
    import jaxfne as _jf_root
    from jaxfne.emitters_lif import _safe_int_dot_sum
    if not callable(getattr(_jf_root, "optax_adamw", None)):
        raise AssertionError("jaxfne.optax_adamw missing or non-callable from root package")
    g_one = float(jax.grad(lambda c: hill_occupancy(c, ec50=2.0, hill_n=1.0, grad_mode="exact"))(jnp.asarray(0.0, dtype=jnp.float32)))
    if abs(g_one - 0.5) > 1e-5:
        raise AssertionError(f"Expected exact d/dc(0+)=0.5 for hill_n=1.0, got {g_one}")
    g_cusp = float(jax.grad(lambda c: hill_occupancy(c, ec50=1.5, hill_n=0.5, grad_mode="exact"))(jnp.asarray(0.0, dtype=jnp.float32)))
    if not (bool(jnp.isinf(g_cusp)) and g_cusp > 0.0):
        raise AssertionError(f"Expected +inf exact cusp derivative at c=0, hill_n=0.5, got {g_cusp}")
    g_reg = float(jax.grad(lambda c: hill_occupancy(c, ec50=1.5, hill_n=0.5, grad_mode="regularized", c_eps=1e-3))(jnp.asarray(0.0, dtype=jnp.float32)))
    if not bool(jnp.isfinite(g_reg)):
        raise AssertionError(f"Non-finite regularized hill_occupancy grad at c=0, hill_n=0.5: {g_reg}")
    g_sur = float(jax.grad(lambda c: hill_occupancy(c, ec50=1.5, hill_n=0.5, grad_mode="surrogate_zero"))(jnp.asarray(0.0, dtype=jnp.float32)))
    if g_sur != 0.0:
        raise AssertionError(f"Expected 0.0 surrogate_zero grad at c=0, hill_n=0.5, got {g_sur}")
    # B5 non-silent JIT overflow sentinel (-1) and return_overflow=True
    s_ovf = jnp.array([2**30, 2**30], dtype=jnp.int32)
    d_ovf = jnp.array([1, 1], dtype=jnp.int32)
    c_ovf, ovf_flag = jax.jit(lambda s, d: _safe_int_dot_sum(s, d, return_overflow=True))(s_ovf, d_ovf)
    if int(c_ovf) != -1 or not bool(ovf_flag):
        raise AssertionError(f"Expected (-1, True) JIT overflow sentinel, got ({int(c_ovf)}, {bool(ovf_flag)})")
    # Bundled consumer skills & agent.capability_catalog alias (zero checkout dependency)
    import jaxfne.agent as j_agent
    from jaxfne.public_surface import list_bundled_skills, read_bundled_skill
    bundled_skills = list_bundled_skills()
    for required_skill in (
        "jaxfne-core",
        "jaxfne-workflow",
        "jaxfne-model",
        "jaxfne-network",
        "jaxfne-state",
        "jaxfne-plasticity",
        "jaxfne-fields",
        "jaxfne-simulate",
        "jaxfne-inspect",
        "jaxfne-verify",
    ):
        if required_skill not in bundled_skills:
            raise AssertionError(f"Missing bundled consumer skill: {required_skill} (got {bundled_skills})")
    wf_text = read_bundled_skill("jaxfne-workflow")
    if "CONSUMER QUICK PIPELINE" not in wf_text:
        raise AssertionError("Bundled jaxfne-workflow skill missing consumer quick pipeline section")
    assert len(j_agent.capability_catalog()) == len(entries)
    g_mod = allosteric_modulation(1.0, occ, gain=1.0)
    assert bool(jnp.all(jnp.isfinite(next_state)) and jnp.isfinite(ce))
    assert bool(jnp.all(jnp.isfinite(g_mod)) and g_mod[1] > g_mod[0] > 1.0)

    # 4. Fields & spectral
    _, _, compat = experimental_poisson_1d(jnp.array([1.0, -1.0, 0.5, -0.5]), conductivity=0.3, dx=1.0)
    _, _, incompat = experimental_poisson_1d(jnp.array([1.0, 1.0, 1.0, 1.0]), conductivity=0.3, dx=1.0)
    assert compat["convergence_status"] == "converged"
    assert incompat["convergence_status"] == "failed"
    assert incompat["failure_reason"] == "incompatible_source"

    phi_contrib = jnp.ones((2, 2, 3, 2, 4, 2), dtype=jnp.complex64)
    decomp = decompose_extracellular_power_4comp(phi_contrib)
    assert float(decomp["max_rel_closure_err"]) < 1e-5
    kw = kirchhoff_planar_source_matrix(jnp.array([[1.0, -1.0], [0.5, -0.5]]))
    assert kw.shape == (2, 2)
    eph = disc_potential_matrix(jnp.array([0.0, 100.0]), 10.0, jnp.array([0.0, 100.0]), sigma_s_per_m=0.33)
    assert eph.shape == (2, 2) and bool(jnp.all(jnp.isfinite(eph)))

    return {
        "status": "PASS",
        "version": jtfne.__version__,
        "install_profile": resolved_profile,
        "isolation": isolation,
        "catalog_count": len(entries),
        "availability": diag["availability"],
        "unavailable_optional_exports": diag["unavailable_optional_exports"],
        "skipped_optional_modules": diag["skipped_optional_modules"],
        "obs_vm_units": obs_vm.units,
        "obs_lfp_cal_units": obs_lfp_cal.units,
        "poisson_compat_status": compat["convergence_status"],
        "poisson_incompat_status": incompat["convergence_status"],
        "poisson_incompat_reason": incompat["failure_reason"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-site-packages", action="store_true", default=True)
    parser.add_argument("--no-require-site-packages", dest="require_site_packages", action="store_false")
    parser.add_argument("--forbid-repo-root", default=None)
    parser.add_argument("--install-profile", choices=("auto", "base", "viz"), default="auto")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(argv)

    result = run_consumer_workflows(
        require_site_packages=args.require_site_packages,
        forbid_repo_root=args.forbid_repo_root,
        install_profile=args.install_profile,
    )
    payload = json.dumps(result, indent=2)
    if args.json_out:
        Path(args.json_out).write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
