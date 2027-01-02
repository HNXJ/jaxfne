#!/usr/bin/env python3
"""Reproducible benchmark harness for the paper's seven stored JSON schemas.

Covers:
  - ``core``: ``phase2_benchmarks.json`` / ``baseline_0b5a5556.json`` schema
  - ``hh_multi``: ``phase2_hh_multi.json`` / ``baseline_hh_multi.json`` schema
  - ``phase_b_cpu`` / ``phase_b_gpu``: ``phase_b_cpu.json`` / ``phase_b_gpu.json`` schema
  - ``closure``: ``phase_b_closure_qual.json`` schema
  - ``all``: runs ``core``, ``hh_multi``, ``closure``, ``phase_b_cpu``, and
    ``phase_b_gpu`` (when a GPU device is present)

Output never defaults to or overwrites ``paper/source_to_field/data/``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import platform
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
STORED_DATA_DIR = Path(__file__).resolve().parent / "data"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def _ensure_repo_jaxfne() -> Any:
    """Import jaxfne and assert it resolved to this checkout, not site-packages."""
    import jaxfne

    jf_file = getattr(jaxfne, "__file__", None)
    if jf_file is None or "site-packages" in jf_file or "dist-packages" in jf_file:
        raise RuntimeError(
            f"P-025: expected the repo jaxfne on sys.path, not site-packages ({jf_file!r})"
        )
    return jaxfne


def _block_ready(value: Any) -> Any:
    """Synchronize every JAX array inside an arbitrary pytree, dict, or sequence."""
    import jax

    jax.tree_util.tree_map(
        lambda leaf: jax.block_until_ready(leaf) if isinstance(leaf, jax.Array) else leaf,
        value,
    )
    return value


def _sanitize_nonfinite(value: Any) -> Any:
    """Convert non-finite floats to explicit string tokens when fallback JSON is requested."""
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        if math.isnan(value):
            return "NaN"
        return "Infinity" if value > 0 else "-Infinity"
    if isinstance(value, dict):
        return {k: _sanitize_nonfinite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_nonfinite(v) for v in value]
    return value


def _atomic_write_json(path: Path, payload: Any, *, allow_nonfinite: bool = False) -> None:
    """Write UTF-8 JSON atomically via a same-directory temp file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    except ValueError:
        if not allow_nonfinite:
            raise
        text = json.dumps(_sanitize_nonfinite(payload), indent=2, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _resolve_out_dir(raw_out_dir: str | None) -> Path:
    """Resolve output directory and refuse writing inside stored paper data."""
    candidate = (
        Path(tempfile.gettempdir()) / "jaxfne_paper_benchmarks"
        if raw_out_dir is None
        else Path(raw_out_dir).expanduser()
    )
    out_dir = candidate.resolve()
    stored = STORED_DATA_DIR.resolve()
    if out_dir == stored or stored in out_dir.parents:
        raise ValueError(
            f"Refusing to write benchmark output inside stored paper data directory: {stored}"
        )
    return out_dir


def _git_info() -> dict[str, Any]:
    """Return full/short HEAD SHA and dirty status from REPO_ROOT."""
    try:
        full_sha = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        ).stdout.strip()
        short_sha = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short=8", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        ).stdout
        return {
            "git_sha": full_sha,
            "git_sha_short": short_sha,
            "dirty": bool(status.strip()),
        }
    except (OSError, subprocess.SubprocessError):
        return {"git_sha": "unknown", "git_sha_short": "unknown", "dirty": None}


def _collect_provenance(*, repeats: int, smoke: bool, device: Any | None = None) -> dict[str, Any]:
    """Collect reproducibility metadata for every benchmark JSON output."""
    import jax

    jf = _ensure_repo_jaxfne()
    dev = device if device is not None else jax.devices()[0]
    mp = getattr(jax.config, "jax_default_matmul_precision", None)
    matmul_precision = (
        str(mp) if mp is not None else os.environ.get("JAX_DEFAULT_MATMUL_PRECISION", "default")
    )
    git_meta = _git_info()
    return {
        "git_sha": git_meta["git_sha"],
        "git_sha_short": git_meta["git_sha_short"],
        "dirty": git_meta["dirty"],
        "jax_version": jax.__version__,
        "jaxfne_version": getattr(jf, "__version__", "unknown"),
        "python_version": platform.python_version(),
        "device": str(dev),
        "backend": str(dev.platform),
        "x64_enabled": bool(jax.config.jax_enable_x64),
        "matmul_precision": matmul_precision,
        "repeats": int(repeats),
        "smoke": bool(smoke),
    }


def _validate_repeats(repeats: int, *, smoke: bool) -> int:
    """Enforce >= 3 warm repeats by default; allow 1-2 with warning or --smoke."""
    if repeats < 1:
        raise ValueError(f"--repeats must be >= 1, got {repeats}")
    if repeats < 3 and not smoke:
        print(
            f"WARNING: --repeats={repeats} is below the recommended minimum of 3 warm runs",
            file=sys.stderr,
        )
    return int(repeats)


def _time_cold_and_warm(fn: Any, *, repeats: int) -> dict[str, Any]:
    """Time cold (compile+first) and ``repeats`` warm runs with unconditional sync."""
    import numpy as np

    t0 = time.perf_counter()
    _block_ready(fn())
    cold_s = time.perf_counter() - t0
    runs: list[float] = []
    for _ in range(repeats):
        t1 = time.perf_counter()
        _block_ready(fn())
        runs.append(round(time.perf_counter() - t1, 4))
    return {
        "cold_s": round(cold_s, 4),
        "warm_med_s": round(float(np.median(runs)), 4),
        "warm_runs_s": runs,
    }


def _tree_info() -> dict[str, int] | None:
    """Load tracked-tree summary via scripts/check_tree_size.py if available."""
    gate_path = REPO_ROOT / "scripts" / "check_tree_size.py"
    if not gate_path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("check_tree_size", gate_path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _, info = mod.check_tree(REPO_ROOT)
    return {
        "files": int(info["files"]),
        "total": int(info["total"]),
        "budget": int(info["budget"]),
        "over_cap": int(info["over_cap"]),
        "violations": int(info["violations"]),
    }


def _worker_has_gpu() -> dict[str, bool]:
    """Probe GPU visibility in an isolated child process so parent never grabs CUDA."""
    import jax

    try:
        devs = jax.devices("gpu")
    except RuntimeError:
        return {"has_gpu": False}
    return {"has_gpu": any(d.platform == "gpu" for d in devs)}


def _has_gpu_device() -> bool:
    """Return True if a GPU device is available without initializing CUDA in parent."""
    if os.environ.get("JAX_PLATFORMS", "").strip().lower() == "cpu":
        return False
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker-has-gpu"]
    try:
        proc = subprocess.run(
            cmd,
            env=_subprocess_env("gpu"),
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        return bool(json.loads(proc.stdout.strip())["has_gpu"])
    except (OSError, subprocess.SubprocessError, ValueError, KeyError):
        return False


def _subprocess_env(device: str) -> dict[str, str]:
    """Build sanitized subprocess environment for isolated CPU or GPU workers."""
    env = dict(os.environ)
    env["TMPDIR"] = os.environ.get("TMPDIR", tempfile.gettempdir())
    if device == "cpu":
        env["JAX_PLATFORMS"] = "cpu"
        env.pop("XLA_PYTHON_CLIENT_PREALLOCATE", None)
    else:
        env.pop("JAX_PLATFORMS", None)
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    return env


def _build_adex_network_workload(n: int = 4000, n_edges: int = 80000, seed: int = 0) -> dict[str, Any]:
    """Build the reproducible E/PV AdEx/AdEx2Comp sparse network benchmark workload."""
    import jax.numpy as jnp
    import numpy as np
    from jaxfne.emitters_adex import make_adex_params
    from jaxfne.emitters_adex2comp import make_adex2comp_matched_params

    rng = np.random.default_rng(seed)
    n_exc = max(1, int(0.8 * n))
    labels = ["E"] * n_exc + ["PV"] * (n - n_exc)
    base = make_adex_params(labels)
    p2c = make_adex2comp_matched_params(base, alpha_soma=0.5, g_c_nS=10.0)
    pre = rng.integers(0, n, size=n_edges, dtype=np.int32)
    post = rng.integers(0, n, size=n_edges, dtype=np.int32)
    weight = rng.uniform(0.05, 0.3, size=n_edges).astype(np.float32)
    rec = rng.integers(0, 2, size=n_edges, dtype=np.int32)
    comp = rec.copy()
    delay = rng.integers(5, 25, size=n_edges, dtype=np.int32)
    group_masks = np.zeros((2, n), dtype=bool)
    group_masks[0, :n_exc] = True
    group_masks[1, n_exc:] = True
    ext_targets = np.arange(0, n, max(1, min(4, n)), dtype=np.int32)
    return {
        "base": base,
        "p2c": p2c,
        "pre": jnp.asarray(pre),
        "post": jnp.asarray(post),
        "weight": jnp.asarray(weight),
        "rec": jnp.asarray(rec),
        "comp": jnp.asarray(comp),
        "delay": jnp.asarray(delay),
        "group_masks": jnp.asarray(group_masks),
        "ext_targets": jnp.asarray(ext_targets),
    }


def _safe_ratio(num: float, den: float) -> float | None:
    if den <= 0.0:
        return None
    return round(num / den, 3)


def run_core(*, repeats: int = 3, smoke: bool = False) -> dict[str, Any]:
    """Run all 8 core benchmarks matching phase2_benchmarks.json / baseline_0b5a5556.json."""
    _ensure_repo_jaxfne()
    import jax
    import jax.numpy as jnp
    import jaxfne as jf
    import numpy as np
    from jaxfne.emitters import EdgeList, IzhikevichParams, simulate_edge_recurrent_izhikevich
    from jaxfne.emitters_adex2comp import make_adex2comp_explicit_params, simulate_adex2comp
    from jaxfne.emitters_jansen_rit import simulate_jansen_rit
    from jaxfne.emitters_rate import make_rate_params, simulate_rate_edge
    from jaxfne.fields.solvers import experimental_poisson_1d

    dev = jax.devices()[0]
    benchmarks: dict[str, Any] = {}

    # 1-3. 1D Poisson solver scaling
    poisson_sizes = (
        (("poisson_1d_N41", 17), ("poisson_1d_N256", 33), ("poisson_1d_N1024", 65))
        if smoke
        else (("poisson_1d_N41", 41), ("poisson_1d_N256", 256), ("poisson_1d_N1024", 1024))
    )
    for key, n_pts in poisson_sizes:
        src = np.sin(np.linspace(0.0, np.pi, n_pts, dtype=np.float32))
        src = src - np.mean(src)
        benchmarks[key] = _time_cold_and_warm(
            lambda s=src: experimental_poisson_1d(s, 1.0, 0.05, precision="float32")[0],
            repeats=repeats,
        )

    # 4. Jansen-Rit neural mass column (explicitly synchronized)
    jr_steps = 20 if smoke else 1000
    jr_drive = np.full((jr_steps,), 220.0, dtype=np.float64)
    benchmarks["jansen_rit_1000"] = _time_cold_and_warm(
        lambda: simulate_jansen_rit(
            3.25,
            22.0,
            100.0,
            50.0,
            135.0,
            108.0,
            33.75,
            33.75,
            2.5,
            6.0,
            0.56,
            1e-4,
            jr_steps,
            jr_drive,
        ),
        repeats=repeats,
    )

    # 5. Rate network (explicitly synchronized)
    rate_n = 8 if smoke else 32
    rate_steps = 20 if smoke else 2000
    rate_params = make_rate_params(["E"] * rate_n)
    rate_pre = np.arange(rate_n, dtype=np.int32)
    rate_post = np.roll(rate_pre, -1)
    rate_weight = np.full((rate_n,), 0.1, dtype=np.float64)
    rate_delay = np.ones((rate_n,), dtype=np.int32)
    rate_drive = np.full((rate_n,), 5.0, dtype=np.float64)
    benchmarks["rate_N32_2000"] = _time_cold_and_warm(
        lambda: simulate_rate_edge(
            rate_params,
            n_steps=rate_steps,
            dt_ms=0.1,
            edge_pre=rate_pre,
            edge_post=rate_post,
            edge_weight=rate_weight,
            edge_delay_steps=rate_delay,
            drive=rate_drive,
            seed=0,
        ),
        repeats=repeats,
    )

    # 6. AdEx2Comp group-mask streaming
    gm_n = 16 if smoke else 512
    gm_groups = 2 if smoke else 8
    gm_steps = 10 if smoke else 500
    gm_p2c = make_adex2comp_explicit_params(
        ["E"] * gm_n,
        Cs_pF=200.0,
        Cd_pF=100.0,
        gLs_nS=10.0,
        gLd_nS=5.0,
        gc_nS=20.0,
    )
    group_size = gm_n // gm_groups
    gm_masks = np.stack([(np.arange(gm_n) // group_size) == g_idx for g_idx in range(gm_groups)])
    gm_masks_j = jnp.asarray(gm_masks)
    benchmarks["adex2comp_gm_N512_G8_500"] = _time_cold_and_warm(
        lambda: simulate_adex2comp(
            gm_p2c,
            decay="exp",
            n_steps=gm_steps,
            dt_ms=0.1,
            group_masks=gm_masks_j,
        ),
        repeats=repeats,
    )

    # 7. Sparse edge-list Izhikevich network
    izh_n = 16 if smoke else 128
    izh_e = 32 if smoke else 1024
    izh_steps = 10 if smoke else 500
    rng_izh = np.random.default_rng(0)
    izh_params = IzhikevichParams(
        a=jnp.full((izh_n,), 0.02, dtype=jnp.float32),
        b=jnp.full((izh_n,), 0.2, dtype=jnp.float32),
        c=jnp.full((izh_n,), -65.0, dtype=jnp.float32),
        d=jnp.full((izh_n,), 8.0, dtype=jnp.float32),
        v0=jnp.full((izh_n,), -50.0, dtype=jnp.float32),
        u0=jnp.full((izh_n,), -14.0, dtype=jnp.float32),
        drive=jnp.full((izh_n,), 15.0, dtype=jnp.float32),
        sign=jnp.ones((izh_n,), dtype=jnp.float32),
        W=jnp.zeros((izh_n, izh_n), dtype=jnp.float32),
        source_scale=jnp.ones((izh_n,), dtype=jnp.float32),
        labels=("E",) * izh_n,
    )
    izh_edges = EdgeList(
        pre=jnp.asarray(rng_izh.integers(0, izh_n, size=izh_e, dtype=np.int32)),
        post=jnp.asarray(rng_izh.integers(0, izh_n, size=izh_e, dtype=np.int32)),
        weight=jnp.full((izh_e,), 0.05, dtype=jnp.float32),
        receptor_index=jnp.zeros((izh_e,), dtype=jnp.int32),
        tau_ms=jnp.full((izh_e,), 5.0, dtype=jnp.float32),
    )
    izh_key = jax.random.PRNGKey(0)
    benchmarks["izhikevich_edge_N128_E1024_500"] = _time_cold_and_warm(
        lambda: simulate_edge_recurrent_izhikevich(
            izh_params,
            izh_edges,
            n_steps=izh_steps,
            dt_ms=0.5,
            key=izh_key,
        ),
        repeats=repeats,
    )

    # 8. Model.tune() with GSDR reference
    tune_n = 8 if smoke else 20
    tune_steps = 1 if smoke else 4
    tune_dur = 10.0 if smoke else 50.0
    tune_dt = 1.0 if smoke else 0.5
    cfg = (
        jf.Configuration()
        .network(name="V1", n=tune_n, cell_types={"E": 1.0})
        .field(name="lfp_proxy", kind="laminar_proxy")
        .probes(["lfp"], n_contacts=4)
        .runtime(seed=0)
    )
    m_tune = jf.construct(cfg)
    obj_tune = jf.objective().loss("rate_loss", target=5.0, metric="spike_rate_hz_mean")
    t_tune = time.perf_counter()
    m_tune.tune(
        obj_tune,
        optimizer=jf.gsdr(),
        steps=tune_steps,
        simulation=jf.Simulation(duration_ms=tune_dur, dt_ms=tune_dt),
    )
    benchmarks["model_tune_izh_N20_4steps"] = {"wall_s": round(time.perf_counter() - t_tune, 4)}

    prov = _collect_provenance(repeats=repeats, smoke=smoke, device=dev)
    return {
        "sha": prov["git_sha_short"],
        "backend": prov["backend"],
        "tree": _tree_info(),
        "benchmarks": benchmarks,
        "provenance": prov,
    }


def run_hh_multi(*, repeats: int = 3, smoke: bool = False) -> list[dict[str, Any]]:
    """Run multi-compartment HH benchmarks matching phase2_hh_multi.json schema."""
    _ensure_repo_jaxfne()
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jaxfne.emitters_hh import HHMorphology, make_hh_params, simulate_hh

    dev = jax.devices()[0]
    prov = _collect_provenance(repeats=repeats, smoke=smoke, device=dev)
    n_cells = 4 if smoke else 16
    n_steps = 10 if smoke else 200
    c_values = (2, 4) if smoke else (8, 32)
    params = make_hh_params(["E"] * n_cells)
    i_ext = jnp.full((n_cells,), 10.0, dtype=jnp.float32)

    rows: list[dict[str, Any]] = []
    for c_cnt in c_values:
        parents = tuple([-1] + [(k - 1) // 2 for k in range(1, c_cnt)])
        morph = HHMorphology(
            parents=parents,
            length_um=(20.0,) * c_cnt,
            radius_um=(1.5,) * c_cnt,
            ra_ohmcm=5000.0,
        )

        def _run(m: HHMorphology = morph) -> dict[str, Any]:
            return simulate_hh(
                params,
                n_steps=n_steps,
                dt_ms=0.05,
                morphology=m,
                I_ext=i_ext,
                record_v=True,
            )

        t0 = time.perf_counter()
        out = _block_ready(_run())
        cold_s = time.perf_counter() - t0
        warm_runs: list[float] = []
        for _ in range(repeats):
            t1 = time.perf_counter()
            out = _block_ready(_run())
            warm_runs.append(time.perf_counter() - t1)
        rows.append(
            {
                "C": c_cnt,
                "N": n_cells,
                "n_steps": n_steps,
                "backend": prov["backend"],
                "cold_s": cold_s,
                "warm_s": float(np.median(warm_runs)),
                "warm_runs_s": warm_runs,
                "v_final_mean": float(jnp.mean(out["v"])),
                "provenance": prov,
            }
        )
    return rows


def run_phase_b(device_mode: str, *, repeats: int = 3, smoke: bool = False) -> dict[str, Any]:
    """Run AdEx/AdEx2Comp scaling benchmark matching phase_b_{cpu,gpu}.json schema."""
    _ensure_repo_jaxfne()
    import jax
    import numpy as np
    from jaxfne.emitters_adex import simulate_adex
    from jaxfne.emitters_adex2comp import simulate_adex2comp

    devs = jax.devices()
    default_backend = jax.default_backend()
    if default_backend != device_mode or not devs or devs[0].platform != device_mode:
        raise RuntimeError(
            f"Expected {device_mode.upper()} backend/device for phase_b_{device_mode}, "
            f"got default_backend={default_backend!r}, devices={devs}"
        )
    dev = devs[0]

    n_cells = 16 if smoke else 4000
    n_edges = 64 if smoke else 80000
    n_steps = 20 if smoke else 10000
    dt_ms = 0.1
    t_s = round((n_steps * dt_ms) / 1000.0, 6)
    wl = _build_adex_network_workload(n=n_cells, n_edges=n_edges, seed=0)

    def _time_fn(fn: Any) -> dict[str, Any]:
        t0 = time.perf_counter()
        _block_ready(fn())
        compile_plus_first_s = time.perf_counter() - t0
        runs: list[float] = []
        for _ in range(repeats):
            t1 = time.perf_counter()
            _block_ready(fn())
            runs.append(time.perf_counter() - t1)
        return {
            "compile_plus_first_s": round(compile_plus_first_s, 4),
            "steady_median_s": round(float(np.median(runs)), 4),
            "steady_runs_s": [round(r, 4) for r in runs],
        }

    common_ext = dict(
        n_steps=n_steps,
        dt_ms=dt_ms,
        edge_pre=wl["pre"],
        edge_post=wl["post"],
        edge_weight_nS=wl["weight"],
        edge_receptor=wl["rec"],
        edge_delay_steps=wl["delay"],
        receptor_reversal_mV=(0.0, -80.0),
        receptor_tau_ms=(5.0, 10.0),
        decay="exp",
        ext_targets=wl["ext_targets"],
        ext_lambda=1.5,
        ext_weight_nS=2.0,
        ext_receptor=0,
        ext_delay_steps=10,
        key=jax.random.PRNGKey(0),
        edge_delivery="event",
    )

    adex_spikes = _time_fn(lambda: simulate_adex(wl["base"], **common_ext, record_v=False)["spikes"])
    adex2comp_spikes = _time_fn(
        lambda: simulate_adex2comp(
            wl["p2c"], edge_compartment=wl["comp"], **common_ext, record_v=False
        )["spikes"]
    )
    adex2comp_stream = _time_fn(
        lambda: simulate_adex2comp(
            wl["p2c"],
            edge_compartment=wl["comp"],
            group_masks=wl["group_masks"],
            **common_ext,
            record_v=False,
        )["i_ax_solved_sum_pA"]
    )
    adex_rec = _time_fn(lambda: simulate_adex(wl["base"], **common_ext, record_v=True)["V_mV"])
    adex2comp_rec = _time_fn(
        lambda: simulate_adex2comp(
            wl["p2c"], edge_compartment=wl["comp"], **common_ext, record_v=True
        )["V_s_mV"]
    )

    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    gpu_mem = None
    if device_mode == "gpu":
        stats = dev.memory_stats()
        if stats:
            gpu_mem = {k: int(v) for k, v in stats.items() if "bytes" in k}

    prov = _collect_provenance(repeats=repeats, smoke=smoke, device=dev)
    return {
        "mode": device_mode,
        "device": str(dev),
        "N": n_cells,
        "n_edges": n_edges,
        "T_s": t_s,
        "dt_ms": dt_ms,
        "n_steps": n_steps,
        "spikes_only": {
            "adex": adex_spikes,
            "adex2comp": adex2comp_spikes,
            "steady_ratio_adex2comp_over_adex": _safe_ratio(
                adex2comp_spikes["steady_median_s"], adex_spikes["steady_median_s"]
            ),
        },
        "adex2comp_group_masks_streaming": adex2comp_stream,
        "record_v": {
            "adex": adex_rec,
            "adex2comp": adex2comp_rec,
            "steady_ratio_adex2comp_over_adex": _safe_ratio(
                adex2comp_rec["steady_median_s"], adex_rec["steady_median_s"]
            ),
        },
        "peak_rss_mb": round(rss_mb, 2),
        "gpu_memory_stats": gpu_mem,
        "provenance": prov,
    }


def _read_proc_status_mib() -> dict[str, float]:
    """Read Linux /proc/self/status memory watermarks in MiB when available."""
    status_path = Path("/proc/self/status")
    out: dict[str, float] = {}
    if not status_path.is_file():
        return out
    for line in status_path.read_text(encoding="utf-8").splitlines():
        if line.startswith(("VmHWM:", "VmRSS:", "VmPeak:")):
            key, val = line.split(":", 1)
            out[key] = float(val.strip().split()[0]) / 1024.0
    return out


def measure_ocma_cancellation() -> list[dict[str, Any]]:
    """Compare naive subtraction vs cancellation-free axial current across regimes."""
    _ensure_repo_jaxfne()
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jaxfne.emitters_adex2comp import adex2comp_step, make_adex2comp_explicit_params

    rows: list[dict[str, Any]] = []
    cases = (
        ("active_subthresh", -65.0, -66.0, 0, 0.0),
        ("refractory", -60.0, -58.0, 3, 0.0),
        ("spike", -52.0, -62.0, 0, 10000.0),
    )
    for gc in (20.0, 1000.0, 1e6):
        for regime, vs0, vd0, ref0, ies0 in cases:
            with jax.enable_x64(True):
                p64 = make_adex2comp_explicit_params(
                    ("E",),
                    Cs_pF=200.0,
                    Cd_pF=200.0,
                    gLs_nS=10.0,
                    gLd_nS=10.0,
                    gc_nS=gc,
                    ELs_mV=-70.0,
                    ELd_mV=-70.0,
                    gL_exp_nS=10.0,
                )
                _, _, d64 = adex2comp_step(
                    (
                        jnp.asarray([vs0], jnp.float64),
                        jnp.asarray([vd0], jnp.float64),
                        jnp.asarray([0.0], jnp.float64),
                        jnp.asarray([ref0], jnp.int32),
                    ),
                    g_nS=jnp.asarray([[5.0, 2.0]], jnp.float64),
                    rev_mV=jnp.asarray([0.0, -70.0], jnp.float64),
                    comp_is_dend=jnp.asarray([False, True]),
                    I_ext_s_pA=jnp.asarray([ies0], jnp.float64),
                    I_ext_d_pA=jnp.asarray([0.0], jnp.float64),
                    params=p64,
                    dt_ms=0.1,
                )
                iax_f64 = float(d64["I_ax_solved"][0])

            with jax.enable_x64(False):
                p32 = make_adex2comp_explicit_params(
                    ("E",),
                    Cs_pF=200.0,
                    Cd_pF=200.0,
                    gLs_nS=10.0,
                    gLd_nS=10.0,
                    gc_nS=gc,
                    ELs_mV=-70.0,
                    ELd_mV=-70.0,
                    gL_exp_nS=10.0,
                )
                st32, spk32, d32 = adex2comp_step(
                    (
                        jnp.asarray([vs0], jnp.float32),
                        jnp.asarray([vd0], jnp.float32),
                        jnp.asarray([0.0], jnp.float32),
                        jnp.asarray([ref0], jnp.int32),
                    ),
                    g_nS=jnp.asarray([[5.0, 2.0]], jnp.float32),
                    rev_mV=jnp.asarray([0.0, -70.0], jnp.float32),
                    comp_is_dend=jnp.asarray([False, True]),
                    I_ext_s_pA=jnp.asarray([ies0], jnp.float32),
                    I_ext_d_pA=jnp.asarray([0.0], jnp.float32),
                    params=p32,
                    dt_ms=0.1,
                )
                iax_after_f32 = float(d32["I_ax_solved"][0])
                if ref0 > 0:
                    vs_solved_f32 = float(p32.Vreset_mV[0])
                elif not bool(spk32[0]):
                    vs_solved_f32 = float(st32[0][0])
                else:
                    vs_solved_f32 = float(p32.Vreset_mV[0]) - (
                        float(d32["I_reset_pA"][0]) * 0.1 / float(p32.Cs_pF[0])
                    )
                vd_solved_f32 = float(st32[1][0])
                iax_before_f32 = float(
                    np.float32(gc) * (np.float32(vd_solved_f32) - np.float32(vs_solved_f32))
                )

            denom = max(abs(iax_f64), 1e-12)
            rows.append(
                {
                    "gc_nS": gc,
                    "regime": regime,
                    "I_ax_f64_pA": iax_f64,
                    "naive_f32_abs_err_pA": abs(iax_before_f32 - iax_f64),
                    "naive_f32_rel_err": abs(iax_before_f32 - iax_f64) / denom,
                    "cancelfree_f32_abs_err_pA": abs(iax_after_f32 - iax_f64),
                    "cancelfree_f32_rel_err": abs(iax_after_f32 - iax_f64) / denom,
                }
            )
    return rows


def _worker_kcl(x64: bool) -> dict[str, Any]:
    _ensure_repo_jaxfne()
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jaxfne.emitters_adex2comp import adex2comp_step, make_adex2comp_explicit_params

    dt_ms = 0.1
    with jax.enable_x64(x64):
        dtype = jnp.float64 if x64 else jnp.float32
        np_dtype = np.float64 if x64 else np.float32
        params = make_adex2comp_explicit_params(
            ("E",),
            Cs_pF=140.0,
            Cd_pF=60.0,
            gLs_nS=7.0,
            gLd_nS=3.0,
            gc_nS=12.0,
            ELs_mV=-70.0,
            ELd_mV=-68.0,
            gL_exp_nS=10.0,
        )
        vs = jnp.asarray([-64.0], dtype=dtype)
        vd = jnp.asarray([-58.0], dtype=dtype)
        w = jnp.asarray([5.0], dtype=dtype)
        g = jnp.asarray([[0.5, 1.2]], dtype=dtype)
        rev = jnp.asarray([0.0, 0.0], dtype=dtype)
        st1, _, diag = adex2comp_step(
            (vs, vd, w, jnp.asarray([0])),
            g_nS=g,
            rev_mV=rev,
            comp_is_dend=jnp.asarray([False, True]),
            I_ext_s_pA=jnp.asarray([25.0], dtype=dtype),
            I_ext_d_pA=jnp.asarray([40.0], dtype=dtype),
            params=params,
            dt_ms=dt_ms,
        )
        vs1, vd1 = st1[0][0], st1[1][0]
        i_exp = float(
            params.gL_exp_nS[0]
            * params.Delta_mV[0]
            * jnp.exp((vs[0] - params.VT_mV[0]) / params.Delta_mV[0])
        )
        im_s = float(
            params.Cs_pF[0] * (vs1 - vs[0]) / dt_ms
            + params.gLs_nS[0] * (vs1 - params.ELs_mV[0])
            - i_exp
            + w[0]
            + float(g[0, 0]) * float(vs1)
            - 25.0
        )
        im_d = float(
            params.Cd_pF[0] * (vd1 - vd[0]) / dt_ms
            + params.gLd_nS[0] * (vd1 - params.ELd_mV[0])
            + float(g[0, 1]) * float(vd1)
            - 40.0
        )
        ulp_bound = float(
            (
                float(params.Cs_pF[0]) * abs(float(np.spacing(np_dtype(vs1))))
                + float(params.Cd_pF[0]) * abs(float(np.spacing(np_dtype(vd1))))
            )
            / dt_ms
        )
        return {
            "device": str(jax.devices()[0]),
            "kcl_sum_residual_pA": abs(im_s + im_d),
            "im_s_vs_diag_err_pA": abs(im_s - float(diag["Im_s"][0])),
            "ulp_cap_bound_pA": ulp_bound,
        }


def measure_kcl_4cell() -> dict[str, Any]:
    """Measure KCL residuals in isolated subprocesses across CPU/GPU and f32/f64."""
    script = str(Path(__file__).resolve())
    devices: tuple[str, ...] = ("cpu", "gpu") if _has_gpu_device() else ("cpu",)
    results: dict[str, Any] = {}
    for dev in devices:
        for x64 in (False, True):
            key = f"{dev}_{'f64' if x64 else 'f32'}"
            cmd = [sys.executable, script, "--worker-kcl", "--x64" if x64 else "--f32"]
            proc = subprocess.run(
                cmd,
                env=_subprocess_env(dev),
                capture_output=True,
                text=True,
                check=True,
                timeout=120,
            )
            results[key] = json.loads(proc.stdout.strip())
    if "gpu" not in devices:
        for x64 in (False, True):
            key = f"gpu_{'f64' if x64 else 'f32'}"
            results[key] = {"status": "skipped", "reason": "no gpu device available"}
    return results


def _worker_cl1(repo_path: str, x64: bool, out_npz: str) -> None:
    resolved_repo = Path(repo_path).resolve()
    if not resolved_repo.is_dir():
        raise FileNotFoundError(f"CL1 reference repo directory not found: {resolved_repo}")
    # Ensure the requested repo takes precedence over the default REPO_ROOT insert.
    sys.path.insert(0, str(resolved_repo))
    import jax
    import jax.numpy as jnp
    import jaxfne
    import numpy as np

    jf_path = Path(jaxfne.__file__).resolve()
    if resolved_repo not in jf_path.parents:
        raise RuntimeError(f"Expected jaxfne from {resolved_repo}, got {jf_path}")
    from jaxfne.emitters_adex import make_adex_params
    from jaxfne.emitters_adex2comp import simulate_adex2comp

    with jax.enable_x64(x64):
        rng = np.random.default_rng(7)
        n, n_edges = 400, 8000
        labels = ["E"] * 320 + ["PV"] * 80
        base = make_adex_params(labels)
        pre = jnp.asarray(rng.integers(0, n, size=n_edges, dtype=np.int32))
        post = jnp.asarray(rng.integers(0, n, size=n_edges, dtype=np.int32))
        weight = jnp.asarray(
            rng.uniform(0.05, 0.3, size=n_edges),
            dtype=jnp.float64 if x64 else jnp.float32,
        )
        rec = jnp.asarray(rng.integers(0, 2, size=n_edges, dtype=np.int32))
        delay = jnp.asarray(rng.integers(5, 25, size=n_edges, dtype=np.int32))
        gm = np.zeros((2, n), dtype=bool)
        gm[0, :320] = True
        gm[1, 320:] = True
        ext_t = jnp.asarray(np.arange(0, n, 4, dtype=np.int32))

        res = simulate_adex2comp(
            base,
            n_steps=10000,
            dt_ms=0.1,
            alpha_soma=0.5,
            g_c_nS=20.0,
            receptor_comp=(0, 1),
            ext_comp=0,
            edge_pre=pre,
            edge_post=post,
            edge_weight_nS=weight,
            edge_receptor=rec,
            edge_delay_steps=delay,
            receptor_reversal_mV=(0.0, -80.0),
            receptor_tau_ms=(5.0, 10.0),
            decay="exp",
            group_masks=jnp.asarray(gm),
            ext_targets=ext_t,
            ext_lambda=1.5,
            ext_weight_nS=2.5,
            ext_receptor=0,
            ext_delay_steps=10,
            key=jax.random.PRNGKey(0),
            edge_delivery="event",
        )
        keys = (
            "spikes",
            "v_s_mean_mV",
            "v_d_mean_mV",
            "v_s_std_mV",
            "v_d_std_mV",
            "g_mean_nS",
            "gv_mean",
            "i_syn_sum_pA",
            "i_ax_raw_sum_pA",
            "i_ax_active_sum_pA",
        )
        np.savez(out_npz, **{k: np.asarray(res[k]) for k in keys})


def measure_cl1_t2_parity(cl1_ref_repo: str | None) -> dict[str, Any]:
    """Optionally compare current jaxfne against an external reference checkout."""
    if not cl1_ref_repo:
        return {"status": "skipped", "reason": "no --cl1-ref-repo supplied"}
    import numpy as np

    ref_path = Path(cl1_ref_repo).expanduser().resolve()
    if not ref_path.is_dir():
        raise FileNotFoundError(f"--cl1-ref-repo directory not found: {ref_path}")

    script = str(Path(__file__).resolve())
    keys = (
        "v_s_mean_mV",
        "v_d_mean_mV",
        "v_s_std_mV",
        "v_d_std_mV",
        "g_mean_nS",
        "gv_mean",
        "i_syn_sum_pA",
        "i_ax_raw_sum_pA",
        "i_ax_active_sum_pA",
    )
    out: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="jaxfne_cl1_parity_") as tmp_dir:
        for x64 in (False, True):
            tag = "f64" if x64 else "f32"
            npz_ref = str(Path(tmp_dir) / f"ref_{tag}.npz")
            npz_can = str(Path(tmp_dir) / f"can_{tag}.npz")
            for repo, npz_path in ((str(ref_path), npz_ref), (str(REPO_ROOT), npz_can)):
                cmd = [
                    sys.executable,
                    script,
                    "--worker-cl1",
                    repo,
                    "--x64" if x64 else "--f32",
                    npz_path,
                ]
                subprocess.run(
                    cmd,
                    env=_subprocess_env("cpu"),
                    check=True,
                    timeout=300,
                )
            with np.load(npz_ref) as r_ref, np.load(npz_can) as r_can:
                spk_mismatch = int(np.sum(r_ref["spikes"] != r_can["spikes"]))
                diffs = {k: float(np.max(np.abs(r_can[k] - r_ref[k]))) for k in keys}
                out[tag] = {
                    "total_spikes": int(r_can["spikes"].sum()),
                    "spike_mismatches": spk_mismatch,
                    "max_abs_diffs": diffs,
                }
    return out


def _worker_mem(workload: str, *, smoke: bool = False) -> dict[str, Any]:
    _ensure_repo_jaxfne()
    import jax
    from jaxfne.emitters_adex import simulate_adex
    from jaxfne.emitters_adex2comp import simulate_adex2comp

    n_cells = 16 if smoke else 4000
    n_edges = 64 if smoke else 80000
    n_steps = 20 if smoke else 10000
    wl = _build_adex_network_workload(n=n_cells, n_edges=n_edges, seed=0)
    common = dict(
        n_steps=n_steps,
        dt_ms=0.1,
        edge_pre=wl["pre"],
        edge_post=wl["post"],
        edge_weight_nS=wl["weight"],
        edge_receptor=wl["rec"],
        edge_delay_steps=wl["delay"],
        receptor_reversal_mV=(0.0, -80.0),
        receptor_tau_ms=(5.0, 10.0),
        decay="exp",
        ext_targets=wl["ext_targets"],
        ext_lambda=1.5,
        ext_weight_nS=2.0,
        ext_receptor=0,
        ext_delay_steps=10,
        key=jax.random.PRNGKey(0),
        edge_delivery="event",
    )

    t0 = time.perf_counter()
    if workload == "adex_spikes":
        res = simulate_adex(wl["base"], **common, record_v=False)["spikes"]
    elif workload == "adex2comp_spikes":
        res = simulate_adex2comp(
            wl["p2c"], edge_compartment=wl["comp"], **common, record_v=False
        )["spikes"]
    elif workload == "adex2comp_streaming":
        res = simulate_adex2comp(
            wl["p2c"],
            edge_compartment=wl["comp"],
            group_masks=wl["group_masks"],
            **common,
            record_v=False,
        )["i_ax_solved_sum_pA"]
    elif workload == "adex_record_v":
        res = simulate_adex(wl["base"], **common, record_v=True)["V_mV"]
    elif workload == "adex2comp_record_v":
        res = simulate_adex2comp(
            wl["p2c"], edge_compartment=wl["comp"], **common, record_v=True
        )["V_s_mV"]
    else:
        raise ValueError(f"Unknown memory workload: {workload!r}")
    _block_ready(res)
    wall_s = time.perf_counter() - t0
    proc_mem = _read_proc_status_mib()
    dev0 = jax.devices()[0]
    gpu_peak_mb = None
    if dev0.platform == "gpu":
        stats = dev0.memory_stats()
        if stats and "peak_bytes_in_use" in stats:
            gpu_peak_mb = round(stats["peak_bytes_in_use"] / (1024.0 * 1024.0), 2)
    return {
        "device": str(dev0),
        "wall_compile_plus_run_s": round(wall_s, 4),
        "vm_hwm_mib": round(proc_mem.get("VmHWM", 0.0), 2),
        "vm_rss_mib": round(proc_mem.get("VmRSS", 0.0), 2),
        "gpu_peak_mib": gpu_peak_mb,
    }


def measure_isolated_vmhwm(*, smoke: bool = False) -> dict[str, Any]:
    """Measure isolated-subprocess VmHWM across workloads on CPU (and GPU when present)."""
    script = str(Path(__file__).resolve())
    workloads = (
        "adex_spikes",
        "adex2comp_spikes",
        "adex2comp_streaming",
        "adex_record_v",
        "adex2comp_record_v",
    )
    devices: tuple[str, ...] = ("cpu", "gpu") if _has_gpu_device() else ("cpu",)
    out: dict[str, Any] = {}
    for dev in devices:
        out[dev] = {}
        for wl in workloads:
            cmd = [sys.executable, script, "--worker-mem", wl]
            if smoke:
                cmd.append("--smoke")
            proc = subprocess.run(
                cmd,
                env=_subprocess_env(dev),
                capture_output=True,
                text=True,
                check=True,
                timeout=300,
            )
            out[dev][wl] = json.loads(proc.stdout.strip())
    if "gpu" not in devices:
        out["gpu"] = {"status": "skipped", "reason": "no gpu device available"}
    return out


def run_closure(
    *,
    repeats: int = 3,
    smoke: bool = False,
    cl1_ref_repo: str | None = None,
) -> dict[str, Any]:
    """Run closure qualification matching phase_b_closure_qual.json schema."""
    return {
        "ocma_cancellation": measure_ocma_cancellation(),
        "kcl_4cell": measure_kcl_4cell(),
        "cl1_t2_parity": measure_cl1_t2_parity(cl1_ref_repo),
        "isolated_vmhwm": measure_isolated_vmhwm(smoke=smoke),
        "provenance": _collect_provenance(repeats=repeats, smoke=smoke),
    }


def _run_phase_b_subprocess(
    device_mode: str, out_path: Path, *, repeats: int, smoke: bool
) -> None:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker-phase-b",
        device_mode,
        "--out-path",
        str(out_path),
        "--repeats",
        str(repeats),
    ]
    if smoke:
        cmd.append("--smoke")
    subprocess.run(
        cmd,
        env=_subprocess_env(device_mode),
        check=True,
        timeout=600,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("core", "hh_multi", "phase_b_cpu", "phase_b_gpu", "closure", "all"),
        default="all",
        help="Benchmark suite to run (default: all relevant to the current backend).",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Output directory (defaults to a non-repo temp dir; refuses stored data dir).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Number of warm repeats per timed workload (default: 3).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run tiny smoke sizes for fast verification.",
    )
    parser.add_argument(
        "--cl1-ref-repo",
        default=None,
        help="Optional external checkout path for cl1_t2_parity inside --mode closure.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    # Internal isolated subprocess workers
    if "--worker-has-gpu" in raw_argv:
        print(json.dumps(_worker_has_gpu()))
        return 0
    if "--worker-kcl" in raw_argv:
        print(json.dumps(_worker_kcl("--x64" in raw_argv)))
        return 0
    if "--worker-cl1" in raw_argv:
        idx = raw_argv.index("--worker-cl1")
        if idx + 3 >= len(raw_argv) or raw_argv[idx + 2] not in ("--x64", "--f32"):
            raise ValueError("Expected: --worker-cl1 <repo_path> <--x64|--f32> <out_npz>")
        _worker_cl1(raw_argv[idx + 1], raw_argv[idx + 2] == "--x64", raw_argv[idx + 3])
        return 0
    if "--worker-mem" in raw_argv:
        idx = raw_argv.index("--worker-mem")
        if idx + 1 >= len(raw_argv):
            raise ValueError("Expected: --worker-mem <workload> [--smoke]")
        print(json.dumps(_worker_mem(raw_argv[idx + 1], smoke="--smoke" in raw_argv)))
        return 0
    if "--worker-phase-b" in raw_argv:
        idx = raw_argv.index("--worker-phase-b")
        if idx + 1 >= len(raw_argv) or raw_argv[idx + 1] not in ("cpu", "gpu"):
            raise ValueError("Expected: --worker-phase-b <cpu|gpu> --out-path <path> [--repeats N] [--smoke]")
        dev_mode = raw_argv[idx + 1]
        if "--out-path" not in raw_argv or raw_argv.index("--out-path") + 1 >= len(raw_argv):
            raise ValueError("Expected --out-path <path> for --worker-phase-b")
        out_path = Path(raw_argv[raw_argv.index("--out-path") + 1])
        smoke = "--smoke" in raw_argv
        repeats = 3
        if "--repeats" in raw_argv:
            r_idx = raw_argv.index("--repeats")
            if r_idx + 1 >= len(raw_argv):
                raise ValueError("Expected integer value after --repeats")
            repeats = int(raw_argv[r_idx + 1])
        repeats = _validate_repeats(repeats, smoke=smoke)
        _atomic_write_json(out_path, run_phase_b(dev_mode, repeats=repeats, smoke=smoke))
        return 0

    args = parse_args(raw_argv)
    repeats = _validate_repeats(args.repeats, smoke=args.smoke)
    out_dir = _resolve_out_dir(args.out_dir)

    if args.mode == "core":
        payload = run_core(repeats=repeats, smoke=args.smoke)
        _atomic_write_json(out_dir / "phase2_benchmarks.json", payload)
        return 0

    if args.mode == "hh_multi":
        payload = run_hh_multi(repeats=repeats, smoke=args.smoke)
        _atomic_write_json(out_dir / "phase2_hh_multi.json", payload)
        return 0

    if args.mode == "phase_b_cpu":
        _run_phase_b_subprocess("cpu", out_dir / "phase_b_cpu.json", repeats=repeats, smoke=args.smoke)
        return 0

    if args.mode == "phase_b_gpu":
        _run_phase_b_subprocess("gpu", out_dir / "phase_b_gpu.json", repeats=repeats, smoke=args.smoke)
        return 0

    if args.mode == "closure":
        payload = run_closure(
            repeats=repeats,
            smoke=args.smoke,
            cl1_ref_repo=args.cl1_ref_repo,
        )
        _atomic_write_json(out_dir / "phase_b_closure_qual.json", payload)
        return 0

    # --mode all
    _ensure_repo_jaxfne()
    has_gpu = _has_gpu_device()
    _atomic_write_json(
        out_dir / "phase2_benchmarks.json",
        run_core(repeats=repeats, smoke=args.smoke),
    )
    _atomic_write_json(
        out_dir / "phase2_hh_multi.json",
        run_hh_multi(repeats=repeats, smoke=args.smoke),
    )
    _atomic_write_json(
        out_dir / "phase_b_closure_qual.json",
        run_closure(repeats=repeats, smoke=args.smoke, cl1_ref_repo=args.cl1_ref_repo),
    )
    _run_phase_b_subprocess("cpu", out_dir / "phase_b_cpu.json", repeats=repeats, smoke=args.smoke)
    if has_gpu:
        _run_phase_b_subprocess("gpu", out_dir / "phase_b_gpu.json", repeats=repeats, smoke=args.smoke)
    else:
        print("Skipping phase_b_gpu: no GPU device available.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
