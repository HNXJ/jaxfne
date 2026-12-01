#!/usr/bin/env python3
"""B1 benchmark harness, jaxfne side (pre-scored; smoke only).

Covers one benchmark cell of the signed prereg
``artifacts/runs/benchmark/prereg/PREREG_B1_0510.md`` (frozen; this file never edits
it). Pattern: ``scripts/benchmark_055_matrix.py`` (fresh process per cell,
``block_until_ready`` timing, RSS peak sampler).

Usage:
    python b1_harness.py --cell --model M1 --n 100 --dtype float32 \\
        --device cpu --batch 1 --recording full --seeds 1,2 --out receipt.json
    python b1_harness.py --driver [--receipt-dir DIR] [--plan-only] [--max-n N] [--estimates EST.json]
    python b1_harness.py --manifest [--receipt-dir DIR] [--plan-out PLAN]
    python b1_harness.py --check-manifest [--receipt-dir DIR] [--plan-out PLAN]
    python b1_harness.py --check-validity [--receipt-dir DIR] [--baseline-dir DIR ...]

``--cell`` runs one warm-up then the timed seeds in this process and writes
one receipt JSON. ``--driver`` writes the prereg grid to a plan JSON and runs
each missing cell in a subprocess (resumable: receipts that exist are kept), in ascending N; ``--max-n`` defers
larger cells. A timeout, nonzero exit, missing receipt, FAILED receipt, nonfinite number in a receipt, in-cell
validity false, or (with ``--estimates``) a cell over max(2x its estimate, 10 s) stops the driver with exit 1; with
``--estimates`` a cell that has none is not run.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import math
import os
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PREREG = ROOT / "artifacts" / "runs" / "benchmark" / "prereg" / "PREREG_B1_0510.md"
BRUNEL_API = ROOT / "artifacts" / "etudes" / "papers" / "brunel2000" / "brunel2000_api.py"
IZH_RUN = ROOT / "artifacts" / "etudes" / "papers" / "izhikevich2003" / "run_izh.py"

GRID_MODELS = {"M1": [100, 1000, 10000, 100000], "M2": [100, 1000, 10000, 100000],
               "M3": [1, 10, 100]}
GRID_DTYPES = ["float32", "float64"]
GRID_DEVICES = ["cpu", "gpu"]
GRID_BATCH = [1, 8, 32]
GRID_RECORDING = ["full", "reduced", "off"]
GRID_SEEDS = [1, 2, 3, 4, 5]
GRID_DURATION_MS = 1000.0
GRID_DT_MS = 0.1
# Amendment 4 (Hamm 2026-11-29): cells planned but not run, with the reason recorded in the plan and manifest.
_N1E5_REASON = ("amendment 4 (Hamm 2026-11-29): N=1e5 not run; inferred from one 100 ms timing sample per cell "
                "at N<=1e4: M2 ~1.6 TB RSS > 184 GB host, M1 17-225 h per cell")
_M2N1E4_REASON = ("amendment 6 (Hamm 2026-11-30): M2 N=1e4 not run; 100 ms cell at 28c8f4d1 ran away "
                  "(mean E rate 1428 Hz vs 6.0-6.4 Hz at N<=1e3; lane all-to-all weights not N-normalized)")
_E3N1E4_REASON = ("amendment 6 (Hamm 2026-11-30): E3 (B>1) at N=1e4 not run; the amendment 2 sequential loop "
                  "costs B runs of E1, ~69% of the N=1e4 time")
GRID_NOT_RUN = {("M1", 100000): _N1E5_REASON, ("M2", 100000): _N1E5_REASON, ("M2", 10000): _M2N1E4_REASON}
GRID_NOT_RUN_BATCH = {10000: _E3N1E4_REASON}  # N -> reason for every B > 1 cell at that N


def _not_run_reason(model: str, n: int, batch: int = 1) -> str:
    """Why a planned cell is not run ('' when it runs): (model, N) first, then B > 1 at N."""
    if (model, n) in GRID_NOT_RUN:
        return GRID_NOT_RUN[(model, n)]
    return GRID_NOT_RUN_BATCH.get(n, "") if batch > 1 else ""

M1_SCALE_RULE = ("CE=round(0.1*NE), CI=round(0.1*NI) at each N (lane paper default, "
                 "in_degree=None); w=J*sqrt(N) with kernel 1/sqrt(N) normalization; "
                 "external Poisson drive pinned at the lane N_REF=12500 rate "
                 "(Cext=1000 trains at nuext, point D eta=0.9; lane S1 finite-size "
                 "convention: the N-scaled Cext silences N=100)")
M2_SCALE_RULE = ("4:1 E:I resample of the lane Fig.3 draw at each N (same a/b/c/d "
                 "formulas, W=2S rule via the lane all-to-all weight ranges, same "
                 "noise stds); lane scores N=1000 only")
M3_SCALE_RULE = ("N independent classic-HH single compartments, I_ext=10 uA/cm2 "
                 "with OU noise (tau=20 ms, sigma=0.05 unscaled, realized std ~0.05 uA/cm2)")

# Recording maps to the prereg memory controls (simulation-state vs trajectory).
RECORD_FLAGS = {"full": (True, True), "reduced": (True, False), "off": (False, False)}


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _git_sha() -> str:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=30)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _prereg_sha256() -> str:
    return hashlib.sha256(PREREG.read_bytes()).hexdigest()


def _thread_env() -> dict:
    keys = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "XLA_FLAGS", "JAX_PLATFORMS", "JAX_NUM_THREADS")
    return {k: os.environ.get(k, "unset") for k in keys}


def _nvidia_smi() -> str:
    try:
        out = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30)
        txt = (out.stdout or "") + (out.stderr or "")
        return txt[:4000] if txt.strip() else "nvidia-smi: no output"
    except Exception as e:
        return f"nvidia-smi unavailable: {type(e).__name__}: {e}"


def _rss_mb() -> float:
    import psutil

    return float(psutil.Process().memory_info().rss) / 1e6


class _PeakSampler:
    """10 ms peak-hold RSS sampler (pattern: benchmark_055_matrix.py)."""

    def __init__(self) -> None:
        self.samples: list = []
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.samples.append((time.time(), _rss_mb()))
            except Exception:
                pass
            time.sleep(0.01)

    def start(self) -> None:
        self._t.start()

    def stop(self) -> None:
        self._stop.set()
        self._t.join(timeout=5)

    def peak_between(self, t0: float, t1: float) -> float | None:
        vals = [r for (t, r) in self.samples if t0 <= t <= t1]
        return max(vals) if vals else None


# Longest cells estimated 2026-11-29 (one 100 ms sample each, x10): NEST M2 N1e4 ~51 h, jaxfne M2 N1e4 float64 B32 ~24 h.
CELL_TIMEOUT_S = 72 * 3600


def _run_cell_process(cmd: list, timeout_s: float) -> str:
    """One cell subprocess; a timeout is reported (no receipt; the driver stops, a rerun resumes it)."""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return f"TIMEOUT after {timeout_s:g} s (no receipt)"
    return (f"rc={r.returncode} {(r.stdout or '').strip()[-200:]} "
            f"{(r.stderr or '').strip()[-200:]}")


def _cell_failure(result: str, receipt: Path) -> str:
    """Why a finished cell stops the driver (run plan stopping rules), or '' when it produced a usable receipt."""
    if result.startswith("TIMEOUT"):
        return result
    if not result.startswith("rc=0 "):
        return f"nonzero exit ({result[:60]})"
    return _receipt_failure(receipt)


def _host_info() -> dict:
    """Hardware and interpreter of the driver's host (no hostname: receipts are published)."""
    cpu, mem_kb = "unknown", None
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                mem_kb = int(line.split()[1])
                break
    except OSError:
        pass
    return {"cpu_model": cpu, "logical_cpus": os.cpu_count(), "mem_total_kb": mem_kb,
            "driver_python": platform.python_version(), "machine": platform.machine()}


def _stamp_host(receipt: Path, host: dict, driver: dict) -> None:
    """Add the driver's host block and this cell's driver timing and load to a cell receipt (every tool's
    receipt passes through the driver)."""
    rec = json.loads(receipt.read_text(encoding="utf-8"))
    rec["host"] = host
    rec["driver"] = driver
    tmp = receipt.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    os.replace(tmp, receipt)  # atomic: a crash leaves the old receipt, never a partial one


def _nonfinite_paths(obj, path: str = "") -> list[str]:
    """Paths of every NaN or infinite number in a parsed receipt."""
    if isinstance(obj, float):
        return [] if math.isfinite(obj) else [path]
    if isinstance(obj, dict):
        return [p for k, v in obj.items() for p in _nonfinite_paths(v, f"{path}.{k}" if path else str(k))]
    if isinstance(obj, list):
        return [p for i, v in enumerate(obj) for p in _nonfinite_paths(v, f"{path}[{i}]")]
    return []


def _receipt_failure(receipt: Path) -> str:
    """'' when the receipt reads MEASURED, every number in it is finite and its in-cell validity holds
    (run plan stopping rules), else why not. Every tool writes MEASURED or FAILED and a `validity.valid` flag."""
    if not receipt.exists():
        return "no receipt"
    try:
        rec = json.loads(receipt.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return f"unreadable receipt ({type(e).__name__})"
    status = rec.get("status") if isinstance(rec, dict) else None
    if status != "MEASURED":
        return f"receipt status {status}"
    bad = _nonfinite_paths(rec)
    if bad:
        return f"nonfinite metric {', '.join(bad[:3])}"
    if isinstance(rec.get("validity"), dict) and rec["validity"].get("valid") is False:
        return "in-cell validity failed"
    return ""


_clock = time.perf_counter  # the driver's cell wall clock (tests replace it)


STOP_FLOOR_S = 10.0  # run control only: a cell stops the run above max(2x estimate, 10 s) (Hamm 2026-11-29)


def _stop_threshold(est: float) -> float:
    return max(2 * est, STOP_FLOOR_S)


def _over_estimate(rec: dict, est) -> str:
    """'' unless the receipt's driver wall exceeds the stop threshold of `est`; on resume `est` is the current
    (re-costed) estimate. Decides whether the run continues; the receipt's timings are never changed."""
    wall = (rec.get("driver") or {}).get("wall_s")
    if est is None or not isinstance(wall, (int, float)):
        return ""
    limit = _stop_threshold(est)
    return f"over stop threshold ({wall:g} s > {limit:g} s; estimate {est:g} s)" if wall > limit else ""


def _loadavg() -> list[float] | None:
    try:
        return [float(x) for x in Path("/proc/loadavg").read_text(encoding="utf-8").split()[:3]]
    except (OSError, ValueError):
        return None


def _block_signals(sig) -> None:
    """Wait for a run's device arrays without a host copy (prereg E1 times the compiled run only)."""
    for leaf in (sig.spikes, sig.V_m, sig.sources):
        if leaf is not None:
            leaf.block_until_ready()


def _host_signals(sig):
    """Host copies of a run's arrays and the copy's wall time (transfer_s.get_s)."""
    import numpy as np

    t0 = time.perf_counter()
    spikes_np = np.asarray(sig.spikes)
    try:
        v_np = np.asarray(sig.V_m)
    except Exception:
        v_np = np.zeros_like(spikes_np, dtype=float)
    sources_np = np.asarray(sig.sources) if sig.sources is not None else None
    return spikes_np, v_np, sources_np, time.perf_counter() - t0


def _gpu_mem() -> dict:
    """Peak GPU memory via the device's memory_stats (None where absent)."""
    out = {"peak_bytes_in_use": None, "bytes_reserved": None, "bytes_limit": None,
           "raw": None, "note": ""}
    try:
        import jax

        devs = jax.devices()
        stats = devs[0].memory_stats()
        raw = {k: (float(v) if isinstance(v, (int, float)) else str(v))
               for k, v in dict(stats).items()}
        out["raw"] = raw
        for key in ("peak_bytes_in_use", "bytes_reserved", "bytes_limit"):
            if key in raw:
                out[key] = raw[key]
        if out["peak_bytes_in_use"] is None:
            out["note"] = "device memory_stats has no peak_bytes_in_use on this backend"
    except Exception as e:
        out["note"] = f"memory_stats unavailable: {type(e).__name__}: {e}"
    return out


def _pop_ids(model, model_id: str, n: int) -> dict[str, list[int]]:
    """Column index ranges per population, in neuron-table order."""
    if model_id in ("M1", "M2"):
        table = model.neuron_table()
        pops: dict[str, list[int]] = {}
        for i, row in enumerate(table):
            key = str(row.get("cell_type", "all"))
            pops.setdefault(key, []).append(i)
        return pops
    return {"cell": list(range(n))}


def _agreement(spikes, pops: dict, duration_ms: float) -> dict:
    import numpy as np

    arr = np.asarray(spikes)
    t_s = float(duration_ms) / 1000.0
    counts, rates = {}, {}
    for pop, cols in pops.items():
        c = int(arr[:, cols].sum()) if cols else 0
        counts[pop] = c
        rates[pop] = float(c / (len(cols) * t_s)) if cols and t_s > 0 else 0.0
    return {"spike_counts": counts, "mean_rate_hz": rates,
            "total_spikes": int(arr.sum()), "n_steps": int(arr.shape[0])}


def _e_rate(spikes, cols, duration_ms: float) -> float:
    """Mean rate (Hz) of the columns `cols` of a (steps, N) spike raster; 0.0 when cols is empty."""
    import numpy as np

    t_s = float(duration_ms) / 1000.0
    if not len(cols) or t_s <= 0:
        return 0.0
    return float(np.asarray(spikes)[:, cols].sum() / (len(cols) * t_s))


def _validity_block(agreement: dict, e_rate: float, valid: bool, seed_rates: list) -> dict:
    """Receipt validity: the in-cell check plus the per-seed E rates the reference check reads."""
    return {"spikes_gt_zero": bool(agreement["total_spikes"] > 0),
            "mean_E_rate_hz": e_rate, "valid": valid,
            "seed_E_rates_hz": [float(r) for r in seed_rates],
            "mean_E_rate_seeds_hz": float(sum(seed_rates) / len(seed_rates)) if seed_rates else 0.0,
            "note": "valid = in-cell check (last seed); the 20%-vs-reference check "
                    "(amendment 3) reads mean_E_rate_seeds_hz through --check-validity"}


def _build_M1(n: int, dtype: str, build_seed: int, duration_ms: float, dt_ms: float):
    """Brunel 2000 SI-regime network from the frozen lane builder (point D)."""
    import jaxfne as J
    from jaxfne import neuronal_tensor as nt

    api = _load_module("b1_brunel2000_api", BRUNEL_API)
    tensor = api.build_spec(point="D", n=int(n))
    model = J.construct(
        tensor,
        nt.RuntimeConfiguration(seed=int(build_seed), duration_ms=float(duration_ms),
                               dt_ms=float(dt_ms), emitter="lif", dtype=dtype),
    )
    base = api.build_sim(point="D", n=int(n), T_s=float(duration_ms) / 1000.0,
                         dt_ms=float(dt_ms), seed=int(build_seed), dtype=dtype)
    # Small-N drive pin (lane S1 finite-size convention): the lane default
    # scales Cext with N, which silences N=100 (0.14 mV mean drive vs 20 mV
    # threshold); the external Poisson drive is pinned at the lane N_REF rate
    # while recurrent fan-in follows the paper rule at each N.
    cext_ref = int(api._cext(api.N_REF, None))
    drive = dict(base.poisson_drive)
    drive["counts"] = cext_ref
    base = dataclasses.replace(base, poisson_drive=drive)

    def make_sim(seed: int, recording: str):
        rec_s, rec_f = RECORD_FLAGS[recording]
        # The drive dict carries its own seed (the build seed); each timed seed must reach it.
        return dataclasses.replace(base, seed=int(seed), record_sources=rec_s, record_fields=rec_f,
                                   poisson_drive={**base.poisson_drive, "seed": int(seed)})

    return model, make_sim, M1_SCALE_RULE


def _build_M2(n: int, dtype: str, build_seed: int, duration_ms: float, dt_ms: float):
    """Izhikevich 2003 Fig.3 network resampled at N (lane draw, lane rules)."""
    import jax
    import jax.numpy as jnp

    import jaxfne as J
    from jaxfne.connectivity import with_rule_allow_self_connections

    lane = _load_module("b1_izh_run", IZH_RUN)
    core = _load_module("b1_izh_core",
                        IZH_RUN.parent / "core" / "run_izh_core.py")

    n = int(n)
    n_e = int(round(0.8 * n))
    n_i = n - n_e
    k_r, _, _ = lane.fig3_keys(int(build_seed))
    r = jax.random.uniform(k_r, (n,))
    r_e, r_i = r[:n_e], r[n_e:]
    e = {"a": jnp.full((n_e,), 0.02), "b": jnp.full((n_e,), 0.2),
         "c": -65.0 + 15.0 * r_e ** 2, "d": 8.0 - 6.0 * r_e ** 2}
    i = {"a": 0.02 + 0.08 * r_i, "b": 0.25 - 0.05 * r_i,
         "c": jnp.full((n_i,), -65.0), "d": jnp.full((n_i,), 2.0)}
    payload = {}
    for name, block, m in (("E", e, n_e), ("I", i, n_i)):
        block["v0"] = jnp.full((m,), -65.0)
        block["u0"] = block["b"] * -65.0
        block["drive"] = jnp.zeros((m,))
        payload[name] = {k: np_list(block[k]) for k in core.CELL_KEYS}

    cfg = (
        J.configuration()
        .network(name="izh2003_fig3_b1", kind="balanced_ei_population", n=n,
                 cell_types={"E": 0.8, "I": 0.2})
        .mechanisms(name="instantaneous", kind="receptor",
                    params={"tau_ms": core.INSTANTANEOUS_TAU_MS})
        .connections(name="e_all", source={"cell_type": "E"}, target={},
                     probability=1.0, mechanism="instantaneous",
                     weight_range=core.W_RANGE["E"])
        .connections(name="i_all", source={"cell_type": "I"}, target={},
                     probability=1.0, mechanism="instantaneous",
                     weight_range=core.W_RANGE["I"])
        .connectivity(edge_seed=int(build_seed))
        .cell_params({"cell_type": "E"}, payload["E"])
        .cell_params({"cell_type": "I"}, payload["I"])
        .update_metadata(connectivity_mode="explicit")
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(domain="laminar_column", conductivity="proxy",
               boundary="declared_proxy", gauge="mean_zero")
        .probe(name="spike_probe", modes=["spikes"])
        .runtime(random_v0=False)
    )
    cfg = with_rule_allow_self_connections(cfg, "e_all", True)
    cfg = with_rule_allow_self_connections(cfg, "i_all", True)
    model = J.construct(cfg)

    def make_sim(seed: int, recording: str):
        rec_s, rec_f = RECORD_FLAGS[recording]
        return J.Simulation(
            duration_ms=float(duration_ms), dt_ms=float(dt_ms), seed=int(seed),
            runtime=J.RuntimeConfig(recurrent_backend="edge_list", dtype=dtype),
            gaussian_drive={"std_by_cell_type": dict(core.NOISE_STD)},
            record_sources=rec_s, record_fields=rec_f,
        )

    return model, make_sim, M2_SCALE_RULE


def np_list(a):
    import numpy as np

    return np.asarray(a).tolist()


def _run_M3(n: int, dtype: str, seed: int, n_steps: int, dt_ms: float, recording: str):
    """Classic-HH cells (jaxfne.emitters_hh); returns (spikes, v_or_None, put_like)."""
    import jax
    import jax.numpy as jnp

    from jaxfne import emitters_hh as hh

    key = jax.random.PRNGKey(int(seed))
    k_ou, _ = jax.random.split(key, 2)
    params = hh.make_hh_params(["E"] * int(n))
    jdtype = jnp.float32 if dtype == "float32" else jnp.float64
    i_ext = jnp.full((int(n),), 10.0, dtype=jdtype)
    record_v = recording != "off"
    out = hh.simulate_hh(
        params, n_steps=int(n_steps), dt_ms=float(dt_ms), I_ext=i_ext,
        ou_tau=jnp.full((int(n),), 20.0),
        ou_sigma=jnp.full((int(n),), hh.HH_OU_SIGMA_CLIP),
        ou_key=k_ou, record_v=record_v,
    )
    spikes = out["spikes"]
    v = out.get("V_mV", None)
    jax.block_until_ready(spikes if v is None else [spikes, v])
    return spikes, v


def run_cell(spec: dict) -> dict:
    """Run one cell in-process; returns the receipt dict (writes nothing)."""
    import numpy as np

    t_cell = time.time()
    sampler = _PeakSampler()
    sampler.start()
    model_id = spec["model"]
    n = int(spec["n"])
    dtype = spec.get("dtype", "float32")
    device = spec.get("device", "cpu")
    batch = int(spec.get("batch", 1))
    recording = spec.get("recording", "full")
    seeds = [int(s) for s in spec["seeds"]]
    duration_ms = float(spec.get("duration_ms", GRID_DURATION_MS))
    dt_ms = float(spec.get("dt_ms", GRID_DT_MS))
    build_seed = int(spec.get("build_seed", seeds[0]))
    warmup_seed = int(spec.get("warmup_seed", 0))
    if warmup_seed in seeds:
        warmup_seed = max(seeds) + 1
    n_steps = int(round(duration_ms / dt_ms))

    if device == "cpu" and "jax" not in sys.modules:
        os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import jax
    # Before any array. Global: --cell and the driver run one cell per process.
    jax.config.update("jax_enable_x64", dtype == "float64")
    import jaxfne as J

    have = {d.platform for d in jax.devices()}
    if device == "gpu" and not ({"cuda", "gpu"} & have):
        raise RuntimeError(f"device 'gpu' requested but jax platforms are {sorted(have)}")
    smi_before = _nvidia_smi() if device == "gpu" else "not_requested"

    rec: dict = {"cell": spec.get("cell_id", f"{model_id}_N{n}_{dtype}_{device}"
                                                f"_B{batch}_{recording}"),
                 "status": "MEASURED"}
    notes: list[str] = []
    try:
        if model_id not in ("M1", "M2", "M3"):
            raise ValueError(f"unknown model {model_id!r} (want M1, M2 or M3)")
        if model_id == "M3":
            scale_rule = M3_SCALE_RULE
            t0 = time.perf_counter()
            _run_M3(n, dtype, warmup_seed, n_steps, dt_ms, recording)
            t_warm = time.perf_counter() - t0
            construct_s = 0.0
            pops = {"cell": list(range(n))}
            run_s, last, seed_rates = [], None, []
            for s in seeds:
                t0 = time.perf_counter()
                last = _run_M3(n, dtype, s, n_steps, dt_ms, recording)
                run_s.append(time.perf_counter() - t0)
                seed_rates.append(_e_rate(last[0], pops["cell"], duration_ms))
            t0 = time.perf_counter()
            spikes_np = np.asarray(last[0])
            state_dtype = str(last[1].dtype) if last[1] is not None else None
            v_np = (np.asarray(last[1]) if last[1] is not None
                    else np.zeros((n_steps, n)))
            get_s = time.perf_counter() - t0
            sources_np = None
            notes.append("M3 OU noise (tau 20 ms, sigma 0.05 unscaled nominal; "
                         "realized std ~0.05 uA/cm2, unscaled vs 1000x scaled 50 uA/cm2) keyed per seed; "
                         "warm-up doubles as the compile probe (eager kernel)")
        else:
            t0 = time.perf_counter()
            if model_id == "M1":
                model, make_sim, scale_rule = _build_M1(n, dtype, build_seed,
                                                       duration_ms, dt_ms)
            elif model_id == "M2":
                model, make_sim, scale_rule = _build_M2(n, dtype, build_seed,
                                                       duration_ms, dt_ms)
            construct_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            warm_sim = make_sim(warmup_seed, recording)
            wsignals = model.simulate(warm_sim)
            _block_signals(wsignals)
            t_warm = time.perf_counter() - t0
            pops = _pop_ids(model, model_id, n)
            run_s, last_signals, seed_rates = [], None, []
            for s in seeds:
                sim = make_sim(s, recording)
                t0 = time.perf_counter()
                sig = model.simulate(sim)
                _block_signals(sig)
                run_s.append(time.perf_counter() - t0)
                last_signals = sig
                seed_rates.append(_e_rate(sig.spikes, pops.get("E", []), duration_ms))
            spikes_np, v_np, sources_np, get_s = _host_signals(last_signals)
            state_dtype = str(last_signals.V_m.dtype) if recording != "off" else None
            notes.append("construct covers lane build_spec + construct; timed sims "
                         "share the one model (wiring seed fixed)")

        import numpy as _np

        q1, med, q3 = [float(x) for x in _np.percentile(_np.asarray(run_s), [25, 50, 75])]
        compile_s = max(0.0, float(t_warm) - med)

        t0 = time.perf_counter()
        put_arr = jax.device_put(_np.zeros((n_steps, n), dtype=_np.float32))
        jax.block_until_ready(put_arr)
        put_s = time.perf_counter() - t0

        ensemble_s, ensemble_mode = None, "not_run"
        if batch > 1:
            notes.append("batch>1 runs a sequential per-seed loop; simulate_batch "
                         "refuses the lane drives (poisson/gaussian), so no vmap path "
                         "applies to lane-faithful M1/M2")
            t0 = time.perf_counter()
            for i in range(batch):
                s = 1000 + i
                if model_id == "M3":
                    _run_M3(n, dtype, s, n_steps, dt_ms, recording)
                else:
                    _block_signals(model.simulate(make_sim(s, recording)))
            ensemble_s = time.perf_counter() - t0
            ensemble_mode = "sequential_loop"

        agreement = _agreement(spikes_np, pops, duration_ms)
        e_pop = next((k for k in ("E", "cell") if k in agreement["mean_rate_hz"]), None)
        e_rate = float(agreement["mean_rate_hz"][e_pop]) if e_pop else 0.0
        valid = bool(agreement["total_spikes"] > 0 and np.isfinite(e_rate) and e_rate > 0)

        import importlib.metadata as md

        try:
            jaxlib_v = md.version("jaxlib")
        except Exception:
            jaxlib_v = "unknown"
        peak = sampler.peak_between(t_cell, time.time())
        rec.update({
            "model": model_id, "n": n, "n_steps": n_steps,
            "duration_ms": duration_ms, "dt_ms": dt_ms, "dtype": dtype,
            "device_requested": device, "device_used": jax.devices()[0].platform,
            "backend": jax.default_backend(), "batch": batch, "recording": recording,
            "seeds": seeds, "warmup_seed": warmup_seed, "build_seed": build_seed,
            "compile_s": float(compile_s), "construct_s": float(construct_s),
            "warmup_s": float(t_warm), "run_s": [float(x) for x in run_s],
            "run_s_median": med, "run_s_q1": q1, "run_s_q3": q3,
            "run_s_iqr": float(q3 - q1),
            "throughput_neuron_steps_s": float(n * n_steps / med) if med > 0 else None,
            "ensemble_s": ensemble_s, "ensemble_mode": ensemble_mode,
            "ensemble_throughput_neuron_steps_s": (
                float(batch * n * n_steps / ensemble_s)
                if ensemble_s else None),
            "peak_gpu_mem": _gpu_mem(), "peak_host_rss_mb": peak,
            "transfer_s": {"put_s": float(put_s), "get_s": float(get_s),
                           "array_shape": [n_steps, n], "array_dtype": "float32",
                           "note": "device_put of a zeros (steps,N) probe + "
                                   "host copy of the last timed run's outputs"},
            "numerical_agreement": agreement,
            "validity": _validity_block(agreement, e_rate, valid, seed_rates),
            "env": {"sha": _git_sha(), "prereg_sha256": _prereg_sha256(),
                    "jax": jax.__version__, "jaxlib": jaxlib_v,
                    "jaxfne_version": J.__version__,
                    "device_string": str([str(d) for d in jax.devices()]),
                    "dtype": dtype, "jax_enable_x64": bool(jax.config.read("jax_enable_x64")),
                    "state_dtype": state_dtype,  # dtype of the recorded V_m; None with recording off
                    "threads": _thread_env(), "seed_list": seeds,
                    "platform": platform.platform(),
                    "nvidia_smi_before": (smi_before if device == "gpu"
                                          else "not_requested"),
                    "nvidia_smi_after": (_nvidia_smi() if device == "gpu"
                                         else "not_requested")},
            "scaling_rule": scale_rule,
            "lane_refs": {"M1": str(BRUNEL_API.relative_to(ROOT)),
                          "M2": str(IZH_RUN.relative_to(ROOT)),
                          "M3": "jaxfne/emitters_hh.py"}[model_id],
            "prereg": "artifacts/runs/benchmark/prereg/PREREG_B1_0510.md (signed, frozen)",
            "notes": notes,
        })
    except Exception as e:
        rec["status"] = "FAILED"
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["notes"] = notes
    finally:
        sampler.stop()
    rec["wall_s"] = time.time() - t_cell
    return rec


def cell_id(model: str, n: int, dtype: str, device: str, batch: int,
            recording: str) -> str:
    return f"{model}_N{n}_{dtype}_{device}_B{batch}_{recording}"


def grid_cells() -> list[dict]:
    cells = []
    for model, ns in GRID_MODELS.items():
        for n in ns:
            for dtype in GRID_DTYPES:
                for device in GRID_DEVICES:
                    for batch in GRID_BATCH:
                        for recording in GRID_RECORDING:
                            cells.append({
                                "cell_id": cell_id(model, n, dtype, device, batch,
                                                   recording),
                                "model": model, "n": n, "dtype": dtype,
                                "device": device, "batch": batch,
                                "recording": recording, "seeds": list(GRID_SEEDS),
                                "duration_ms": GRID_DURATION_MS, "dt_ms": GRID_DT_MS,
                            })
                            reason = _not_run_reason(model, n, batch)
                            if reason:
                                cells[-1]["not_run"] = reason
    return cells


# Baselines (B3): CPU, each tool's default precision (prereg: Brian2 and NEST float64, Jaxley solves float32);
# Brian2 numpy target at every recording level so each
# jaxfne recording pairs with a Brian2 reference of the same recording. Fixed per tool (the scripts refuse
# others): NEST "off" (spikes only, as Brian2 "off"), Jaxley "full" (V of every cell, spikes read from it; no
# field, unlike jaxfne "full"). jaxfne M3 receipts at other levels pair with it, row `recording_match` False.
BASELINE_RECORDING = {"nest": "off", "jaxley": "full"}
BASELINE_TOOLS = {"brian2": ("M1", "M2"), "nest": ("M1", "M2"), "jaxley": ("M3",)}
BASELINE_SCRIPT = {"brian2": "b1_brian2.py", "nest": "b1_nest.py", "jaxley": "b1_jaxley.py"}


def baseline_cells() -> list[dict]:
    cells = []
    for tool, models in BASELINE_TOOLS.items():
        for model in models:
            for n in GRID_MODELS[model]:
                for recording in (GRID_RECORDING if tool == "brian2" else [BASELINE_RECORDING[tool]]):
                    c = {"cell_id": f"{tool}_{model}_N{n}" + (f"_{recording}" if tool == "brian2" else ""),
                         "tool": tool, "model": model, "n": n,
                         "dtype": "float32" if tool == "jaxley" else "float64", "device": "cpu",
                         "recording": recording, "seeds": list(GRID_SEEDS),
                         "duration_ms": GRID_DURATION_MS, "dt_ms": GRID_DT_MS}
                    if (model, n) in GRID_NOT_RUN:
                        c["not_run"] = GRID_NOT_RUN[(model, n)]
                    cells.append(c)
    return cells


def _cell_cmd(c: dict, b3_python: str) -> list:
    """Subprocess command for one plan cell: jaxfne grid cells run here; brian2/NEST in `b3_python`."""
    common = ["--seeds", ",".join(str(s) for s in c["seeds"]), "--duration-ms", str(c["duration_ms"]),
              "--dt-ms", str(c["dt_ms"]), "--out", c["receipt"]]
    tool = c.get("tool")
    if tool is None:
        return [sys.executable, str(Path(__file__).resolve()), "--cell", "--model", c["model"], "--n", str(c["n"]),
                "--dtype", c["dtype"], "--device", c["device"], "--batch", str(c["batch"]),
                "--recording", c["recording"], *common]
    script = str(Path(__file__).with_name(BASELINE_SCRIPT[tool]))
    if tool == "brian2":
        return [b3_python, script, "--cell", "--model", c["model"], "--n", str(c["n"]), "--dtype", c["dtype"],
                "--target", "numpy", "--recording", c["recording"], *common]
    if tool == "nest":
        return [b3_python, script, "--model", c["model"], "--n", str(c["n"]), "--recording", c["recording"], *common]
    return [sys.executable, script, "--n", str(c["n"]), "--recording", c["recording"], *common]


MANIFEST = "manifest.json"
PLAN = "plan.json"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _receipt_files(receipt_dir: Path, plan_path: Path) -> list[str]:
    """Receipt JSON names in the dir: every *.json except the plan and the manifest."""
    skip = {PLAN, MANIFEST}
    if plan_path.resolve().parent == receipt_dir.resolve():
        skip.add(plan_path.name)
    return sorted(p.name for p in receipt_dir.glob("*.json") if p.name not in skip)


_MANIFEST_KEYS = ("prereg_sha256", "plan_sha256", "cells", "missing", "not_run", "n_cells", "n_present")
_CELL_KEYS = ("cell_id", "receipt", "sha256")


def _load_manifest(receipt_dir: Path) -> dict | None:
    """The manifest dict, or None when it is missing, not JSON, or not the shape write_manifest writes."""
    path = receipt_dir / MANIFEST
    try:
        m = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return None
    if not (isinstance(m, dict) and all(k in m for k in _MANIFEST_KEYS) and isinstance(m["cells"], list)
            and all(isinstance(c, dict) and all(k in c for k in _CELL_KEYS) for c in m["cells"])):
        return None
    return m


def write_manifest(receipt_dir: Path, plan_path: Path) -> dict:
    """Pin every plan cell's receipt present in receipt_dir (sha256, bytes, status) to manifest.json."""
    plan_bytes = plan_path.read_bytes()
    plan = json.loads(plan_bytes)
    plan_cells = plan["cells"]
    receipt_of = {c["cell_id"]: Path(c["receipt"]).name for c in plan_cells}
    not_run_ids = {c["cell_id"] for c in plan_cells if c.get("not_run")}
    strays = sorted(set(_receipt_files(receipt_dir, plan_path))
                    - set(receipt_of.values()))
    if strays:
        raise ValueError(f"stray receipt(s) not in plan {plan_path.name}: {', '.join(strays)}")
    cells, missing, not_run = [], [], []
    for cid in sorted(receipt_of):
        name = receipt_of[cid]
        path = receipt_dir / name
        if cid in not_run_ids:
            if path.is_file():
                raise ValueError(f"receipt for a not-run cell: {name}")
            not_run.append(cid)
            continue
        if not path.is_file():
            missing.append(cid)
            continue
        data = path.read_bytes()
        rec = json.loads(data)
        if not isinstance(rec, dict):
            raise ValueError(f"receipt {name} is not a JSON object")
        cells.append({"cell_id": cid, "receipt": name, "sha256": _sha256_bytes(data),
                      "bytes": len(data), "status": rec.get("status")})
    # The prereg the grid was planned under (recorded in the plan), not the file as it is now.
    manifest = {"prereg_sha256": plan["prereg_sha256"], "plan_sha256": _sha256_bytes(plan_bytes),
                "git_sha": _git_sha(), "cells": cells, "missing": missing, "not_run": not_run,
                "n_cells": len(receipt_of), "n_present": len(cells)}
    text = json.dumps(manifest, indent=1, sort_keys=True) + "\n"
    (receipt_dir / MANIFEST).write_bytes(text.encode("utf-8"))
    return manifest


def check_manifest(receipt_dir: Path, plan_path: Path | None = None) -> list[str]:
    """Problems between manifest.json, the plan and the receipts in receipt_dir (empty = clean)."""
    if plan_path is None:
        plan_path = receipt_dir / PLAN
    manifest = _load_manifest(receipt_dir)
    if manifest is None:
        return [f"manifest missing, unreadable or malformed: {MANIFEST}"]
    problems = []
    if not plan_path.is_file():
        problems.append(f"plan missing: {plan_path.name}")
    elif _sha256_bytes(plan_path.read_bytes()) != manifest["plan_sha256"]:
        problems.append(f"plan sha mismatch: {plan_path.name} changed since manifest")
    if _prereg_sha256() != manifest["prereg_sha256"]:
        problems.append("prereg sha mismatch: PREREG_B1_0510.md changed since the plan")
    listed = {c["receipt"] for c in manifest["cells"]}
    for c in manifest["cells"]:
        path = receipt_dir / c["receipt"]
        if not path.is_file():
            problems.append(f"listed but absent: {c['cell_id']} {c['receipt']}")
        elif _sha256_bytes(path.read_bytes()) != c["sha256"]:
            problems.append(f"hash mismatch: {c['cell_id']} {c['receipt']}")
    for name in _receipt_files(receipt_dir, plan_path):
        if name not in listed:
            problems.append(f"present but unlisted: {name}")
    return problems


VALIDITY_RATE_TOL = 0.20
REFERENCE_TOOL = {"M1": "brian2", "M2": "brian2", "M3": "jaxley"}  # amendment 3


def _tool(rec: dict) -> str:
    return str(rec.get("simulator", "jaxfne"))


def _seed_rate(rec: dict):
    rate = rec.get("validity", {}).get("mean_E_rate_seeds_hz")
    return float(rate) if isinstance(rate, (int, float)) and math.isfinite(rate) else None


def reference_validity(rec: dict, ref: dict, tol: float = VALIDITY_RATE_TOL) -> dict:
    """Prereg validity of `rec` against the reference receipt `ref` (same model, N, seed list).

    Valid when both have spikes > 0 and a positive seed-mean E rate, and
    |rate - rate_ref| <= tol * rate_ref (relative slack 1e-12 for float rounding at the bound).
    """
    for key in ("model", "n", "seeds"):
        if rec.get(key) != ref.get(key):
            raise ValueError(f"{key} differs: {rec.get(key)!r} vs reference {ref.get(key)!r}")
    rate, rate_ref = _seed_rate(rec), _seed_rate(ref)
    spikes = bool(rec["validity"].get("spikes_gt_zero")) and bool(ref["validity"].get("spikes_gt_zero"))
    if rate is None or rate_ref is None:
        return {"status": "UNKNOWN", "reason": "no seed-mean E rate", "reference": ref.get("cell")}
    rel = abs(rate - rate_ref) / rate_ref if rate_ref > 0 else float("inf")
    ok = spikes and rate > 0 and rate_ref > 0 and abs(rate - rate_ref) <= tol * rate_ref * (1 + 1e-12)
    return {"status": "VALID" if ok else "INVALID", "reference": ref.get("cell"),
            "rate_hz": rate, "reference_rate_hz": rate_ref, "rel_diff": rel, "tol": tol}


def check_validity(receipt_dirs: list[Path]) -> list[dict]:
    """One verdict per MEASURED receipt in `receipt_dirs`, against its model's reference tool."""
    recs = []
    for d in receipt_dirs:
        for name in sorted(p.name for p in d.glob("*.json") if p.name not in (PLAN, MANIFEST)):
            rec = json.loads((d / name).read_text(encoding="utf-8"))
            if isinstance(rec, dict) and rec.get("status") == "MEASURED":
                recs.append(rec)
    rows = []
    for rec in recs:
        model, tool = rec.get("model"), _tool(rec)
        row = {"cell": rec.get("cell"), "tool": tool, "model": model, "n": rec.get("n")}
        ref_tool = REFERENCE_TOOL.get(model)
        if tool == ref_tool:
            rate = _seed_rate(rec)
            ok = bool(rec["validity"].get("spikes_gt_zero")) and rate is not None and rate > 0
            row.update(status="VALID" if ok else ("UNKNOWN" if rate is None else "INVALID"),
                       reference="self", rate_hz=rate)
        else:
            refs = [r for r in recs if _tool(r) == ref_tool and r.get("model") == model
                    and r.get("n") == rec.get("n") and r.get("seeds") == rec.get("seeds")]
            same_rec = [r for r in refs if r.get("recording") == rec.get("recording")]
            refs = same_rec or refs
            if len(refs) != 1:
                row.update(status="UNKNOWN", reason=f"{len(refs)} {ref_tool} reference receipts")
            else:
                row.update(reference_validity(rec, refs[0]), recording_match=bool(same_rec))
        rows.append(row)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", action="store_true")
    ap.add_argument("--driver", action="store_true")
    ap.add_argument("--model", default="M1")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--recording", default="full")
    ap.add_argument("--seeds", default="1,2,3,4,5")
    ap.add_argument("--duration-ms", type=float, default=GRID_DURATION_MS)
    ap.add_argument("--dt-ms", type=float, default=GRID_DT_MS)
    ap.add_argument("--out", default="")
    ap.add_argument("--receipt-dir", default=str(ROOT / "artifacts" / "runs"
                                                / "benchmark" / "b2_0510"))
    ap.add_argument("--plan-out", default="")
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--manifest", action="store_true")
    ap.add_argument("--check-manifest", action="store_true")
    ap.add_argument("--check-validity", action="store_true")
    ap.add_argument("--baseline-dir", action="append", default=[])
    ap.add_argument("--baselines", action="store_true", help="driver: the B3 baseline plan, not the jaxfne grid")
    ap.add_argument("--b3-python", default="", help="interpreter with brian2 and NEST (baseline driver)")
    ap.add_argument("--only-device", default="", choices=["", "cpu", "gpu"], help="driver: run only this device")
    ap.add_argument("--cell-timeout-s", type=float, default=CELL_TIMEOUT_S)
    ap.add_argument("--max-n", type=int, default=0, help="driver: defer cells with N above this (0: run all)")
    ap.add_argument("--estimates", default="",
                    help="driver: JSON {cell_id: seconds}; a cell without one is not run, one over "
                         "max(2x, 10 s) stops the run")
    args = ap.parse_args()

    if args.check_validity:
        rows = check_validity([Path(args.receipt_dir), *map(Path, args.baseline_dir)])
        for r in rows:
            print(json.dumps(r, sort_keys=True))
        counts = {s: sum(r["status"] == s for r in rows) for s in ("VALID", "INVALID", "UNKNOWN")}
        print(f"validity: receipts={len(rows)} " + " ".join(f"{k}={v}" for k, v in counts.items()))
        return 1 if counts["UNKNOWN"] or not rows else 0

    if args.manifest or args.check_manifest:
        receipt_dir = Path(args.receipt_dir)
        plan_path = Path(args.plan_out) if args.plan_out else receipt_dir / PLAN
        if args.manifest:
            try:
                m = write_manifest(receipt_dir, plan_path)
            except ValueError as e:
                print(f"manifest not written: {e}", file=sys.stderr)
                return 1
            print(f"wrote {receipt_dir / MANIFEST} cells={m['n_cells']} present={m['n_present']}")
            return 0
        problems = check_manifest(receipt_dir, plan_path)
        for p in problems:
            print(p)
        m = _load_manifest(receipt_dir) or {}
        print(f"manifest: cells={m.get('n_cells', 0)} present={m.get('n_present', 0)} "
              f"missing={len(m.get('missing', []))} not_run={len(m.get('not_run', []))} "
              f"problems={len(problems)}")
        return 1 if problems else 0

    if args.driver:
        receipt_dir = Path(args.receipt_dir)
        receipt_dir.mkdir(parents=True, exist_ok=True)
        plan_out = Path(args.plan_out) if args.plan_out else receipt_dir / "plan.json"
        cells = baseline_cells() if args.baselines else grid_cells()
        if args.baselines and not args.b3_python:
            ap.error("--baselines needs --b3-python (the interpreter with brian2 and NEST)")
        for c in cells:
            c["receipt"] = str(receipt_dir / (c["cell_id"] + ".json"))
        plan_out.write_text(json.dumps({"prereg_sha256": _prereg_sha256(),
                                        "cells": cells}, indent=1), encoding="utf-8")
        print(f"wrote plan {plan_out} ({len(cells)} cells)")
        if args.plan_only:
            return 0
        ran, skipped, not_run, deferred = 0, 0, 0, 0
        estimates = (json.loads(Path(args.estimates).read_text(encoding="utf-8"))
                     if args.estimates else None)
        if estimates is not None:
            bad = ([k for k, v in estimates.items() if isinstance(v, bool) or not isinstance(v, (int, float))
                    or not math.isfinite(v) or v <= 0] if isinstance(estimates, dict) else ["<not an object>"])
            if bad:
                print(f"estimates refused: values must be finite seconds > 0 ({bad[:3]})", file=sys.stderr)
                return 2
        host = _host_info()
        # Small N first (stable), so the whole small-N grid is checked before the long cells (Hamm 2026-11-29).
        for c in sorted(cells, key=lambda c: c["n"]):
            if c.get("not_run"):
                not_run += 1
                continue
            if args.max_n and c["n"] > args.max_n:
                deferred += 1
                continue
            if args.only_device and c["device"] != args.only_device:
                skipped += 1
                continue
            if Path(c["receipt"]).exists():  # resume: a kept receipt must be MEASURED, else stop, never count it done
                failure = _receipt_failure(Path(c["receipt"]))
                if not failure and estimates is not None:  # a cell over its threshold stays stopped until re-costed
                    failure = _over_estimate(json.loads(Path(c["receipt"]).read_text(encoding="utf-8")),
                                             estimates.get(c["cell_id"]))
                if failure:
                    print(f"driver stopped at {c['cell_id']}: existing {failure}; re-cost its estimate or delete the "
                          f"receipt to rerun it", flush=True)
                    return 1
                skipped += 1
                continue
            est = estimates.get(c["cell_id"]) if estimates is not None else None
            if estimates is not None and not isinstance(est, (int, float)):
                print(f"driver stopped at {c['cell_id']}: no estimate; ran={ran} skipped={skipped} "
                      f"not_run={not_run} deferred={deferred}", flush=True)
                return 1
            load0, t0 = _loadavg(), _clock()
            result = _run_cell_process(_cell_cmd(c, args.b3_python), args.cell_timeout_s)
            wall = _clock() - t0
            print(f"{c['cell_id']}: {result}", flush=True)
            ran += 1
            failure = _cell_failure(result, Path(c["receipt"]))
            if not failure:
                _stamp_host(Path(c["receipt"]), host, {
                    "wall_s": wall, "estimate_s": est,
                    "stop_threshold_s": _stop_threshold(est) if est is not None else None,
                    "loadavg_before": load0, "loadavg_after": _loadavg()})
                failure = _over_estimate({"driver": {"wall_s": wall}}, est)  # receipt kept; resumes once re-costed
            if failure:
                print(f"driver stopped at {c['cell_id']}: {failure}; ran={ran} skipped={skipped} "
                      f"not_run={not_run} deferred={deferred}", flush=True)
                return 1
        print(f"driver done: ran={ran} skipped={skipped} not_run={not_run} deferred={deferred}")
        return 0

    if args.cell:
        reason = _not_run_reason(args.model, args.n, args.batch)
        if reason:
            print(f"refused: {args.model} N={args.n} B={args.batch} is not run ({reason})", file=sys.stderr)
            return 2
        spec = {"model": args.model, "n": args.n, "dtype": args.dtype,
                "device": args.device, "batch": args.batch,
                "recording": args.recording,
                "seeds": [int(s) for s in args.seeds.split(",") if s.strip()],
                "duration_ms": args.duration_ms, "dt_ms": args.dt_ms}
        rec = run_cell(spec)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(rec, indent=1), encoding="utf-8")
            print(f"wrote {args.out} status={rec['status']}")
        else:
            print(json.dumps({k: rec.get(k) for k in
                              ("cell", "status", "run_s_median", "validity")}, indent=1))
        return 0

    ap.error("pass --cell, --driver, --manifest, --check-manifest or --check-validity")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
