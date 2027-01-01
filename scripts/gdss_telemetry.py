"""Reusable GDSS before/after telemetry receipt generator and schema validator (G04)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import socket
import sys
import time
from pathlib import Path
from typing import Any

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

REQUIRED_TOP_KEYS = (
    "item_id",
    "baseline_sha",
    "result_sha",
    "environment",
    "workload",
    "repetitions",
    "metric",
    "before_val",
    "after_val",
    "delta_pct",
    "uncertainty",
    "command",
    "guard_passed",
    "reviewer_verdict",
)
REQUIRED_ENV_KEYS = ("host", "cpu", "gpu", "python", "jax", "backend", "dtype")
REQUIRED_UNCERTAINTY_KEYS = ("std", "ci95")
VALID_ITEM_IDS = frozenset({"C02", "C03", "C04", "G03", "G04", "G05"})
VALID_METRICS = frozenset({"compile_s", "warm_exec_s", "peak_vram_mb", "suite_wall_s", "output_bytes", "skill_bytes"})


def _reject_constant(value: str) -> Any:
    raise ValueError(f"non-finite JSON constant not allowed: {value}")


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key!r}")
        out[key] = val
    return out


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _load_json_strict(path: Path) -> dict[str, Any]:
    doc = json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=_reject_constant,
        object_pairs_hook=_no_duplicate_keys,
    )
    if not isinstance(doc, dict):
        raise ValueError(f"expected JSON object root, got {type(doc).__name__}")
    return doc


def validate_receipt(doc: dict[str, Any]) -> list[str]:
    """Return a list of schema/value errors (empty when valid)."""
    if not isinstance(doc, dict):
        return [f"receipt root must be a mapping, got {type(doc).__name__}"]
    errors: list[str] = []
    for k in REQUIRED_TOP_KEYS:
        if k not in doc:
            errors.append(f"missing required key {k!r}")
    if doc.get("item_id") not in VALID_ITEM_IDS:
        errors.append(f"invalid item_id {doc.get('item_id')!r}")
    for sha_k in ("baseline_sha", "result_sha"):
        val = doc.get(sha_k)
        if not isinstance(val, str) or len(val) < 7:
            errors.append(f"{sha_k} must be a non-empty SHA string (>= 7 chars), got {val!r}")
    env = doc.get("environment")
    if not isinstance(env, dict):
        errors.append("environment must be a mapping")
    else:
        for k in REQUIRED_ENV_KEYS:
            val = env.get(k)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"environment missing non-empty string {k!r}")
    reps = doc.get("repetitions")
    if isinstance(reps, bool) or not isinstance(reps, int) or reps < 1:
        errors.append(f"repetitions must be int >= 1, got {reps!r}")
    if doc.get("metric") not in VALID_METRICS:
        errors.append(f"invalid metric {doc.get('metric')!r}")
    for num_k in ("before_val", "after_val", "delta_pct"):
        if num_k in doc and not _is_finite_number(doc[num_k]):
            errors.append(f"{num_k} must be a finite non-bool number, got {doc[num_k]!r}")
    unc = doc.get("uncertainty")
    if not isinstance(unc, dict):
        errors.append("uncertainty must be a mapping")
    else:
        std_val = unc.get("std")
        if "std" not in unc or not _is_finite_number(std_val) or std_val < 0:
            errors.append(f"uncertainty.std must be a finite non-negative number, got {std_val!r}")
        if "ci95" not in unc:
            errors.append("uncertainty missing numeric 'ci95'")
        else:
            ci = unc["ci95"]
            if _is_finite_number(ci):
                if ci < 0:
                    errors.append(f"uncertainty.ci95 half-width must be >= 0, got {ci!r}")
            elif isinstance(ci, (list, tuple)) and len(ci) == 2:
                lo, hi = ci
                if not (_is_finite_number(lo) and _is_finite_number(hi)) or lo > hi:
                    errors.append(f"uncertainty.ci95 interval must have finite lo <= hi, got {ci!r}")
            else:
                errors.append(f"uncertainty.ci95 must be finite non-negative number or [lo, hi], got {ci!r}")
    if not isinstance(doc.get("guard_passed"), bool):
        errors.append("guard_passed must be bool")
    return errors


def build_environment(dtype: str = "float32") -> dict[str, str]:
    """Capture current host, Python, JAX, and device metadata."""
    import jax

    backend = jax.default_backend()
    gpus = [d.device_kind for d in jax.devices() if d.platform == "gpu"]
    return {
        "host": socket.gethostname(),
        "cpu": platform.processor() or platform.machine(),
        "gpu": gpus[0] if gpus else "none",
        "python": platform.python_version(),
        "jax": jax.__version__,
        "backend": "cuda:0" if backend == "gpu" else backend,
        "dtype": dtype,
    }


def summarize_samples(before_samples: list[float], after_samples: list[float]) -> dict[str, Any]:
    """Compute mean, delta_pct, std, and 95% CI from repeated measurements."""
    b = np.asarray(before_samples, dtype=np.float64)
    a = np.asarray(after_samples, dtype=np.float64)
    if b.size == 0 or a.size == 0:
        raise ValueError("before_samples and after_samples must be non-empty")
    b_mean = float(np.mean(b))
    a_mean = float(np.mean(a))
    diff = a - b
    std = float(np.std(diff, ddof=1)) if diff.size > 1 else 0.0
    ci95 = 1.96 * std / math.sqrt(diff.size) if diff.size > 1 else 0.0
    delta_pct = ((a_mean - b_mean) / b_mean * 100.0) if b_mean != 0.0 else 0.0
    return {
        "before_val": b_mean,
        "after_val": a_mean,
        "delta_pct": round(delta_pct, 4),
        "uncertainty": {"std": round(std, 6), "ci95": round(ci95, 6)},
    }


def update_sha256sums(directory: Path) -> Path:
    """Write SHA256SUMS.txt for all .json files in directory."""
    entries = []
    for p in sorted(directory.iterdir()):
        if p.suffix != ".json":
            continue
        if p.is_symlink():
            raise ValueError(f"refusing to hash symlink: {p}")
        if p.is_file():
            entries.append(p)
    lines = []
    for p in entries:
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        lines.append(f"{digest}  {p.name}")
    out = directory / "SHA256SUMS.txt"
    if out.is_symlink():
        raise ValueError(f"refusing to write symlink: {out}")
    out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out


def measure_c03_probe_xfer(
    *,
    baseline_sha: str,
    result_sha: str,
    repetitions: int = 5,
    n_neurons: int = 1000,
    n_steps: int = 500,
    reviewer_verdict: str = "PENDING",
) -> dict[str, Any]:
    """Measure C03 full vs spikes-only output bytes and warm host-transfer wall time."""
    import jax
    import jax.numpy as jnp
    from jaxfne.emitters import EdgeList, IzhikevichParams, simulate_edge_recurrent_izhikevich

    params = IzhikevichParams(
        a=jnp.full(n_neurons, 0.02, dtype=jnp.float32),
        b=jnp.full(n_neurons, 0.2, dtype=jnp.float32),
        c=jnp.full(n_neurons, -65.0, dtype=jnp.float32),
        d=jnp.full(n_neurons, 8.0, dtype=jnp.float32),
        v0=jnp.full(n_neurons, -65.0, dtype=jnp.float32),
        u0=jnp.full(n_neurons, -13.0, dtype=jnp.float32),
        drive=jnp.full(n_neurons, 8.0, dtype=jnp.float32),
        sign=jnp.ones(n_neurons, dtype=jnp.float32),
        W=jnp.zeros((n_neurons, n_neurons), dtype=jnp.float32),
        source_scale=jnp.ones(n_neurons, dtype=jnp.float32),
        labels=("E",) * n_neurons,
    )
    edges = EdgeList(
        pre=jnp.arange(n_neurons, dtype=jnp.int32),
        post=jnp.roll(jnp.arange(n_neurons, dtype=jnp.int32), -1),
        weight=jnp.full(n_neurons, 0.5, dtype=jnp.float32),
        receptor_index=jnp.zeros(n_neurons, dtype=jnp.int32),
        tau_ms=jnp.full(n_neurons, 5.0, dtype=jnp.float32),
    )
    key = jax.random.PRNGKey(0)
    # Warmup both paths.
    vf0, sf0, srcf0, _ = simulate_edge_recurrent_izhikevich(params, edges, n_steps, 0.5, key, record_v=True, record_sources=True)
    _, ss0, _, _ = simulate_edge_recurrent_izhikevich(params, edges, n_steps, 0.5, key, record_v=False, record_sources=False)
    jax.block_until_ready((vf0, sf0, srcf0, ss0))
    parity_ok = bool(np.array_equal(np.asarray(sf0), np.asarray(ss0)))

    before_bytes = []
    after_bytes = []
    before_times = []
    after_times = []
    for _ in range(repetitions):
        t0 = time.perf_counter()
        v_f, s_f, src_f, _ = simulate_edge_recurrent_izhikevich(params, edges, n_steps, 0.5, key, record_v=True, record_sources=True)
        v_h, s_h, src_h = np.asarray(v_f), np.asarray(s_f), np.asarray(src_f)
        t1 = time.perf_counter()
        before_times.append(t1 - t0)
        before_bytes.append(float(v_h.nbytes + s_h.nbytes + src_h.nbytes))

        t2 = time.perf_counter()
        _, s_s, _, _ = simulate_edge_recurrent_izhikevich(params, edges, n_steps, 0.5, key, record_v=False, record_sources=False)
        ss_h = np.asarray(s_s)
        t3 = time.perf_counter()
        after_times.append(t3 - t2)
        after_bytes.append(float(ss_h.nbytes))

    stats = summarize_samples(before_bytes, after_bytes)
    time_stats = summarize_samples(before_times, after_times)
    return {
        "item_id": "C03",
        "baseline_sha": baseline_sha,
        "result_sha": result_sha,
        "environment": build_environment("float32"),
        "workload": f"simulate_edge_recurrent_izhikevich N={n_neurons} T={n_steps} full_vs_spikes_only",
        "repetitions": int(repetitions),
        "metric": "output_bytes",
        **stats,
        "warm_exec_xfer_s": time_stats,
        "command": f"python scripts/gdss_telemetry.py --measure-c03 --baseline-sha {baseline_sha} --result-sha {result_sha} --repetitions {repetitions}",
        "guard_passed": parity_ok,
        "reviewer_verdict": reviewer_verdict,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GDSS telemetry receipt generator and validator")
    parser.add_argument("--check", type=Path, help="Validate an existing GDSS receipt JSON")
    parser.add_argument("--update-sums", type=Path, help="Regenerate SHA256SUMS.txt in directory")
    parser.add_argument("--measure-c03", action="store_true", help="Measure C03 full vs spikes-only bytes/time")
    parser.add_argument("--baseline-sha", default="bdfa1faf6efe70a3b32115bf8adf21bd34c054be")
    parser.add_argument("--result-sha", default="HEAD")
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--reviewer-verdict", default="ACCEPT")
    parser.add_argument("--out", type=Path, help="Output JSON path for --measure-c03")
    args = parser.parse_args(argv)

    if args.check is not None:
        try:
            doc = _load_json_strict(args.check)
        except (ValueError, json.JSONDecodeError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        errs = validate_receipt(doc)
        if errs:
            for e in errs:
                print(f"ERROR: {e}", file=sys.stderr)
            return 1
        print(f"gdss_telemetry: PASS ({args.check.name})")
        return 0

    if args.measure_c03:
        receipt = measure_c03_probe_xfer(
            baseline_sha=args.baseline_sha,
            result_sha=args.result_sha,
            repetitions=args.repetitions,
            reviewer_verdict=args.reviewer_verdict,
        )
        errs = validate_receipt(receipt)
        if errs:
            raise RuntimeError(f"generated invalid receipt: {errs}")
        text = json.dumps(receipt, indent=2, allow_nan=False) + "\n"
        if args.out is not None:
            args.out.write_text(text, encoding="utf-8")
        else:
            print(text)

    if args.update_sums is not None:
        out = update_sha256sums(args.update_sums)
        print(f"updated {out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
