"""Shared scaffolding of the scripts/score_*_checks.py scorers.

Each scorer recomputes its checks and writes artifacts/etudes/core_checks/<area>/score.json (one
{error, tolerance, pass, reference} row per check) beside a README. --check recomputes and compares
with the stored file. These functions take the scorer's own state (paths, RTOL, NOISE_FRACTION) as
arguments; each scorer binds them in thin wrappers that read its module globals at call time.
"""

import contextlib
import json
import math
import os
import sys
import tempfile

import jax


def max_err(values):
    """Maximum of values that propagates NaN instead of dropping it like builtin max."""
    vals = [float(v) for v in values]
    if not vals:
        raise ValueError("max_err() arg is an empty sequence")
    if any(math.isnan(v) for v in vals):
        return float("nan")
    return max(vals)


def _reject_non_finite_constant(token):
    raise ValueError(f"non-finite JSON constant: {token!r}")


def _reject_duplicate_keys(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"duplicate JSON key: {k!r}")
        obj[k] = v
    return obj


def _load_json_strict(path):
    return json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=_reject_non_finite_constant,
        object_pairs_hook=_reject_duplicate_keys,
    )


def _is_finite_real(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@contextlib.contextmanager
def x64():
    """x64 on for one block, restored after (jax.enable_x64 is missing from older jax in the declared range)."""
    orig = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", orig)


def compare(old, new, rtol, noise_fraction, skippable=False):
    """Mismatch strings between a stored document and a fresh one; [] means agreement.

    skippable: the scorer's rows may hold "skipped" (an optional dependency absent in this environment).
    """
    if set(old.get("checks", ())) != set(new.get("checks", ())):
        return [f"checks: {sorted(old.get('checks', ()))} != {sorted(new.get('checks', ()))}"]
    bad = []
    for name in old["checks"]:
        o, n = old["checks"][name], new["checks"][name]
        if skippable and "skipped" in n and "skipped" not in o:
            if o.get("pass") is not True:
                bad.append(f"{name}: stored row did not pass (pass={o.get('pass')!r}) and cannot be skipped")
                continue
            # This environment lacks the check's optional dependency; the stored passing row stands.
            continue
        if skippable and ("skipped" in o) != ("skipped" in n):
            bad.append(f"{name}: skipped {('skipped' in o)} != {('skipped' in n)}")
            continue
        if skippable and "skipped" in o:
            if o["skipped"] != n["skipped"]:
                bad.append(f"{name}.skipped: {o['skipped']!r} != {n['skipped']!r}")
            continue
        if o["pass"] != n["pass"]:
            bad.append(f"{name}.pass: {o['pass']!r} != {n['pass']!r}")
        if not (_is_finite_real(o["tolerance"]) and _is_finite_real(n["tolerance"])):
            bad.append(f"{name}.tolerance: non-finite tolerance {o['tolerance']!r} vs {n['tolerance']!r}")
            continue
        for key in ("error", "tolerance"):
            if math.isclose(o[key], n[key], rel_tol=rtol, abs_tol=1e-15):
                continue
            # A rounding-level residual differs across platforms (BLAS, float32); below
            # noise_fraction of the tolerance in both copies it cannot change the verdict.
            floor = noise_fraction * min(o["tolerance"], n["tolerance"])
            if key == "error" and o[key] <= floor and n[key] <= floor:
                continue
            bad.append(f"{name}.{key}: {o[key]!r} != {n[key]!r} past rtol {rtol:g}")
    if old.get("pass") != new.get("pass"):
        bad.append(f"pass: {old.get('pass')!r} != {new.get('pass')!r}")
    return bad


def check(doc, score_path, rtol, noise_fraction, skippable=False):
    """Exit status of --check: 0 when the stored score agrees with the fresh document, else 1."""
    try:
        stored = _load_json_strict(score_path)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        print(f"error: cannot read {score_path}: {exc}", file=sys.stderr)
        return 1
    try:
        bad = compare(stored, doc, rtol, noise_fraction, skippable)
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        print(f"error: invalid score document {score_path}: {exc}", file=sys.stderr)
        return 1
    if bad:
        for line in bad:
            print(f"mismatch: {line}", file=sys.stderr)
        return 1
    print(f"fresh: {score_path} matches a recomputation within rtol {rtol:g} "
          f"(errors under {noise_fraction:g} x tolerance in both copies count as rounding residuals)")
    if skippable:
        unchecked = sorted(name for name, row in doc["checks"].items()
                           if "skipped" in row and "skipped" not in stored["checks"][name])
        if unchecked:
            # The stored rows stand; this environment lacks their optional dependency and did not recompute them.
            print(f"not rechecked here: {', '.join(unchecked)}")
    return 0


def _atomic_write_text(path, payload):
    if path.is_symlink():
        raise OSError(f"refusing to write symlink: {path}")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(payload)
        os.replace(tmp_name, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


def write(doc, out_dir, score_path, readme_path, readme_text):
    """Write score.json, and the README beside it when none exists (an existing README is left as is)."""
    payload = json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if score_path.is_symlink():
        raise OSError(f"refusing to write symlink: {score_path}")
    out_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(score_path, payload)
    if not readme_path.is_file():
        _atomic_write_text(readme_path, readme_text)
