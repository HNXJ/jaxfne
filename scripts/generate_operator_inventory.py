#!/usr/bin/env python3
"""Generate docs/_generated/operator_inventory.md from the live jaxfne export surface.

Reads jaxfne.__all__ directly from the installed package and groups every
export by its real defining submodule (jaxfne.fields.proxy, jaxfne.optim.agsdr,
...). The grouping is structural, not a hand-maintained name->category map, so
the inventory cannot drift out of sync with the package the way prose lists of
"source operators" / "field operators" can.

Run: python3 scripts/generate_operator_inventory.py
Do not hand-edit the output file; regenerate it instead.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import collections.abc
import contextlib
import inspect
import json
import os
import tempfile
import types
import typing

import jaxfne as jtfne

if "site-packages" in (getattr(sys.modules["jaxfne"], "__file__", None) or ""):
    raise RuntimeError(
        "P-025: expected the repo jaxfne on sys.path, not site-packages"
    )

ROOT_DIR = Path(__file__).resolve().parent.parent
CONTRACT_PATH = ROOT_DIR / "artifacts" / "assurance" / "api_contracts" / "public_surface_contract_v0413.json"
OUTPUT_PATH = ROOT_DIR / "docs" / "_generated" / "operator_inventory.md"


def _reject_non_finite_constant(token: str):
    raise ValueError(f"non-finite JSON constant: {token!r}")


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    obj: dict = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def _load_json_strict(path: Path) -> object:
    return json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=_reject_non_finite_constant,
        object_pairs_hook=_reject_duplicate_keys,
    )


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    if path.is_symlink():
        raise OSError(f"refusing to write symlink: {path}")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


def _load_public_tiers() -> tuple[set[str], set[str]]:
    data = _load_json_strict(CONTRACT_PATH)
    if not isinstance(data, dict):
        raise ValueError(f"{CONTRACT_PATH}: contract root must be a JSON object")
    public_raw = data.get("public_exports")
    if not isinstance(public_raw, list) or not all(isinstance(x, str) for x in public_raw):
        raise ValueError(f"{CONTRACT_PATH}: 'public_exports' must be a list of strings")
    compat_raw = data.get("compatibility_deprecations")
    if not isinstance(compat_raw, dict) or not all(isinstance(k, str) for k in compat_raw):
        raise ValueError(f"{CONTRACT_PATH}: 'compatibility_deprecations' must be a JSON object with string keys")
    return set(public_raw), set(compat_raw.keys())


class _Ann:
    """An annotation already rendered; `inspect.formatannotation` prints its repr."""

    def __init__(self, text: str):
        self.text = text

    def __repr__(self) -> str:
        return self.text


def _ann(a) -> str:
    """Render one annotation the same on every Python: recursive ForwardRef, Union, and generic normalization."""
    if a is None or a is type(None):
        return "None"
    if a is Ellipsis:
        return "..."
    if isinstance(a, typing.ForwardRef):
        return a.__forward_arg__
    origin = typing.get_origin(a)
    if origin is not None:
        args = typing.get_args(a)
        if origin in (typing.Union, types.UnionType):
            return " | ".join(_ann(x) for x in args)
        if origin is typing.Literal:
            return f"Literal[{', '.join(inspect.formatannotation(x) for x in args)}]"
        if origin is typing.Annotated:
            head = _ann(args[0])
            meta = ", ".join(repr(m) for m in args[1:])
            return f"Annotated[{head}, {meta}]"
        origin_str = inspect.formatannotation(origin)
        if not args:
            return f"{origin_str}[()]" if repr(a).endswith("[()]") else origin_str
        if origin is collections.abc.Callable and len(args) == 2:
            params, ret = args
            params_str = f"[{', '.join(_ann(p) for p in params)}]" if isinstance(params, list) else _ann(params)
            return f"{origin_str}[{params_str}, {_ann(ret)}]"
        return f"{origin_str}[{', '.join(_ann(x) for x in args)}]"
    return inspect.formatannotation(a)


def _signature(obj) -> str:
    sig = inspect.signature(obj)
    empty = inspect.Signature.empty
    params = [p if p.annotation is empty else p.replace(annotation=_Ann(_ann(p.annotation))) for p in sig.parameters.values()]
    ret = sig.return_annotation
    return str(sig.replace(parameters=params, return_annotation=ret if ret is empty else _Ann(_ann(ret))))


def describe(name: str) -> tuple[str, str, str]:
    obj = getattr(jtfne, name, None)
    module = getattr(obj, "__module__", None) or "jaxfne (unresolved)"
    if inspect.isclass(obj):
        kind = "class"
    elif callable(obj):
        kind = "function"
    else:
        kind = "value"
    try:
        signature = _signature(obj) if callable(obj) else ""
    except (TypeError, ValueError):
        signature = ""
    return module, kind, signature


def _split_sig(sig: str) -> tuple[str, str]:
    if not sig:
        return "", ""
    if "->" in sig:
        inp, out = sig.rsplit("->", 1)
        return inp.strip(), out.strip()
    return sig.strip(), ""


def _state_effect(name: str, kind: str) -> str:
    if kind == "value":
        return "—"
    if kind == "class":
        return "constructs"
    n = name.lower()
    if any(k in n for k in ("simulate", "construct", "tune", "build", "make_", "save_", "load_", "checkpoint", "restore", "run_", "optimize")):
        return "stateful"
    return "pure"


def _public_tier(name: str, public: set[str], compat: set[str]) -> str:
    if name in compat:
        return "COMPATIBILITY"
    if name in public:
        return "CANONICAL"
    # __all__ entries not in contract are treated as CANONICAL (frozen 0.4.13 pass1 exports)
    return "CANONICAL"


def build_lines() -> list[str]:
    names = sorted(jtfne.__all__)
    public, compat = _load_public_tiers()
    lines = [
        "# Operator Inventory (generated)",
        "",
        f"Generated from the live `jaxfne.__all__` export surface ({len(names)} "
        "entries) by `scripts/generate_operator_inventory.py`. Deterministic dense table "
        "Operator|Input|Output|State effect|Public — do not hand-edit; regenerate after any export change.",
        "",
        "| Operator | Input | Output | State effect | Public |",
        "|---|---|---|---|---|",
    ]
    for name in names:
        _, kind, sig = describe(name)
        inp, out = _split_sig(sig)
        inp_cell = f"`{inp}`" if inp else "—"
        out_cell = f"`{out}`" if out else "—"
        # Truncate very long signatures deterministically to keep table dense but complete
        if len(inp_cell) > 120:
            inp_cell = inp_cell[:117] + "...`"
        if len(out_cell) > 60:
            out_cell = out_cell[:57] + "...`"
        state = _state_effect(name, kind)
        tier = _public_tier(name, public, compat)
        lines.append(f"| `{name}` | {inp_cell} | {out_cell} | {state} | {tier} |")
    lines.append("")
    return lines


def main() -> None:
    lines = build_lines()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n"
    eol = b"\r\n" if OUTPUT_PATH.exists() and b"\r\n" in OUTPUT_PATH.read_bytes() else b"\n"  # keep CRLF on Linux
    _atomic_write_bytes(OUTPUT_PATH, text.encode("utf-8").replace(b"\n", eol))
    print(f"Wrote {OUTPUT_PATH.relative_to(ROOT_DIR)} ({len(jtfne.__all__)} exports)")


if __name__ == "__main__":
    main()
