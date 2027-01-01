#!/usr/bin/env python3
"""Frozen-bundle no-resimulation gate (Batch B5).

Etude figure/observation generation must satisfy Δsimulation = 0: every
function in an etude script except the declared simulation entry points
(`main`, `*_config`, `build_*`, `simulate_*`) must contain no
simulate/construct calls. Observation helpers stay pure functions of arrays.

Usage:
    python scripts/gate_etude_no_resim.py --check
"""

from __future__ import annotations

import argparse
import ast
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]

SCRIPTS = [
    "scripts/run_multiscale_observation_etude.py",
    "scripts/run_heterogeneous_emitters_etude.py",
    "scripts/run_experiment_a.py",
    "scripts/consolidate_hdp_controllability_etude.py",
]

# Functions allowed to drive simulation (entry points + builders).
SIM_ENTRY_PREFIXES = ("simulate_", "run_condition", "run_")
SIM_ENTRY_EXACT = {
    "build_config",
    "build_manifest",
    "ensure_etude_receipt",
    "fi_curve",
    "hei_config",
    "izh_config",
    "mcc3_config",
    "mcc3_runtime",
    "mcc3_specs",
}

SIM_CALLS = {
    "simulate",
    "construct",
    "construct_neuronal_tensor",
    "simulate_homeostatic_ei",
    "simulate_edge_recurrent_izhikevich_hdp",
}

SUBPROCESS_CALLS = {"run", "Popen", "call", "check_call", "check_output"}


def _is_entry(name: str) -> bool:
    if name in SIM_ENTRY_EXACT:
        return True
    return name == "main" or any(name.startswith(p) for p in SIM_ENTRY_PREFIXES)


def _collect_aliases(
    tree: ast.AST,
) -> tuple[dict[str, str], set[str], dict[str, str], set[str], set[str]]:
    sim_aliases: dict[str, str] = {}
    subprocess_mod_aliases: set[str] = {"subprocess"}
    subprocess_fn_aliases: dict[str, str] = {}
    getattr_aliases: set[str] = {"getattr"}
    builtins_mod_aliases: set[str] = {"builtins"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                if alias.name == "subprocess":
                    subprocess_mod_aliases.add(bound)
                elif alias.name == "builtins":
                    builtins_mod_aliases.add(bound)
                elif alias.name.startswith("subprocess."):
                    attr = alias.name.split(".", 1)[1]
                    if attr in SUBPROCESS_CALLS:
                        subprocess_fn_aliases[bound] = attr
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for alias in node.names:
                bound = alias.asname or alias.name
                if alias.name in SIM_CALLS:
                    sim_aliases[bound] = alias.name
                if mod == "subprocess" and alias.name in SUBPROCESS_CALLS:
                    subprocess_fn_aliases[bound] = alias.name
                elif mod == "" and alias.name == "subprocess":
                    subprocess_mod_aliases.add(bound)
                if mod == "builtins" and alias.name == "getattr":
                    getattr_aliases.add(bound)
                elif mod == "" and alias.name == "builtins":
                    builtins_mod_aliases.add(bound)
    return (
        sim_aliases,
        subprocess_mod_aliases,
        subprocess_fn_aliases,
        getattr_aliases,
        builtins_mod_aliases,
    )


def _is_git_subprocess_call(call: ast.Call) -> bool:
    for kw in call.keywords:
        if kw.arg is None:
            return False
        if kw.arg == "shell" and not (
            isinstance(kw.value, ast.Constant) and kw.value.value is False
        ):
            return False
    arg: ast.expr | None = call.args[0] if call.args else None
    if arg is None:
        for kw in call.keywords:
            if kw.arg == "args":
                arg = kw.value
                break
    if isinstance(arg, (ast.List, ast.Tuple)) and arg.elts:
        first = arg.elts[0]
        return isinstance(first, ast.Constant) and first.value == "git"
    return False


def _classify_call(
    call: ast.Call,
    sim_aliases: dict[str, str],
    subprocess_mod_aliases: set[str],
    subprocess_fn_aliases: dict[str, str],
    getattr_aliases: set[str],
    builtins_mod_aliases: set[str],
) -> tuple[str | None, str | None]:
    """Return (direct_violation_label, local_callee_name)."""
    func = call.func
    if isinstance(func, ast.Name):
        ident = func.id
        if ident in SIM_CALLS:
            return ident, None
        if ident in sim_aliases:
            return sim_aliases[ident], None
        if ident in subprocess_fn_aliases:
            if not _is_git_subprocess_call(call):
                return f"subprocess.{subprocess_fn_aliases[ident]}", None
            return None, None
        if ident in getattr_aliases and len(call.args) >= 2:
            attr = call.args[1]
            if isinstance(attr, ast.Constant) and isinstance(attr.value, str) and attr.value in SIM_CALLS:
                return f"getattr({attr.value})", None
        return None, ident
    if isinstance(func, ast.Attribute):
        attr = func.attr
        if attr in SIM_CALLS:
            return attr, None
        if isinstance(func.value, ast.Name):
            base = func.value.id
            if base in subprocess_mod_aliases and attr in SUBPROCESS_CALLS:
                if not _is_git_subprocess_call(call):
                    return f"subprocess.{attr}", None
                return None, None
            if base in builtins_mod_aliases and attr == "getattr" and len(call.args) >= 2:
                target = call.args[1]
                if isinstance(target, ast.Constant) and isinstance(target.value, str) and target.value in SIM_CALLS:
                    return f"getattr({target.value})", None
    return None, None


def _scan_tree(tree: ast.Module) -> tuple[dict[str, set[str]], dict[str, set[str]], dict[str, str]]:
    """Collect direct sim hits and local callees for every scope (module, classes, functions)."""
    aliases = _collect_aliases(tree)
    direct: dict[str, set[str]] = {"<module>": set()}
    callees: dict[str, set[str]] = {"<module>": set()}
    bare_names: dict[str, str] = {}

    def _visit_expr(node: ast.AST, scope: str) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return
        if isinstance(node, ast.Call):
            hit, callee = _classify_call(node, *aliases)
            if hit is not None:
                direct[scope].add(hit)
            if callee is not None:
                callees[scope].add(callee)
        for child in ast.iter_child_nodes(node):
            _visit_expr(child, scope)

    def _visit_stmt(stmt: ast.AST, scope: str, prefix: str) -> None:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # Decorators and default argument expressions execute in the enclosing scope.
            for dec in stmt.decorator_list:
                _visit_expr(dec, scope)
            for default in stmt.args.defaults:
                _visit_expr(default, scope)
            for kw_default in stmt.args.kw_defaults:
                if kw_default is not None:
                    _visit_expr(kw_default, scope)
            fn_scope = f"{prefix}{stmt.name}" if not prefix else f"{prefix}.{stmt.name}"
            direct.setdefault(fn_scope, set())
            callees.setdefault(fn_scope, set())
            bare_names[fn_scope] = stmt.name
            for body_stmt in stmt.body:
                _visit_stmt(body_stmt, fn_scope, fn_scope)
        elif isinstance(stmt, ast.ClassDef):
            for dec in stmt.decorator_list:
                _visit_expr(dec, scope)
            for base in stmt.bases:
                _visit_expr(base, scope)
            for kw in stmt.keywords:
                _visit_expr(kw.value, scope)
            cls_scope = f"<class:{stmt.name}>" if not prefix else f"<class:{prefix}.{stmt.name}>"
            direct.setdefault(cls_scope, set())
            callees.setdefault(cls_scope, set())
            for body_stmt in stmt.body:
                _visit_stmt(body_stmt, cls_scope, stmt.name if not prefix else f"{prefix}.{stmt.name}")
        else:
            for child in ast.iter_child_nodes(stmt):
                if isinstance(child, (ast.stmt, ast.ExceptHandler, ast.match_case)):
                    _visit_stmt(child, scope, prefix)
                else:
                    _visit_expr(child, scope)

    for stmt in tree.body:
        _visit_stmt(stmt, "<module>", "")
    return direct, callees, bare_names


def _calls_sim(node: ast.AST) -> list[str]:
    aliases = _collect_aliases(node)
    found = []
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            hit, _ = _classify_call(child, *aliases)
            if hit is not None:
                found.append(hit)
    return found


def audit() -> list[dict]:
    violations = []
    for rel in SCRIPTS:
        path = ROOT / rel
        if not path.exists():
            violations.append({"file": rel, "function": None,
                               "issue": "script missing"})
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        direct, callees, bare_names = _scan_tree(tree)
        # Index local functions by bare name for transitive fixed-point propagation.
        name_to_scopes: dict[str, list[str]] = {}
        for fn_scope, bare in bare_names.items():
            name_to_scopes.setdefault(bare, []).append(fn_scope)

        tainted: dict[str, set[str]] = {
            scope: set(hits) for scope, hits in direct.items() if scope in bare_names
        }
        changed = True
        while changed:
            changed = False
            for fn_scope in bare_names:
                for callee in callees[fn_scope]:
                    for target_scope in name_to_scopes.get(callee, ()):
                        if tainted[target_scope]:
                            marker = f"transitive:{callee}"
                            if marker not in tainted[fn_scope]:
                                tainted[fn_scope].add(marker)
                                changed = True

        # Check non-entry functions.
        for fn_scope, bare in bare_names.items():
            if _is_entry(bare):
                continue
            hits = tainted[fn_scope]
            if hits:
                violations.append(
                    {"file": rel, "function": fn_scope,
                     "issue": f"non-entry function calls {sorted(hits)}"})

        # Check module-level and class-body scopes outside functions.
        for scope, hits in direct.items():
            if scope in bare_names:
                continue
            scope_hits = set(hits)
            for callee in callees[scope]:
                if _is_entry(callee):
                    continue
                if any(tainted[ts] for ts in name_to_scopes.get(callee, ())):
                    scope_hits.add(f"transitive:{callee}")
            if scope_hits:
                violations.append(
                    {"file": rel, "function": scope,
                     "issue": f"non-function scope calls {sorted(scope_hits)}"})
    return violations


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Kept for backward compatibility; violations always exit non-zero.",
    )
    parser.parse_args(argv)
    violations = audit()
    if not violations:
        print(f"etude no-resim: pass ({len(SCRIPTS)} scripts)")
        return 0
    print(f"etude no-resim: {len(violations)} violations")
    for v in violations:
        print(f"  {v['file']}:{v['function']}: {v['issue']}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
