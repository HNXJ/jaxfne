"""P-025: every script/artifact/example that (transitively) imports jaxfne
inserts the repo root into sys.path before that import can execute.

Rule:
- SCOPE: all ``*.py`` under ``scripts/``, ``artifacts/``, ``examples/``.
- COVERED: a file is covered if it imports jaxfne at module level (outside
  ``TYPE_CHECKING``, including try/except) or lazily in a function, or if it
  imports a local sibling module that is itself covered (transitive entry
  points such as evidence-figure scripts that pull jaxfne through helpers).
- GUARD: the file inserts ``Path(__file__).resolve().parents[N]`` (N reaches
  the repo root) into ``sys.path`` at a line before the first covering
  import. Lazy-only importers still need the module-level guard.
- ASSERT (scripts/ and artifacts/ only, never examples/): with a
  module-level jaxfne import outside try/except, the file asserts the import
  resolved to the repo tree, never site-packages (the silent-shadowing hole
  that voided bisect rounds in P-016/P-020).
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOTS = ["scripts", "artifacts", "examples"]
ASSERT_ROOTS = ["scripts", "artifacts"]


def _top_jaxfne(tree: ast.Module) -> tuple[bool, bool]:
    """(plain, in_try) module-level runtime jaxfne imports.

    Imports nested in a function/class body are lazy, not top-level, even
    when the def itself sits at module level.
    """
    plain = in_try = False
    parent = {c: m for m in ast.walk(tree) for c in ast.iter_child_nodes(m)}

    def _scope(nd: ast.AST) -> str:
        while nd in parent:
            nd = parent[nd]
            if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                return "lazy"
            if isinstance(nd, ast.Try):
                return "try"
        return "top"

    for node in tree.body:
        if isinstance(node, ast.If) and "TYPE_CHECKING" in ast.dump(node.test):
            continue
        for sub in ast.walk(node):
            hit = isinstance(sub, ast.Import) and any(
                a.name.split(".")[0] == "jaxfne" for a in sub.names
            )
            hit = hit or (
                isinstance(sub, ast.ImportFrom) and (sub.module or "").split(".")[0] == "jaxfne"
            )
            if hit:
                scope = _scope(sub)
                if scope == "try":
                    in_try = True
                elif scope == "top":
                    plain = True
    return plain, in_try


def _lazy_jaxfne(tree: ast.Module) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Import) and any(
                    a.name.split(".")[0] == "jaxfne" for a in sub.names
                ):
                    return True
                if isinstance(sub, ast.ImportFrom) and (sub.module or "").split(".")[0] == "jaxfne":
                    return True
    return False


def _local_targets(path: Path, tree: ast.Module) -> set[Path]:
    """Top-level sibling imports resolvable to repo-local .py files."""
    out: set[Path] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for a in node.names:
                sib = path.parent / (a.name.split(".")[0] + ".py")
                if sib.is_file():
                    out.add(sib)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            sib = path.parent / (node.module.split(".")[0] + ".py")
            if sib.is_file():
                out.add(sib)
    return out


def _load(paths: list[Path]) -> dict[Path, tuple[ast.Module, str]]:
    info: dict[Path, tuple[ast.Module, str]] = {}
    for p in paths:
        try:
            text = p.read_text(encoding="utf-8")
            info[p] = (ast.parse(text), text)
        except (OSError, SyntaxError):
            continue
    return info


def _covered(info: dict[Path, tuple[ast.Module, str]]) -> set[Path]:
    covered = {p for p, (t, _) in info.items() if any(_top_jaxfne(t)) or _lazy_jaxfne(t)}
    changed = True
    while changed:
        changed = False
        for p, (t, _) in info.items():
            if p in covered:
                continue
            if any(q in covered for q in _local_targets(p, t)):
                covered.add(p)
                changed = True
    return covered


def _root_names(tree: ast.Module, text: str, depth: int) -> set[str]:
    """Module-level names bound to the repo root via __file__."""
    out: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            seg = ast.get_source_segment(text, node.value) or ""
            if "__file__" in seg and (
                f"parents[{depth + 1}]" in seg or (depth == 0 and "parent.parent" in seg)
            ):
                out.add(node.targets[0].id)
    return out


def _sys_names(tree: ast.Module) -> set[str]:
    """Top-level names bound to the sys module (plain or aliased)."""
    out: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "sys":
                    out.add(a.asname or "sys")
    return out


def _guard_line(path: Path, tree: ast.Module, text: str) -> int | None:
    """Earliest line inserting the repo root into sys.path, else None."""
    parts = path.relative_to(REPO).parts
    depth = len(parts[1:-1])
    names = _root_names(tree, text, depth)
    sysnames = _sys_names(tree) or {"sys"}
    best = None
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (
            isinstance(func, ast.Attribute)
            and func.attr in ("insert", "append")
            and isinstance(func.value, ast.Attribute)
            and func.value.attr == "path"
            and isinstance(func.value.value, ast.Name)
            and func.value.value.id in sysnames
        ):
            continue
        args = node.args
        arg = args[1] if func.attr == "insert" and len(args) == 2 else args[-1]
        seg = (ast.get_source_segment(text, arg) or "").strip()
        ok = f"parents[{depth + 1}]" in seg and "__file__" in seg
        ok = ok or (depth == 0 and "parent.parent" in seg and "__file__" in seg)
        ok = ok or seg in {f"str({n})" for n in names} | names
        if ok and (best is None or node.lineno < best):
            best = node.lineno
    return best


def _first_cover_line(path: Path, tree: ast.Module, covered: set[Path]) -> int | None:
    """Earliest top-level import line that can pull jaxfne at runtime."""
    best = None
    for node in tree.body:
        if isinstance(node, ast.If) and "TYPE_CHECKING" in ast.dump(node.test):
            continue
        hit = False
        for sub in ast.walk(node):
            if isinstance(sub, ast.Import):
                if any(a.name.split(".")[0] == "jaxfne" for a in sub.names):
                    hit = True
                for a in sub.names:
                    sib = path.parent / (a.name.split(".")[0] + ".py")
                    if sib in covered:
                        hit = True
            if isinstance(sub, ast.ImportFrom):
                if (sub.module or "").split(".")[0] == "jaxfne":
                    hit = True
                elif sub.level == 0 and sub.module:
                    sib = path.parent / (sub.module.split(".")[0] + ".py")
                    if sib in covered:
                        hit = True
        if hit and isinstance(node, (ast.Import, ast.ImportFrom, ast.Try, ast.If)):
            if best is None or node.lineno < best:
                best = node.lineno
    return best


def _all_files() -> list[Path]:
    # artifacts/_temp/ is the gitignored scratch area: local, never shipped, out of scope.
    temp = REPO / "artifacts" / "_temp"
    out: list[Path] = []
    for root in ROOTS:
        out.extend(p for p in sorted((REPO / root).rglob("*.py")) if temp not in p.parents)
    return out


def test_every_covered_file_guards_repo_root():
    info = _load(_all_files())
    covered = _covered(info)
    assert covered, "P-025 gate examined an empty file set"
    bad = []
    for p in sorted(covered):
        tree, text = info[p]
        gl = _guard_line(p, tree, text)
        fl = _first_cover_line(p, tree, covered)
        if gl is None or (fl is not None and not gl < fl):
            bad.append(str(p.relative_to(REPO)))
    assert not bad, f"P-025: {len(bad)} files pull jaxfne without a prior repo-root guard: {bad}"


def _is_jaxfne_mod(
    node: ast.AST,
    aliases: set[str],
    sysnames: set[str],
    bound_mods: set[str] | frozenset[str] = frozenset(),
) -> bool:
    if isinstance(node, ast.Name) and (node.id in aliases or node.id in bound_mods):
        return True
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.slice, ast.Constant)
        and node.slice.value == "jaxfne"
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == "modules"
        and isinstance(node.value.value, ast.Name)
        and node.value.value.id in sysnames
    ):
        return True
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "get"
        and isinstance(node.func.value, ast.Attribute)
        and node.func.value.attr == "modules"
        and isinstance(node.func.value.value, ast.Name)
        and node.func.value.value.id in sysnames
        and len(node.args) in (1, 2)
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "jaxfne"
        and (len(node.args) == 1 or (isinstance(node.args[1], ast.Constant) and node.args[1].value is None))
        and not node.keywords
    )


def _is_path_ctor(node: ast.AST, path_names: set[str], pathlib_names: set[str]) -> bool:
    if isinstance(node, ast.Name) and node.id in path_names:
        return True
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "Path"
        and isinstance(node.value, ast.Name)
        and node.value.id in pathlib_names
    )


def _is_jaxfne_file_expr(
    node: ast.AST,
    aliases: set[str],
    sysnames: set[str],
    bound_mods: set[str],
    bound_files: set[str],
    *,
    allow_or_empty: bool = False,
) -> bool:
    if isinstance(node, ast.Name) and node.id in bound_files:
        return True
    if (
        allow_or_empty
        and isinstance(node, ast.BoolOp)
        and isinstance(node.op, ast.Or)
        and len(node.values) == 2
        and isinstance(node.values[1], ast.Constant)
        and node.values[1].value == ""
    ):
        return _is_jaxfne_file_expr(
            node.values[0], aliases, sysnames, bound_mods, bound_files, allow_or_empty=False
        )
    if (
        isinstance(node, ast.Attribute)
        and node.attr == "__file__"
        and _is_jaxfne_mod(node.value, aliases, sysnames, bound_mods)
    ):
        return True
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "getattr"
        and len(node.args) in (2, 3)
        and isinstance(node.args[1], ast.Constant)
        and node.args[1].value == "__file__"
        and (len(node.args) == 2 or (isinstance(node.args[2], ast.Constant) and node.args[2].value is None))
        and not node.keywords
        and _is_jaxfne_mod(node.args[0], aliases, sysnames, bound_mods)
    ):
        return True
    return False


def _is_jaxfne_path_expr(
    node: ast.AST,
    aliases: set[str],
    sysnames: set[str],
    bound_mods: set[str],
    bound_files: set[str],
    bound_paths: set[str],
    path_names: set[str],
    pathlib_names: set[str],
) -> bool:
    if isinstance(node, ast.Name) and node.id in bound_paths:
        return True
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "resolve"
        and not node.args
        and not node.keywords
    ):
        return _is_jaxfne_path_expr(
            node.func.value,
            aliases,
            sysnames,
            bound_mods,
            bound_files,
            bound_paths,
            path_names,
            pathlib_names,
        )
    if (
        isinstance(node, ast.Call)
        and _is_path_ctor(node.func, path_names, pathlib_names)
        and len(node.args) == 1
        and not node.keywords
    ):
        return _is_jaxfne_file_expr(
            node.args[0], aliases, sysnames, bound_mods, bound_files, allow_or_empty=False
        )
    return False


def _raises_runtime_error(body: list[ast.stmt]) -> bool:
    for stmt in body:
        if isinstance(stmt, ast.Raise):
            exc = stmt.exc
            if exc is None:
                return False
            if isinstance(exc, ast.Name) and exc.id == "RuntimeError":
                return True
            if (
                isinstance(exc, ast.Call)
                and isinstance(exc.func, ast.Name)
                and exc.func.id == "RuntimeError"
            ):
                return True
            return False
        if isinstance(stmt, (ast.Return, ast.Break, ast.Continue)):
            return False
    return False


def _has_site_packages_in_check(
    node: ast.AST,
    aliases: set[str],
    sysnames: set[str],
    bound_mods: set[str],
    bound_files: set[str],
    bound_paths: set[str],
    path_names: set[str],
    pathlib_names: set[str],
) -> bool:
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
        return any(
            _has_site_packages_in_check(
                v, aliases, sysnames, bound_mods, bound_files, bound_paths, path_names, pathlib_names
            )
            for v in node.values
        )
    if not (
        isinstance(node, ast.Compare)
        and len(node.ops) == 1
        and isinstance(node.ops[0], ast.In)
        and isinstance(node.left, ast.Constant)
        and node.left.value == "site-packages"
    ):
        return False
    comp = node.comparators[0]
    if _is_jaxfne_file_expr(
        comp, aliases, sysnames, bound_mods, bound_files, allow_or_empty=True
    ):
        return True
    return (
        isinstance(comp, ast.Attribute)
        and comp.attr == "parts"
        and _is_jaxfne_path_expr(
            comp.value,
            aliases,
            sysnames,
            bound_mods,
            bound_files,
            bound_paths,
            path_names,
            pathlib_names,
        )
    )


def _target_names(node: ast.AST) -> list[str]:
    return [sub.id for sub in ast.walk(node) if isinstance(sub, ast.Name)]


def _param_names(args: ast.arguments) -> list[str]:
    params = list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs)
    if args.vararg is not None:
        params.append(args.vararg)
    if args.kwarg is not None:
        params.append(args.kwarg)
    return [a.arg for a in params]


def _stmt_rebound_names(stmt: ast.stmt) -> list[str]:
    """Conservatively collect names rebound by compound/delete statements."""
    names: list[str] = []
    if isinstance(stmt, ast.Delete):
        for tgt in stmt.targets:
            names.extend(_target_names(tgt))
    elif isinstance(stmt, (ast.For, ast.AsyncFor)):
        names.extend(_target_names(stmt.target))
    elif isinstance(stmt, (ast.With, ast.AsyncWith)):
        for item in stmt.items:
            if item.optional_vars is not None:
                names.extend(_target_names(item.optional_vars))
    elif isinstance(stmt, ast.Try):
        for h in stmt.handlers:
            if h.name:
                names.append(h.name)
            for s in h.body:
                names.extend(_stmt_rebound_names(s))
        for s in (*stmt.body, *stmt.orelse, *stmt.finalbody):
            names.extend(_stmt_rebound_names(s))
    elif isinstance(stmt, ast.Assign):
        for tgt in stmt.targets:
            names.extend(_target_names(tgt))
    elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
        names.extend(_target_names(stmt.target))
    elif isinstance(stmt, ast.AugAssign):
        names.extend(_target_names(stmt.target))
    elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        names.append(stmt.name)
    elif isinstance(stmt, ast.Import):
        names.extend(a.asname or a.name.split(".")[0] for a in stmt.names)
    elif isinstance(stmt, ast.ImportFrom):
        names.extend(a.asname or a.name for a in stmt.names if a.name != "*")
    return names


def _invalidate_name(
    name: str,
    aliases: set[str],
    sysnames: set[str],
    path_names: set[str],
    pathlib_names: set[str],
    bound_mods: set[str],
    bound_files: set[str],
    bound_paths: set[str],
    guarded_funcs: set[str],
    collect_funcs: dict[str, bool] | None = None,
) -> None:
    for s in (
        aliases,
        sysnames,
        path_names,
        pathlib_names,
        bound_mods,
        bound_files,
        bound_paths,
        guarded_funcs,
    ):
        s.discard(name)
    if collect_funcs is not None:
        collect_funcs.pop(name, None)


def _stmts_have_p025_guard(
    stmts: list[ast.stmt],
    *,
    aliases: set[str] | None = None,
    sysnames: set[str] | None = None,
    path_names: set[str] | None = None,
    pathlib_names: set[str] | None = None,
    bound_mods: set[str] | None = None,
    bound_files: set[str] | None = None,
    bound_paths: set[str] | None = None,
    guarded_funcs: set[str] | None = None,
    collect_funcs: dict[str, bool] | None = None,
) -> bool:
    """True when ``stmts`` executes a P-025 guard in sequential scope order."""
    aliases = set(aliases or ())
    sysnames = set(sysnames or ())
    path_names = set(path_names or ())
    pathlib_names = set(pathlib_names or ())
    bound_mods = set(bound_mods or ())
    bound_files = set(bound_files or ())
    bound_paths = set(bound_paths or ())
    guarded_funcs = set(guarded_funcs or ())
    for stmt in stmts:
        if isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
            return False
        if isinstance(stmt, ast.Import):
            for a in stmt.names:
                bound = a.asname or a.name.split(".")[0]
                _invalidate_name(
                    bound,
                    aliases,
                    sysnames,
                    path_names,
                    pathlib_names,
                    bound_mods,
                    bound_files,
                    bound_paths,
                    guarded_funcs,
                    collect_funcs,
                )
                if a.name == "jaxfne":
                    aliases.add(a.asname or "jaxfne")
                elif a.name == "sys":
                    sysnames.add(a.asname or "sys")
                elif a.name == "pathlib":
                    pathlib_names.add(a.asname or "pathlib")
        elif isinstance(stmt, ast.ImportFrom):
            for a in stmt.names:
                if a.name == "*":
                    continue
                bound = a.asname or a.name
                _invalidate_name(
                    bound,
                    aliases,
                    sysnames,
                    path_names,
                    pathlib_names,
                    bound_mods,
                    bound_files,
                    bound_paths,
                    guarded_funcs,
                    collect_funcs,
                )
                if stmt.level == 0 and stmt.module == "pathlib" and a.name == "Path":
                    path_names.add(bound)
        elif isinstance(stmt, ast.AsyncFunctionDef):
            _invalidate_name(
                stmt.name,
                aliases,
                sysnames,
                path_names,
                pathlib_names,
                bound_mods,
                bound_files,
                bound_paths,
                guarded_funcs,
                collect_funcs,
            )
        elif isinstance(stmt, ast.ClassDef):
            _invalidate_name(
                stmt.name,
                aliases,
                sysnames,
                path_names,
                pathlib_names,
                bound_mods,
                bound_files,
                bound_paths,
                guarded_funcs,
                collect_funcs,
            )
        elif isinstance(stmt, ast.FunctionDef):
            _invalidate_name(
                stmt.name,
                aliases,
                sysnames,
                path_names,
                pathlib_names,
                bound_mods,
                bound_files,
                bound_paths,
                guarded_funcs,
                collect_funcs,
            )
            fn_aliases = set(aliases)
            fn_sysnames = set(sysnames)
            fn_path_names = set(path_names)
            fn_pathlib_names = set(pathlib_names)
            fn_bound_mods = set(bound_mods)
            fn_bound_files = set(bound_files)
            fn_bound_paths = set(bound_paths)
            fn_guarded_funcs = set(guarded_funcs)
            for pname in _param_names(stmt.args):
                _invalidate_name(
                    pname,
                    fn_aliases,
                    fn_sysnames,
                    fn_path_names,
                    fn_pathlib_names,
                    fn_bound_mods,
                    fn_bound_files,
                    fn_bound_paths,
                    fn_guarded_funcs,
                )
            ok = _stmts_have_p025_guard(
                stmt.body,
                aliases=fn_aliases,
                sysnames=fn_sysnames,
                path_names=fn_path_names,
                pathlib_names=fn_pathlib_names,
                bound_mods=fn_bound_mods,
                bound_files=fn_bound_files,
                bound_paths=fn_bound_paths,
                guarded_funcs=fn_guarded_funcs,
            )
            if ok:
                guarded_funcs.add(stmt.name)
            if collect_funcs is not None:
                collect_funcs[stmt.name] = ok
        elif isinstance(stmt, ast.Assign):
            if len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                name = stmt.targets[0].id
                is_mod = _is_jaxfne_mod(stmt.value, aliases, sysnames, bound_mods)
                is_file = _is_jaxfne_file_expr(
                    stmt.value, aliases, sysnames, bound_mods, bound_files, allow_or_empty=False
                )
                is_path = _is_jaxfne_path_expr(
                    stmt.value,
                    aliases,
                    sysnames,
                    bound_mods,
                    bound_files,
                    bound_paths,
                    path_names,
                    pathlib_names,
                )
                _invalidate_name(
                    name,
                    aliases,
                    sysnames,
                    path_names,
                    pathlib_names,
                    bound_mods,
                    bound_files,
                    bound_paths,
                    guarded_funcs,
                    collect_funcs,
                )
                if is_mod:
                    bound_mods.add(name)
                if is_file:
                    bound_files.add(name)
                if is_path:
                    bound_paths.add(name)
            else:
                for tgt in stmt.targets:
                    for name in _target_names(tgt):
                        _invalidate_name(
                            name,
                            aliases,
                            sysnames,
                            path_names,
                            pathlib_names,
                            bound_mods,
                            bound_files,
                            bound_paths,
                            guarded_funcs,
                            collect_funcs,
                        )
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            name = stmt.target.id
            if stmt.value is not None:
                is_mod = _is_jaxfne_mod(stmt.value, aliases, sysnames, bound_mods)
                is_file = _is_jaxfne_file_expr(
                    stmt.value, aliases, sysnames, bound_mods, bound_files, allow_or_empty=False
                )
                is_path = _is_jaxfne_path_expr(
                    stmt.value,
                    aliases,
                    sysnames,
                    bound_mods,
                    bound_files,
                    bound_paths,
                    path_names,
                    pathlib_names,
                )
                _invalidate_name(
                    name,
                    aliases,
                    sysnames,
                    path_names,
                    pathlib_names,
                    bound_mods,
                    bound_files,
                    bound_paths,
                    guarded_funcs,
                    collect_funcs,
                )
                if is_mod:
                    bound_mods.add(name)
                if is_file:
                    bound_files.add(name)
                if is_path:
                    bound_paths.add(name)
        elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
            _invalidate_name(
                stmt.target.id,
                aliases,
                sysnames,
                path_names,
                pathlib_names,
                bound_mods,
                bound_files,
                bound_paths,
                guarded_funcs,
                collect_funcs,
            )
        elif isinstance(stmt, (ast.Delete, ast.For, ast.AsyncFor, ast.With, ast.AsyncWith, ast.Try)):
            for name in _stmt_rebound_names(stmt):
                _invalidate_name(
                    name,
                    aliases,
                    sysnames,
                    path_names,
                    pathlib_names,
                    bound_mods,
                    bound_files,
                    bound_paths,
                    guarded_funcs,
                    collect_funcs,
                )
        elif isinstance(stmt, ast.Assert):
            test = stmt.test
            if (
                isinstance(test, ast.Compare)
                and len(test.ops) == 1
                and isinstance(test.ops[0], ast.NotIn)
                and isinstance(test.left, ast.Constant)
                and test.left.value == "site-packages"
                and isinstance(test.comparators[0], ast.Attribute)
                and test.comparators[0].attr == "__file__"
                and _is_jaxfne_mod(test.comparators[0].value, aliases, sysnames, bound_mods)
            ):
                return True
        elif isinstance(stmt, ast.If):
            if "TYPE_CHECKING" in ast.dump(stmt.test):
                continue
            if _has_site_packages_in_check(
                stmt.test,
                aliases,
                sysnames,
                bound_mods,
                bound_files,
                bound_paths,
                path_names,
                pathlib_names,
            ) and _raises_runtime_error(stmt.body):
                return True
        elif (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Name)
            and stmt.value.func.id in guarded_funcs
            and not stmt.value.args
            and not stmt.value.keywords
        ):
            return True
    return False


def _exported_guard_funcs(tree: ast.Module) -> set[str]:
    """Top-level helper functions in ``tree`` that unconditionally enforce P-025."""
    collected: dict[str, bool] = {}
    _stmts_have_p025_guard(tree.body, collect_funcs=collected)
    return {name for name, ok in collected.items() if ok}


def _has_p025_assert(tree: ast.Module) -> bool:
    """True when module-level code asserts or raises RuntimeError if jaxfne resolved to site-packages.

    Accepts:
    - ``assert "site-packages" not in <jaxfne module>.__file__``,
    - ``if ... "site-packages" in <jaxfne file expr> ...: raise RuntimeError(...)``,
    - ``if ... "site-packages" in Path(<jaxfne file expr>).resolve().parts ...: raise RuntimeError(...)``,
    - a top-level call to a locally defined helper function whose body performs one of the above.
    Variables are tracked sequentially within their scope so later or out-of-scope bindings
    cannot satisfy an earlier check, and ``(expr or "")`` is never accepted in assignments
    where it could mask ``None``.
    """
    return _stmts_have_p025_guard(tree.body)


def _imports_sibling_guard(
    path: Path,
    tree: ast.Module,
    guarded_modules: set[Path],
    exported_guards: dict[Path, set[str]],
) -> bool:
    """True when unconditional top-level statements invoke or load a guarded sibling module."""
    imported_funcs: set[str] = set()
    imported_mod_aliases: dict[str, Path] = {}

    def _discard(name: str) -> None:
        imported_funcs.discard(name)
        imported_mod_aliases.pop(name, None)

    for stmt in tree.body:
        if isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
            return False
        if isinstance(stmt, ast.Import):
            for a in stmt.names:
                _discard(a.asname or a.name.split(".")[0])
                sib = path.parent / (a.name.split(".")[0] + ".py")
                if "." not in a.name and sib in guarded_modules:
                    return True
                if "." not in a.name and sib in exported_guards and exported_guards[sib]:
                    imported_mod_aliases[a.asname or a.name] = sib
        elif isinstance(stmt, ast.ImportFrom):
            for a in stmt.names:
                if a.name != "*":
                    _discard(a.asname or a.name)
            if stmt.level == 0 and stmt.module:
                sib = path.parent / (stmt.module.split(".")[0] + ".py")
                if "." not in stmt.module and sib in guarded_modules:
                    return True
                if "." not in stmt.module and sib in exported_guards:
                    for a in stmt.names:
                        if a.name in exported_guards[sib]:
                            imported_funcs.add(a.asname or a.name)
        elif isinstance(
            stmt,
            (
                ast.Assign,
                ast.AnnAssign,
                ast.AugAssign,
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
                ast.Delete,
                ast.For,
                ast.AsyncFor,
                ast.With,
                ast.AsyncWith,
                ast.Try,
            ),
        ):
            for name in _stmt_rebound_names(stmt):
                _discard(name)
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            call = stmt.value
            if call.args or call.keywords:
                continue
            if isinstance(call.func, ast.Name) and call.func.id in imported_funcs:
                return True
            if (
                isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name)
                and call.func.value.id in imported_mod_aliases
                and call.func.attr in exported_guards[imported_mod_aliases[call.func.value.id]]
            ):
                return True
    return False


def _guarded_modules(info: dict[Path, tuple[ast.Module, str]]) -> set[Path]:
    """Files that enforce P-025 at module import time directly or via sibling guard imports."""
    exported_guards = {p: _exported_guard_funcs(t) for p, (t, _) in info.items()}
    guarded = {p for p, (t, _) in info.items() if _has_p025_assert(t)}
    changed = True
    while changed:
        changed = False
        for p, (t, _) in info.items():
            if p in guarded:
                continue
            if _imports_sibling_guard(p, t, guarded, exported_guards):
                guarded.add(p)
                changed = True
    return guarded


def test_scripts_and_artifacts_assert_repo_package():
    info = _load(_all_files())
    covered = _covered(info)
    guarded = _guarded_modules(info)
    checked = 0
    bad = []
    for p in sorted(covered):
        if p.relative_to(REPO).parts[0] not in ASSERT_ROOTS:
            continue
        tree, _ = info[p]
        plain, _ = _top_jaxfne(tree)
        if plain:
            checked += 1
            if p not in guarded:
                bad.append(str(p.relative_to(REPO)))
    assert checked, "P-025 assert gate examined an empty file set"
    assert not bad, f"P-025: {len(bad)} files lack the site-packages assert: {bad}"


def test_p025_assert_matcher_rejects_text_without_the_assert():
    guard = 'assert "site-packages" not in {}.__file__, ("P-025")\n'
    assert not _has_p025_assert(ast.parse("import jaxfne\n# site-packages\n"))
    assert not _has_p025_assert(ast.parse('import jaxfne\nx = "site-packages"\n'))
    assert not _has_p025_assert(ast.parse("import numpy as np\n" + guard.format("np")))
    assert not _has_p025_assert(
        ast.parse('import numpy as np\nif "site-packages" in np.__file__:\n    raise RuntimeError("x")\n')
    )
    assert not _has_p025_assert(
        ast.parse('import jaxfne\nif "site-packages" in jaxfne.__file__:\n    print("warn")\n')
    )
    # Unreachable raise after return/break/continue or non-RuntimeError raise.
    assert not _has_p025_assert(
        ast.parse('import jaxfne\nif "site-packages" in jaxfne.__file__:\n    return\n    raise RuntimeError("P-025")\n')
    )
    assert not _has_p025_assert(
        ast.parse('import jaxfne\nif "site-packages" in jaxfne.__file__:\n    break\n    raise RuntimeError("P-025")\n')
    )
    assert not _has_p025_assert(
        ast.parse('import jaxfne\nif "site-packages" in jaxfne.__file__:\n    raise ValueError("x")\n    raise RuntimeError("P-025")\n')
    )
    # Out-of-order or out-of-scope bound_files must not satisfy an earlier check.
    assert not _has_p025_assert(
        ast.parse('import jaxfne\nif "site-packages" in _f:\n    raise RuntimeError("P-025")\n_f = jaxfne.__file__\n')
    )
    assert not _has_p025_assert(
        ast.parse('import jaxfne\ndef unused():\n    _f = jaxfne.__file__\nif "site-packages" in _f:\n    raise RuntimeError("P-025")\n')
    )
    assert not _has_p025_assert(
        ast.parse('import jaxfne\n_f = jaxfne.__file__\n_f = other\nif "site-packages" in _f:\n    raise RuntimeError("P-025")\n')
    )
    # Uncalled helper function at module level is not a guard.
    assert not _has_p025_assert(
        ast.parse('import jaxfne\ndef _check():\n    if "site-packages" in jaxfne.__file__:\n        raise RuntimeError("P-025")\n')
    )
    # BoolOp(Or) must not mask None via assignment or use non-empty/None/reversed fallback.
    assert not _has_p025_assert(
        ast.parse('import jaxfne\n_f = getattr(jaxfne, "__file__", None) or ""\nif _f is None or "site-packages" in _f:\n    raise RuntimeError("P-025")\n')
    )
    assert not _has_p025_assert(
        ast.parse('import jaxfne\nif "site-packages" in (getattr(jaxfne, "__file__", None) or "safe"):\n    raise RuntimeError("P-025")\n')
    )
    assert not _has_p025_assert(
        ast.parse('import jaxfne\nif "site-packages" in (getattr(jaxfne, "__file__", None) or None):\n    raise RuntimeError("P-025")\n')
    )
    assert not _has_p025_assert(
        ast.parse('import jaxfne\nif "site-packages" in (None or jaxfne.__file__):\n    raise RuntimeError("P-025")\n')
    )
    # Valid guards: direct assert, RuntimeError, Path.parts, local helper called at top level.
    assert _has_p025_assert(ast.parse("import jaxfne as J\n" + guard.format("J")))
    assert _has_p025_assert(
        ast.parse("import sys\nimport jaxfne\n" + guard.format('sys.modules["jaxfne"]'))
    )
    assert _has_p025_assert(
        ast.parse('import jaxfne\n_f = getattr(jaxfne, "__file__", None)\nif _f is None or "site-packages" in _f:\n    raise RuntimeError("P-025")\n')
    )
    assert _has_p025_assert(
        ast.parse('import sys\nimport jaxfne\nif "site-packages" in (getattr(sys.modules["jaxfne"], "__file__", None) or ""):\n    raise RuntimeError("P-025")\n')
    )
    assert _has_p025_assert(
        ast.parse(
            "import sys\n"
            "from pathlib import Path\n"
            "def _req():\n"
            '    f = getattr(sys.modules.get("jaxfne"), "__file__", None)\n'
            "    if f is None:\n"
            '        raise RuntimeError("P-025")\n'
            "    r = Path(f).resolve()\n"
            '    if "site-packages" in r.parts:\n'
            '        raise RuntimeError("P-025")\n'
            "_req()\n"
        )
    )
    assert _has_p025_assert(
        ast.parse(
            "import sys\n"
            "from pathlib import Path\n"
            '_m = sys.modules.get("jaxfne")\n'
            '_f = getattr(_m, "__file__", None)\n'
            "_r = Path(_f).resolve()\n"
            'if "site-packages" in _r.parts:\n'
            '    raise RuntimeError("P-025")\n'
        )
    )


def test_p025_sibling_guard_and_post_import_detection(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "REPO", tmp_path)
    scripts = tmp_path / "scripts"
    scripts.mkdir()

    # Post-import sys.path.insert must fail gl < fl.
    post_imp = scripts / "post_import.py"
    post_imp_src = (
        "import sys\n"
        "from pathlib import Path\n"
        "import jaxfne\n"
        "sys.path.insert(0, str(Path(__file__).resolve().parents[1]))\n"
    )
    post_imp.write_text(post_imp_src, encoding="utf-8")
    post_tree = ast.parse(post_imp_src)
    gl = _guard_line(post_imp, post_tree, post_imp_src)
    fl = _first_cover_line(post_imp, post_tree, {post_imp})
    assert gl is not None and fl is not None and not gl < fl

    # Function-local sys.path.insert after a top-level import fails gl < fl.
    lazy_guard = scripts / "lazy_guard.py"
    lazy_src = (
        "import sys\n"
        "from pathlib import Path\n"
        "import jaxfne\n"
        "def f():\n"
        "    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))\n"
    )
    lazy_guard.write_text(lazy_src, encoding="utf-8")
    lazy_tree = ast.parse(lazy_src)
    lgl = _guard_line(lazy_guard, lazy_tree, lazy_src)
    lfl = _first_cover_line(lazy_guard, lazy_tree, {lazy_guard})
    assert lgl is not None and lfl is not None and not lgl < lfl

    # Sibling guard resolution: real helper, wrong module, lazy/try import, uncalled helper.
    helper = scripts / "_helper.py"
    helper_src = (
        "import sys\n"
        "def _req():\n"
        '    f = getattr(sys.modules.get("jaxfne"), "__file__", None)\n'
        '    if f is None or "site-packages" in f:\n'
        '        raise RuntimeError("P-025")\n'
        "_req()\n"
    )
    wrong = scripts / "_wrong.py"
    wrong_src = "def _req():\n    pass\n"
    helper_uncalled = scripts / "_helper_uncalled.py"
    helper_uncalled_src = (
        "import sys\n"
        "def _req():\n"
        '    f = getattr(sys.modules.get("jaxfne"), "__file__", None)\n'
        '    if f is None or "site-packages" in f:\n'
        '        raise RuntimeError("P-025")\n'
    )
    ok_import = scripts / "ok_import.py"
    ok_import_src = "import jaxfne\nfrom _helper import _req\n"
    ok_call_uncalled = scripts / "ok_call_uncalled.py"
    ok_call_uncalled_src = "import jaxfne\nfrom _helper_uncalled import _req\n_req()\n"
    bad_wrong = scripts / "bad_wrong.py"
    bad_wrong_src = "import jaxfne\nfrom _wrong import _req\n_req()\n"
    bad_try = scripts / "bad_try.py"
    bad_try_src = "import jaxfne\ntry:\n    from _helper import _req\nexcept ImportError:\n    pass\n"
    bad_def = scripts / "bad_def.py"
    bad_def_src = "import jaxfne\ndef run():\n    from _helper import _req\n    _req()\n"
    bad_uncalled = scripts / "bad_uncalled.py"
    bad_uncalled_src = "import jaxfne\nfrom _helper_uncalled import _req\n"

    files = {
        helper: helper_src,
        wrong: wrong_src,
        helper_uncalled: helper_uncalled_src,
        ok_import: ok_import_src,
        ok_call_uncalled: ok_call_uncalled_src,
        bad_wrong: bad_wrong_src,
        bad_try: bad_try_src,
        bad_def: bad_def_src,
        bad_uncalled: bad_uncalled_src,
    }
    for p, src in files.items():
        p.write_text(src, encoding="utf-8")
    info = {p: (ast.parse(src), src) for p, src in files.items()}
    guarded = _guarded_modules(info)
    assert helper in guarded
    assert ok_import in guarded
    assert ok_call_uncalled in guarded
    assert wrong not in guarded
    assert helper_uncalled not in guarded
    assert bad_wrong not in guarded
    assert bad_try not in guarded
    assert bad_def not in guarded
    assert bad_uncalled not in guarded


def test_p025_rejects_async_def_guard():
    assert not _has_p025_assert(
        ast.parse(
            "import jaxfne\n"
            "async def _req():\n"
            '    if "site-packages" in jaxfne.__file__:\n'
            '        raise RuntimeError("P-025")\n'
            "_req()\n"
        )
    )
    async_shadow_tree = ast.parse(
        "import sys\n"
        "def _req():\n"
        '    f = getattr(sys.modules.get("jaxfne"), "__file__", None)\n'
        '    if f is None or "site-packages" in f:\n'
        '        raise RuntimeError("P-025")\n'
        "async def _req():\n"
        "    pass\n"
    )
    assert "_req" not in _exported_guard_funcs(async_shadow_tree)


def test_p025_rejects_early_terminators_before_guard():
    for prefix in ("return", 'raise ValueError("x")', "break", "continue"):
        assert not _has_p025_assert(
            ast.parse(
                "import jaxfne\n"
                "def _req():\n"
                f"    {prefix}\n"
                '    if "site-packages" in jaxfne.__file__:\n'
                '        raise RuntimeError("P-025")\n'
                "_req()\n"
            )
        )
        exported = _exported_guard_funcs(
            ast.parse(
                "import jaxfne\n"
                "def _req():\n"
                f"    {prefix}\n"
                '    if "site-packages" in jaxfne.__file__:\n'
                '        raise RuntimeError("P-025")\n'
            )
        )
        assert "_req" not in exported
    assert not _has_p025_assert(
        ast.parse(
            "import jaxfne\n"
            "return\n"
            'if "site-packages" in jaxfne.__file__:\n'
            '    raise RuntimeError("P-025")\n'
        )
    )


def test_p025_rejects_helper_params_shadowing_globals():
    for sig in ("jaxfne", "jaxfne=None", "*jaxfne", "*, jaxfne=None", "**jaxfne"):
        assert not _has_p025_assert(
            ast.parse(
                "import jaxfne\n"
                f"def _req({sig}):\n"
                '    if "site-packages" in jaxfne.__file__:\n'
                '        raise RuntimeError("P-025")\n'
                "_req()\n"
            )
        )
    assert not _has_p025_assert(
        ast.parse(
            "import sys\n"
            "def _req(sys):\n"
            '    f = getattr(sys.modules.get("jaxfne"), "__file__", None)\n'
            '    if f is None or "site-packages" in f:\n'
            '        raise RuntimeError("P-025")\n'
            "_req()\n"
        )
    )


def test_p025_rejects_reassigned_exported_helper():
    base = (
        "import sys\n"
        "def _req():\n"
        '    f = getattr(sys.modules.get("jaxfne"), "__file__", None)\n'
        '    if f is None or "site-packages" in f:\n'
        '        raise RuntimeError("P-025")\n'
    )
    for tail in (
        "_req = lambda: None\n",
        "_req: object = None\n",
        "class _req:\n    pass\n",
        "from other import _req\n",
        "import other as _req\n",
        "del _req\n",
    ):
        assert "_req" not in _exported_guard_funcs(ast.parse(base + tail)), tail


def test_p025_rejects_shadowed_sibling_guard_imports(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "REPO", tmp_path)
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    helper = scripts / "_helper_uncalled.py"
    helper_src = (
        "import sys\n"
        "def _req():\n"
        '    f = getattr(sys.modules.get("jaxfne"), "__file__", None)\n'
        '    if f is None or "site-packages" in f:\n'
        '        raise RuntimeError("P-025")\n'
    )
    cases = {
        "shadow_fn.py": "import jaxfne\nfrom _helper_uncalled import _req\n_req = lambda: None\n_req()\n",
        "shadow_ann.py": "import jaxfne\nfrom _helper_uncalled import _req\n_req: object = None\n_req()\n",
        "shadow_mod.py": (
            "import jaxfne\nimport _helper_uncalled as h\n"
            "class h:\n    @staticmethod\n    def _req(): pass\nh._req()\n"
        ),
        "shadow_def.py": "import jaxfne\nfrom _helper_uncalled import _req\nasync def _req(): pass\n_req()\n",
        "shadow_reimport.py": "import jaxfne\nfrom _helper_uncalled import _req\nfrom other import _req\n_req()\n",
        "shadow_reimport_mod.py": "import jaxfne\nimport _helper_uncalled as h\nimport other as h\nh._req()\n",
        "shadow_del.py": "import jaxfne\nfrom _helper_uncalled import _req\ndel _req\n_req()\n",
        "shadow_for.py": "import jaxfne\nfrom _helper_uncalled import _req\nfor _req in [lambda: None]: pass\n_req()\n",
        "shadow_with.py": "import jaxfne\nfrom _helper_uncalled import _req\nwith ctx() as _req: pass\n_req()\n",
        "shadow_except.py": (
            "import jaxfne\nfrom _helper_uncalled import _req\n"
            "try: pass\nexcept Exception as _req: pass\n_req()\n"
        ),
    }
    files: dict[Path, str] = {helper: helper_src}
    for name, src in cases.items():
        files[scripts / name] = src
    for p, src in files.items():
        p.write_text(src, encoding="utf-8")
    info = {p: (ast.parse(src), src) for p, src in files.items()}
    guarded = _guarded_modules(info)
    for name in cases:
        assert (scripts / name) not in guarded, name
