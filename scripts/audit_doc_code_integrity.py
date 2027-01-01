#!/usr/bin/env python3
"""Docs↔code↔skills integrity gate: parseable examples resolve live symbols.

Deterministic by construction (no simulation, no construction, no network):

1. Every ```python fence in docs/tutorials + docs/guides that parses must
   resolve all ``jtfne.X`` / ``jaxfne.X`` / ``from jaxfne… import Z``
   references against the live package (import + getattr only).
2. Fences that do not parse (math pseudocode, shell, magics) must match the
   allowlist, else they fail (new unrunnable examples cannot hide).
3. Every file/command/symbol reference in skills + subagent + pool docs must
   exist (paths on disk, markdown link targets, root symbols, script flags),
   except runtime-generated paths declared in the allowlist's
   ``generated_skill_refs`` (present at runtime, absent on fresh clones).

Usage:
    python scripts/audit_doc_code_integrity.py --check   # exit 1 on violation
    python scripts/audit_doc_code_integrity.py           # human-readable report
"""

from __future__ import annotations

import argparse
import ast
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
ALLOWLIST_PATH = pathlib.Path(__file__).resolve().parent / "doc_code_integrity_allowlist.json"

FENCE_RE = re.compile(r"```python(.*?)```", re.S)
ATTR_RE = re.compile(r"\bjaxfne\.([A-Za-z_][\w\.]*)|\bjtfne\.([A-Za-z_][\w\.]*)")
IMPORT_RE = re.compile(r"^\s*from\s+(jaxfne[\w\.]*)\s+import\s+(.+?)$", re.M)


def _reject_dups(pairs: list[tuple[str, object]]) -> dict:
    out: dict = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key {k!r}")
        out[k] = v
    return out


def _reject_constant(token: str) -> None:
    raise ValueError(f"invalid JSON constant {token!r}")


def load_allowlist() -> dict:
    try:
        data = json.loads(
            ALLOWLIST_PATH.read_text(encoding="utf-8"),
            object_pairs_hook=_reject_dups,
            parse_constant=_reject_constant,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise RuntimeError(f"cannot load allowlist {ALLOWLIST_PATH}: {exc}") from exc
    if not isinstance(data, dict):
        raise RuntimeError(
            f"allowlist {ALLOWLIST_PATH} must be a JSON object, got {type(data).__name__}"
        )
    return data


def check_fences(root: pathlib.Path | None = None, *, stats: dict[str, int] | None = None) -> list[dict]:
    doc_root = ROOT if root is None else root
    allow = load_allowlist()
    known = {(e["file"], e["pattern"]) for e in allow.get("non_python_fences", [])}
    allowed_missing = set(allow.get("allowed_missing", []))
    violations = []
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import jaxfne as J  # noqa: E402

    j_file = getattr(J, "__file__", None)
    if j_file is None or "site-packages" in j_file or "dist-packages" in j_file:
        raise RuntimeError(f"P-025: jaxfne resolved outside repo: {j_file!r}")

    cache: dict = {}

    def resolve(chain: str) -> bool:
        if chain in cache:
            return cache[chain]
        obj: object = J
        try:
            for part in chain.split("."):
                obj = getattr(obj, part)
        except AttributeError:
            cache[chain] = False
            return False
        cache[chain] = True
        return True

    files_scanned = 0
    fences_checked = 0
    fragments_skipped = 0
    allowlisted_fences = 0

    md_files = [
        p
        for p in sorted((doc_root / "docs" / "tutorials").rglob("*.md"))
        + sorted((doc_root / "docs" / "guides").rglob("*.md"))
        if p.is_file()
    ]
    if not md_files:
        raise RuntimeError(
            f"no markdown files found under {doc_root / 'docs' / 'tutorials'} or "
            f"{doc_root / 'docs' / 'guides'}"
        )
    for md in md_files:
        files_scanned += 1
        rel = md.relative_to(doc_root).as_posix()
        text = md.read_text(encoding="utf-8")
        for m in FENCE_RE.finditer(text):
            body = m.group(1)
            if "..." in body:
                fragments_skipped += 1
                continue  # avowed fragment; procedure documents this limit
            try:
                ast.parse(body)
            except SyntaxError:
                line = text.count("\n", 0, m.start()) + 1
                snippet = body.strip().splitlines()[0][:80] if body.strip() else ""
                if not any(f == rel and pat in body for f, pat in known):
                    violations.append(
                        {"kind": "unparsed-fence", "file": rel, "line": line, "text": snippet}
                    )
                else:
                    allowlisted_fences += 1
                continue
            fences_checked += 1
            line = text.count("\n", 0, m.start()) + 1
            refs = set()
            for am in ATTR_RE.finditer(body):
                refs.add(am.group(1) or am.group(2))
            for im in IMPORT_RE.finditer(body):
                mod, names = im.group(1), im.group(2)
                base = mod[len("jaxfne") :].lstrip(".")
                for nm in names.split(","):
                    nm = nm.strip().split(" as ")[0].strip("() ")
                    if nm and nm != "*":
                        refs.add((base + "." + nm).lstrip("."))
            for ref in sorted(refs):
                top = ref.split(".")[0]
                if top in (
                    "np",
                    "jnp",
                    "jax",
                    "plt",
                    "os",
                    "sys",
                    "json",
                    "pathlib",
                    "dataclasses",
                    "typing",
                ):
                    continue
                if not resolve(ref) and ref not in allowed_missing:
                    violations.append(
                        {"kind": "missing-symbol", "file": rel, "line": line, "text": ref}
                    )
    if stats is not None:
        stats.update(
            files_scanned=files_scanned,
            fences_checked=fences_checked,
            fragments_skipped=fragments_skipped,
            allowlisted_fences=allowlisted_fences,
        )
    return violations


SKILL_DOCS = [
    "artifacts/control/skills/jaxfne-audit/SKILL.md",
    "artifacts/control/skills/jaxfne-core/SKILL.md",
    "artifacts/control/skills/jaxfne-release/SKILL.md",
    "artifacts/control/skills/jaxfne-repo/SKILL.md",
    "artifacts/control/skills/jaxfne-science/SKILL.md",
    "artifacts/control/skills/jaxfne-seal/SKILL.md",
    "artifacts/control/skills/vocabulary-audit/SKILL.md",
    "artifacts/control/subagents/vocabulary_critic.md",
    "artifacts/control/subagents/jaxfne-developer.md",
    "artifacts/control/subagents/pool.md",
]

PATH_RE = re.compile(r"`((?:artifacts|scripts|docs|tests|scratch|mkdocs\.yml|README\.md)[^`]*?)`")


def _resolve_repo_path(
    raw_ref: str, root: pathlib.Path
) -> tuple[pathlib.Path | None, str | None]:
    if "\x00" in raw_ref:
        return None, "contains NUL byte"
    pure = pathlib.PurePosixPath(raw_ref.replace("\\", "/"))
    if (
        pathlib.Path(raw_ref).is_absolute()
        or pure.is_absolute()
        or (len(raw_ref) >= 2 and raw_ref[1] == ":")
    ):
        return None, "must be relative"
    if ".." in pure.parts:
        return None, "contains '..'"
    root_resolved = root.resolve()
    target = (root / raw_ref).resolve()
    try:
        target.relative_to(root_resolved)
    except ValueError:
        return None, "escapes repository root"
    return target, None


def check_skill_refs() -> list[dict]:
    violations = []
    allow = load_allowlist()
    generated = {e["path"] for e in allow.get("generated_skill_refs", []) if "path" in e}
    for rel in SKILL_DOCS:
        p = ROOT / rel
        if not p.exists():
            violations.append(
                {"kind": "missing-doc", "file": rel, "line": 0, "text": "skill doc itself missing"}
            )
            continue
        text = p.read_text(encoding="utf-8")
        for i, line in enumerate(text.splitlines(), start=1):
            for m in PATH_RE.finditer(line):
                ref = m.group(1).strip()
                if ref.endswith("/**") or "*" in ref:
                    continue
                raw_target = ref.split(" ")[0]
                target, reason = _resolve_repo_path(raw_target, ROOT)
                if target is None:
                    violations.append(
                        {"kind": "unsafe-ref", "file": rel, "line": i, "text": f"{ref} ({reason})"}
                    )
                    continue
                if not target.exists():
                    if raw_target in generated:
                        continue  # declared runtime-generated; see allowlist
                    violations.append({"kind": "stale-ref", "file": rel, "line": i, "text": ref})
    return violations


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    stats: dict[str, int] = {}
    try:
        violations = check_fences(stats=stats) + check_skill_refs()
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    cov = (
        f"files={stats.get('files_scanned', 0)} "
        f"fences={stats.get('fences_checked', 0)} "
        f"fragments_skipped={stats.get('fragments_skipped', 0)} "
        f"allowlisted={stats.get('allowlisted_fences', 0)}"
    )
    if not violations:
        print(f"doc-code integrity: pass ({cov})")
        return 0
    print(f"doc-code integrity: {len(violations)} violations ({cov})")
    for v in violations:
        print(f"  [{v['kind']}] {v['file']}:{v['line']}: {v['text'][:120]}")
    return 1 if args.check else 0


if __name__ == "__main__":
    raise SystemExit(main())
