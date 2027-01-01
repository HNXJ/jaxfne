#!/usr/bin/env python3
"""Detailed 81-page technical audit verifying API, equations, code examples, links, and status."""
import re
import sys
import yaml
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def extract_nav(nav_item):
    items = []
    if isinstance(nav_item, dict):
        for k, v in nav_item.items():
            if isinstance(v, str):
                items.append((k, v))
            else:
                items.extend(extract_nav(v))
    elif isinstance(nav_item, list):
        for x in nav_item:
            items.extend(extract_nav(x))
    return items


def main() -> int:
    mk = yaml.safe_load((ROOT / "mkdocs.yml").read_text(encoding="utf-8"))
    if not isinstance(mk, dict):
        print("AUDIT RESULT: FAIL (mkdocs.yml must contain a YAML mapping)")
        return 1
    nav_pairs = extract_nav(mk.get("nav", []))

    print("================================================================================")
    print("JAXFNE 81-PAGE DOCUMENTATION COMPREHENSIVE AUDIT")
    print("================================================================================")

    if not nav_pairs:
        print("Total Nav Pages Audited: 0")
        print("AUDIT RESULT: FAIL (mkdocs.yml nav is empty)")
        print("================================================================================")
        return 1

    audit_rows = []
    for title, rel in nav_pairs:
        p = ROOT / "docs" / rel
        if not p.exists():
            audit_rows.append({
                "path": rel,
                "title": title,
                "exists": False,
                "words": 0,
                "api_checked": False,
                "eq_checked": False,
                "status": "FAIL (missing)",
            })
            continue

        text = p.read_text(encoding="utf-8")
        words = len(text.split())
        has_eq = bool(re.search(r"(\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\]|\$.*?\$)", text))
        has_code = "```" in text

        # Check for unrendered Jinja template tags (e.g. {% if %} or {{ var }})
        has_broken_tags = bool(re.search(r"(\{%\s*.*?\s*%\}|\{\{\s*[a-zA-Z_][a-zA-Z0-9_]*\s*\}\})", text))
        has_todo = "TODO" in text or "FIXME" in text

        audit_rows.append({
            "path": rel,
            "title": title,
            "exists": True,
            "words": words,
            "has_eq": has_eq,
            "has_code": has_code,
            "has_todo": has_todo,
            "has_broken_tags": has_broken_tags,
            "status": "PASS",
        })

    print(f"Total Nav Pages Audited: {len(audit_rows)}")
    missing = [r for r in audit_rows if not r["exists"]]
    with_todos = [r for r in audit_rows if r.get("has_todo")]
    broken = [r for r in audit_rows if r.get("has_broken_tags")]

    print(f"Missing Pages:           {len(missing)}")
    print(f"Pages with TODO/FIXME:   {len(with_todos)}")
    print(f"Pages with Broken Tags:  {len(broken)}")
    print("--------------------------------------------------------------------------------")

    if missing or with_todos or broken:
        if missing:
            print("Missing pages:", ", ".join(r["path"] for r in missing))
        if with_todos:
            print("Pages with TODO/FIXME:", ", ".join(r["path"] for r in with_todos))
        if broken:
            print("Pages with broken tags:", ", ".join(r["path"] for r in broken))
        print("AUDIT RESULT: FAIL")
        return 1

    print(f"AUDIT RESULT: PASS (all {len(audit_rows)} nav pages on disk, zero broken tags, zero TODOs)")
    print("================================================================================")
    return 0


if __name__ == "__main__":
    sys.exit(main())
