#!/usr/bin/env python3
"""Rank the next directions from the append-only ledger and learn from what closed.

Reads ``artifacts/programme/gaps/next_steps_ledger.jsonl`` and writes ``dashboard/data/next_steps.json``.
It only proposes: it edits no stack, verdict, criterion or sources file.

Score = V * q / C.  V = L * (1 + open items this one unblocks, not counting items that wait for
HN), L = 1 / 0.5 / 0.1 for
untested_or_absent / conditional / extra.  q = (decisive + 1) / (closed + 2) per kind, a clean
negative (``absent``) counts as decisive.  C = hours * median(actual / estimated) of the kind.
Until 20 items have closed, q is shown but not used (rank by V / C).  Every fifth place goes to
the least-tried kind.

    python scripts/next_steps.py --write    # regenerate dashboard/data/next_steps.json
    python scripts/next_steps.py --check    # exit 1 when that file is stale; 2 on a refused ledger
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import statistics
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "artifacts" / "programme" / "gaps" / "next_steps_ledger.jsonl"
OUT = ROOT / "dashboard" / "data" / "next_steps.json"
KINDS = ("replication", "jdna", "tensor", "integrated", "fitting")
L_WEIGHTS = {"untested_or_absent": 1.0, "conditional": 0.5, "extra": 0.1}
RESULTS = ("present", "absent", "undecided")
MIN_CLOSURES = 20  # q is used in the ranking from this many closures on
EVERY = 5


class Refusal(Exception):
    pass


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def read_ledger(path: Path):
    """(opens, closes) as dicts by id, in file order; raises Refusal on any bad line."""
    opens, closes = {}, {}
    for n, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            d = json.loads(raw)
        except json.JSONDecodeError as e:
            raise Refusal(f"line {n}: not JSON ({e})")
        i, op = d.get("id"), d.get("op")
        if not isinstance(i, str) or not i:
            raise Refusal(f"line {n}: missing id")
        if op == "open":
            if i in opens:
                raise Refusal(f"line {n}: duplicate open for {i}")
            if d.get("kind") not in KINDS:
                raise Refusal(f"line {n}: unknown kind {d.get('kind')!r} for {i}")
            for k in ("lesson", "falsifier"):
                if not (isinstance(d.get(k), str) and d[k].strip()):
                    raise Refusal(f"line {n}: missing {k} for {i}")
            if d.get("value") not in L_WEIGHTS:
                raise Refusal(f"line {n}: value of {i} must be one of {sorted(L_WEIGHTS)}")
            h = d.get("hours")
            if h is not None and (not _num(h) or h <= 0):
                raise Refusal(f"line {n}: hours of {i} must be a positive number or null")
            if h is not None and not str(d.get("hours_basis") or "").strip():
                raise Refusal(f"line {n}: hours of {i} need an hours_basis")
            f = d.get("forecast")
            if not _num(f) or not 0 <= f <= 1:
                raise Refusal(f"line {n}: forecast of {i} must be a probability")
            if not isinstance(d.get("unblocks"), list):
                raise Refusal(f"line {n}: unblocks of {i} must be a list")
            if d.get("waits_for") not in (None, "HN"):
                raise Refusal(f"line {n}: waits_for of {i} must be null or HN")
            opens[i] = d
        elif op == "close":
            if i not in opens:
                raise Refusal(f"line {n}: close without open for {i}")
            if i in closes:
                raise Refusal(f"line {n}: {i} is already closed")
            if d.get("result") not in RESULTS:
                raise Refusal(f"line {n}: result of {i} must be one of {RESULTS}")
            if not _num(d.get("hours")) or d["hours"] <= 0:
                raise Refusal(f"line {n}: hours of the close of {i} must be positive")
            for k in ("receipt", "sha"):
                if not (isinstance(d.get(k), str) and d[k].strip()):
                    raise Refusal(f"line {n}: close of {i} has no {k}" + (" path" if k == "receipt" else ""))
            closes[i] = d
        else:
            raise Refusal(f"line {n}: op must be open or close")
    for d in opens.values():
        for u in d["unblocks"]:
            if u not in opens:
                raise Refusal(f"{d['id']} unblocks unknown id {u}")
    return opens, closes


def _order(rows, closed_by_kind):
    """Best score first; every EVERY-th place goes to the best item of the least-tried kind."""
    rest = sorted(rows, key=lambda r: (-r["score"], r["id"]))
    out = []
    while rest:
        reason = "score"
        pick = rest[0]
        if (len(out) + 1) % EVERY == 0:
            kinds = {r["kind"] for r in rest}
            least = min(kinds, key=lambda k: (closed_by_kind[k], k))
            pick = next(r for r in rest if r["kind"] == least)
            reason = "least_tried_kind" if pick is not rest[0] else "score"
        rest.remove(pick)
        out.append(dict(pick, place_reason=reason))
    return out


def build(opens, closes, weights=L_WEIGHTS):
    closed_by_kind = {k: 0 for k in KINDS}
    decisive = {k: 0 for k in KINDS}
    ratios = {k: [] for k in KINDS}
    for i, c in closes.items():
        k = opens[i]["kind"]
        closed_by_kind[k] += 1
        decisive[k] += c["result"] in ("present", "absent")
        if opens[i]["hours"]:
            ratios[k].append(c["hours"] / opens[i]["hours"])
    n_closed = len(closes)
    use_q = n_closed >= MIN_CLOSURES
    rows, waiting, no_hours = [], [], []
    for i, d in opens.items():
        if i in closes:
            continue
        if d["waits_for"]:
            waiting.append({k: d[k] for k in ("id", "kind", "lesson", "waits_for")})
        elif d["hours"] is None:
            no_hours.append({k: d[k] for k in ("id", "kind", "lesson", "hours_basis")})
        else:
            k = d["kind"]
            unblocked = sum(u not in closes and not opens[u]["waits_for"] for u in d["unblocks"])
            L = weights[d["value"]]
            V = L * (1 + unblocked)
            q = (decisive[k] + 1) / (closed_by_kind[k] + 2)
            ratio = statistics.median(ratios[k]) if ratios[k] else 1.0
            C = d["hours"] * ratio
            score = V * (q if use_q else 1.0) / C
            rows.append({"id": i, "kind": k, "lesson": d["lesson"], "falsifier": d["falsifier"],
                         "score": round(score, 9),
                         "terms": {"L": L, "unblocked": unblocked, "V": V, "q": round(q, 9), "q_used": use_q,
                                   "hours": d["hours"], "cost_ratio": round(ratio, 9), "C": round(C, 9)}})
    ranked = _order(rows, closed_by_kind)
    kinds = {r["kind"] for r in rows}
    for n, r in enumerate(ranked, 1):
        r["rank"] = n
    by_score = {}
    for r in ranked:
        by_score.setdefault(r["score"], []).append(r["id"])
    return {"ranked": ranked, "waiting_for_HN": waiting, "needs_hours": no_hours,
            "ties": [ids for ids in by_score.values() if len(ids) > 1],
            "closures": n_closed, "closed_by_kind": closed_by_kind,
            "least_tried_ranked_kind": min(kinds, key=lambda k: (closed_by_kind[k], k)) if kinds else None,
            "unranked_kinds": [k for k in KINDS if k not in kinds],
            "q_used": use_q,
            "note": ("q is used" if use_q else f"q is shown but not used: {n_closed} of {MIN_CLOSURES} closures; "
                     "ranked by V / C")}


def report(ledger: Path):
    opens, closes = read_ledger(ledger)
    out = build(opens, closes)
    def top(o):
        return [r["id"] for r in o["ranked"][:5]]
    base, sens = top(out), {}
    for key in L_WEIGHTS:
        for f in (0.5, 2.0):
            t = top(build(opens, closes, dict(L_WEIGHTS, **{key: L_WEIGHTS[key] * f})))
            sens[f"L[{key}]x{f}"] = {"entering": [i for i in t if i not in base],
                                     "leaving": [i for i in base if i not in t]}
    return {"inputs": {"ledger": ledger.relative_to(ROOT).as_posix() if ledger.is_relative_to(ROOT) else ledger.name,
                       "sha256": hashlib.sha256(ledger.read_bytes()).hexdigest()},
            "weights": L_WEIGHTS, "every_nth_place_to_least_tried_kind": EVERY,
            **out, "top5_sensitivity": sens,
            "proposal_only": "this file proposes an order; it changes no stack, verdict, criterion or sources file"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    ap.add_argument("--ledger", type=Path, default=LEDGER)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    try:
        text = json.dumps(report(a.ledger), indent=1, ensure_ascii=False) + "\n"
    except Refusal as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    if a.write:
        if a.out.is_symlink():
            raise OSError(f"refusing to write symlink: {a.out}")
        a.out.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{a.out.name}.", suffix=".tmp", dir=a.out.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, a.out)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
            raise
        print(f"wrote {a.out}")
        return 0
    if not a.out.is_file() or a.out.read_text(encoding="utf-8") != text:
        print(f"stale: {a.out}; run python scripts/next_steps.py --write", file=sys.stderr)
        return 1
    print("next_steps.json is current")
    return 0


if __name__ == "__main__":
    sys.exit(main())
