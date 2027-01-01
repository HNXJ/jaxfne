#!/usr/bin/env python3
"""Build dashboard/data/replications.json from dashboard/sources.json and the lane score files.

Every lane file is read with `git show <lane.sha>:<path>` (cwd = the repo root). Values are copied
from the scorer JSONs, never re-scored. This script does not import jaxfne, so the repo-root guard
(P-025) is not needed; the repo root is taken as the parent of this script's directory.

  python scripts/build_dashboard_data.py             write the data file
  python scripts/build_dashboard_data.py --check     exit 1 if the committed file is stale
  python scripts/build_dashboard_data.py --out PATH  write or check PATH instead

--check regenerates in memory and compares with the committed file, ignoring "generated". On a
difference it names the first differing path. --check also validates the built document against
dashboard/replications.schema.json (every git SHA is 40-hex). Each receipt a paper names carries the
sha256 of the bytes git holds at that paper's lane SHA, the bytes its receipt URL links to; a changed
lane blob makes the check fail. Any input error exits 1 and names the paper, file and key.

The study list ("studies") is the table under "## Research studies (study list)" in
docs/reference/references.md; parse_studies refuses a row it cannot read.

The reference audit ("audit") copies the OCMA council's consensus.json and the round-1 agreement from
agreement.json, and reads each audited row from its line of the same page; build_audit refuses a row it
cannot read or whose author, year or section the page does not hold.
"""

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = "jaxfne-replications/2"
SOURCES_SCHEMA = "jaxfne-dashboard-sources/2"
# Status classes (Hamm 2026-10-16). reproduced, reproduced (conditional), mixed and pending need a
# signed preregistration; a conditional reproduction states its condition in verdict_note. mixed (Hamm
# 2026-10-19): a signed preregistration scored with some primary criteria reproduced and others
# missed; verdict_note names which. pending (Hamm 2026-11-03): a signed preregistration scored without
# a pass; the paper stays open, with a stage and no verdict, until a failure is proven. No paper class
# is "failed" through 0.6: criteria and panels fail, papers stay pending. An in-progress paper has a
# stage and no verdict. A not-started paper has no verdict and no criteria.
CLASSES = ("reproduced", "reproduced (conditional)", "mixed", "pending", "in progress", "not started",
           "core method")
SCORED_CLASSES = ("reproduced", "reproduced (conditional)", "mixed", "pending")
RETIRED_CLASSES = {"failed": "retired (Hamm 2026-11-03): a paper scored without a pass stays 'pending' "
                             "until a failure is proven"}
TOL = 1e-9
FLOOR_REASON = "E-rate floor not met"
NO_VALUE = "—"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts._eol import write_bytes  # noqa: E402
SOURCES = ROOT / "dashboard" / "sources.json"
DEFAULT_OUT = ROOT / "dashboard" / "data" / "replications.json"
REFERENCES = ROOT / "docs" / "reference" / "references.md"
SCHEMA_FILE = ROOT / "dashboard" / "replications.schema.json"
STUDY_HEADING = "## Research studies (study list)"
STUDY_COLUMNS = ["Reference", "Result compared", "Where"]
STUDY_STATUSES = ("reproduced", "reproduced (conditional)", "mixed", "pending", "in progress", "queued",
                  "not started")
MIN_STUDIES = 40
CONSENSUS = ROOT / "artifacts" / "etudes" / "meta" / "literature" / "ocma" / "council" / "consensus.json"
AGREEMENT = ROOT / "artifacts" / "etudes" / "meta" / "literature" / "ocma" / "council" / "agreement.json"
AUDIT_RESULT = ROOT / "artifacts" / "etudes" / "meta" / "literature" / "ocma" / "RESULT.md"
AUDIT_FIELDS = ("line", "first_author", "year", "section", "H1", "H2", "H3", "action")
AUDIT_GROUPS = ("H1", "H2", "H3")


class BuildError(Exception):
    """An input that cannot be read, or a file or key that the sources name and the lane does not hold."""


def _reject_constant(token):
    raise ValueError(f"invalid JSON constant {token!r}")


def _reject_duplicate_keys(pairs):
    obj = {}
    for key, val in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key {key!r}")
        obj[key] = val
    return obj


def load_json_strict(text):
    return json.loads(
        text,
        parse_constant=_reject_constant,
        object_pairs_hook=_reject_duplicate_keys,
    )


def git(args):
    try:
        return subprocess.run(
            ["git", *args], cwd=str(ROOT), capture_output=True, stdin=subprocess.DEVNULL, timeout=60
        )
    except subprocess.TimeoutExpired as exc:
        raise BuildError(f"git {' '.join(args)} timed out after 60s") from exc


def is_num(v):
    if isinstance(v, bool):
        return False
    if isinstance(v, int):
        return True
    return isinstance(v, float) and math.isfinite(v)


def dotted(obj, key):
    """Return (present, value) at a dotted path such as 'r1.pass', 'rates_Hz.E' or 'rows.0.G2'
    (a non-negative integer part indexes a list)."""
    cur = obj
    for part in key.split("."):
        if isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        elif isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return False, None
    return True, cur


def matches(item, where):
    """True when every field in `where` equals the item's field (numbers within TOL)."""
    for key, want in where.items():
        present, got = dotted(item, key)
        if not present:
            return False
        if is_num(want):
            if not is_num(got) or abs(got - want) > TOL:
                return False
        elif got != want:
            return False
    return True


def value_text(v):
    """Three significant figures without trailing zeros, integers in full, null as an em dash."""
    if v is None:
        return NO_VALUE
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if v.is_integer():
            return str(int(v))
        if abs(v) >= 1000:
            return f"{v:.0f}"
        return f"{v:.3g}"
    return str(v)


class Files:
    """Lane files at pinned commits: presence by `git cat-file -e`, content by `git show`."""

    def __init__(self):
        self._commits = set()
        self._present = {}
        self._json = {}
        self._digests = {}

    def digest(self, sha, path):
        """sha256 of the file's bytes at a pinned commit (git show, no text conversion), cached per (sha, path)."""
        if (sha, path) not in self._digests:
            shown = git(["show", f"{sha}:{path}"])
            if shown.returncode != 0:
                err = shown.stderr.decode("utf-8", "replace").strip()
                raise BuildError(f"git show {sha}:{path} failed: {err}")
            self._digests[(sha, path)] = hashlib.sha256(shown.stdout).hexdigest()
        return self._digests[(sha, path)]

    def exists(self, sha, path):
        if sha not in self._commits:
            if git(["cat-file", "-e", f"{sha}^{{commit}}"]).returncode != 0:
                raise BuildError(f"lane sha {sha} is not a commit in this clone")
            self._commits.add(sha)
        if (sha, path) not in self._present:
            self._present[(sha, path)] = git(["cat-file", "-e", f"{sha}:{path}"]).returncode == 0
        return self._present[(sha, path)]

    def load(self, owner, sha, path):
        if (sha, path) not in self._json:
            shown = git(["show", f"{sha}:{path}"])
            if shown.returncode != 0:
                err = shown.stderr.decode("utf-8", "replace").strip()
                raise BuildError(f"{owner}: git show {sha}:{path} failed: {err}")
            try:
                self._json[(sha, path)] = load_json_strict(shown.stdout.decode("utf-8"))
            except ValueError as exc:
                raise BuildError(f"{owner}: {path} at {sha} is not valid JSON ({exc})")
        return self._json[(sha, path)]


class Paper:
    """One paper's file table at its lane SHA. Every read goes through here so errors name the paper."""

    def __init__(self, spec, files, repo_url):
        self.id = spec["id"]
        self.sha = spec["lane"]["sha"]
        self.table = spec["files"]
        self.files = files
        self.repo_url = repo_url

    def entry(self, name):
        if name not in self.table:
            raise BuildError(f"paper {self.id}: file {name} is not in its files table")
        spec = self.table[name]
        if isinstance(spec, str):
            return spec, False
        return spec["path"], bool(spec.get("allow_missing", False))

    def absent(self, name):
        """True for an allow_missing file that is not at the lane SHA. A required missing file raises."""
        path, optional = self.entry(name)
        if self.files.exists(self.sha, path):
            return False
        if optional:
            return True
        raise BuildError(f"paper {self.id}: file {name} ({path}) is missing at lane sha {self.sha}")

    def data(self, name):
        """Parsed file, or None when the file is absent (allow_missing)."""
        if self.absent(name):
            return None
        path, _ = self.entry(name)
        return self.files.load(f"paper {self.id}", self.sha, path)

    def value(self, name, key):
        """Value at a dotted key. None when the file is absent; a missing key raises."""
        obj = self.data(name)
        if obj is None:
            return None
        present, value = dotted(obj, key)
        if not present:
            raise BuildError(f"paper {self.id}: file {name} ({self.entry(name)[0]}) has no key {key}")
        return value

    def runs(self, name, where, what):
        """per_run items matching `where`; None when the file is absent. Matching nothing raises."""
        obj = self.data(name)
        if obj is None:
            return None
        present, runs = dotted(obj, "per_run")
        if not present or not isinstance(runs, list):
            raise BuildError(f"paper {self.id}: file {name} has no per_run list ({what})")
        hits = [r for r in runs if matches(r, where)]
        if not hits:
            raise BuildError(
                f"paper {self.id}: file {name} has no per_run item matching {json.dumps(where)} ({what})"
            )
        return hits

    def field(self, name, item, key):
        present, value = dotted(item, key)
        if not present:
            raise BuildError(f"paper {self.id}: file {name} per_run item has no key {key}")
        return value

    def url(self, path):
        return f"{self.repo_url}/blob/{self.sha}/{path}"

    def evidence(self, name):
        path, _ = self.entry(name)
        return {"path": path, "url": None if self.absent(name) else self.url(path)}

    def prereg_url(self, path):
        return self.url(path) if self.files.exists(self.sha, path) else None


def floor_met(p, floor):
    """True when every selected value is at least `min`; a null does not meet it. None when absent."""
    if floor.get("from") != "per_run":
        raise BuildError(f"paper {p.id}: floor from must be per_run")
    hits = p.runs(floor["file"], floor["where"], "floor")
    if hits is None:
        return None
    met = True
    for item in hits:
        v = p.field(floor["file"], item, floor["key"])
        if v is None:
            met = False
        elif not is_num(v):
            raise BuildError(f"paper {p.id}: file {floor['file']} floor key {floor['key']} is not a number")
        elif v < floor["min"]:
            met = False
    return met


def verdict_of(p, c):
    """(verdict, reason) for one criterion. A floor can turn a true boolean into a fail."""
    reason = c.get("reason", "")
    spec = c["verdict"]
    if p.absent(spec["file"]):
        return "pending", reason
    flag = p.value(spec["file"], spec["key"])
    if flag is None:
        # A scorer row that stays null (a skipped check, such as a missing optional
        # dependency) shows as pending, never as a pass or a synthesized value.
        return "pending", reason
    if spec.get("form") == "pass_fail":
        # Scorers that write "pass" / "fail" / "incomplete"; incomplete scores as a fail.
        if flag not in ("pass", "fail", "incomplete"):
            raise BuildError(f"paper {p.id}: verdict file {spec['file']} key {spec['key']} "
                             f"is not pass, fail or incomplete")
        flag = flag == "pass"
    if not isinstance(flag, bool):
        raise BuildError(f"paper {p.id}: verdict file {spec['file']} key {spec['key']} is not a boolean")
    if "floor" in c:
        met = floor_met(p, c["floor"])
        if met is None:
            return "pending", reason
        if not met:
            return "fail", FLOOR_REASON
    return ("pass" if flag else "fail"), reason


def build_extra(p, e):
    value = p.value(e["file"], e["key"])
    return {"label": e["label"], "value": value, "value_text": value_text(value)}


def build_criterion(p, c):
    vspec = c["value"]
    value = p.value(vspec["file"], vspec["key"])
    verdict, reason = verdict_of(p, c)
    if "reference" in c:
        # A core-method criterion names its independent reference in the scorer file
        # ({"file", "key"}); a literal rides through for other classes.
        refspec = c["reference"]
        reference = p.value(refspec["file"], refspec["key"]) if isinstance(refspec, dict) else refspec
    else:
        reference = None
    return {
        "id": c["id"],
        "group": c.get("group", ""),
        "claim": c["claim"],
        "estimand": c["estimand"],
        "criterion": c["criterion"],
        "value": value,
        "value_text": value_text(value),
        "value_label": c.get("value_label", ""),
        "paper_value": c.get("paper_value"),
        "unit": c.get("unit", ""),
        "extra": [build_extra(p, e) for e in c.get("extra", [])],
        "verdict": verdict,
        "reason": reason,
        "reference": reference,
        "reference_text": value_text(reference),
        "prereg": c.get("prereg"),
        "evidence": p.evidence(vspec["file"]),
    }


def sens_entry(entry, rows):
    return {
        "id": entry["id"],
        "label": entry["label"],
        "status": entry["status"],
        "note": entry.get("note", ""),
        "rows": rows,
    }


def caminos_sensitivity(p, spec, entries, metrics):
    """Rows from one sensitivity file keyed '<id>.<key>'; reference and band from per_run items."""
    src, ref, rng = spec["sensitivity_source"], spec["sensitivity_ref"], spec["sensitivity_range"]
    ref_hits = p.runs(ref["file"], ref["where"], "sensitivity_ref")
    range_hits = p.runs(rng["file"], rng["where"], "sensitivity_range")
    if ref_hits is None or range_hits is None or len(ref_hits) != 1:
        raise BuildError(f"paper {p.id}: sensitivity_ref must select exactly one per_run item from a present file")
    bands = {}
    for m in metrics:
        values = [p.field(rng["file"], it, m["key"]) for it in range_hits]
        if any(v is not None and not is_num(v) for v in values):
            raise BuildError(f"paper {p.id}: sensitivity_range key {m['key']} holds a non-number")
        # A null inside the range leaves the band unknown rather than narrower than it is.
        bands[m["key"]] = None if any(v is None for v in values) else [min(values), max(values)]
    out = []
    for entry in entries:
        prefix = src["key_prefix"].replace("<id>", entry["id"])
        rows = [
            {
                "metric": m["metric"],
                "unit": m.get("unit", ""),
                "value": p.value(src["file"], prefix + m["key"]),
                "ref": p.field(ref["file"], ref_hits[0], m["key"]),
                "ref_range": bands[m["key"]],
            }
            for m in metrics
        ]
        out.append(sens_entry(entry, rows))
    return out


def pcl_sensitivity(p, spec, entries, metrics):
    """One file per entry, with an optional key prefix; the reference is the main file's key."""
    ref_file = spec["sensitivity_ref"]["file"]
    out = []
    for entry in entries:
        prefix = entry.get("keys_prefix", "")
        rows = []
        for m in metrics:
            if prefix and m.get("skip_with_prefix"):
                continue
            rows.append({
                "metric": m["metric"],
                "unit": m.get("unit", ""),
                "value": p.value(entry["file"], prefix + m["key"]),
                "ref": p.value(ref_file, m["key"]),
                "ref_range": None,
            })
        out.append(sens_entry(entry, rows))
    return out


def build_sensitivity(p, spec):
    entries = spec.get("sensitivity", [])
    if not entries:
        return []
    metrics = spec["sensitivity_metrics"]
    if "sensitivity_source" in spec:
        return caminos_sensitivity(p, spec, entries, metrics)
    return pcl_sensitivity(p, spec, entries, metrics)


def trace(p, s, name, group, items, markers, by_x):
    pts = []
    for it in items:
        x = p.field(s["file"], it, s["x"])
        y = p.field(s["file"], it, s["y"])
        if not is_num(x) or (y is not None and not is_num(y)):
            raise BuildError(f"paper {p.id}: series {group} x key {s['x']} or y key {s['y']} is not a number")
        pts.append((x, y))
    if by_x:
        pts.sort(key=lambda t: t[0])
    return {
        "name": name,
        "group": group,
        "x": [t[0] for t in pts],
        "y": [t[1] for t in pts],
        "markers_only": markers,
    }


def line_traces(p, ch):
    traces = []
    for s in ch["series"]:
        group = s["group"]
        if s.get("from") != "per_run":
            raise BuildError(f"paper {p.id}: chart {ch['id']} series {group} needs from per_run")
        if p.absent(s["file"]):
            continue  # an absent allow_missing file drops its series
        hits = p.runs(s["file"], s.get("where", {}), f"chart {ch['id']}")
        markers = bool(s.get("markers_only", False))
        if "split" not in s:
            traces.append(trace(p, s, group, group, hits, markers, by_x=False))
            continue
        if s["split"] != "seed":
            raise BuildError(f"paper {p.id}: chart {ch['id']} series {group} split must be seed")
        for seed in s["seeds"]:
            chosen = [h for h in hits if matches(h, {"seed": seed})]
            if chosen:  # a seed absent from the data is omitted
                traces.append(trace(p, s, f"{group} seed {seed}", group, chosen, markers, by_x=True))
    return traces


def bar_traces(p, ch):
    cats = ch["categories"]
    traces = []
    for s in ch["series"]:
        group = s["group"]
        if "keys" in s:
            if p.absent(s["file"]):
                continue  # an absent allow_missing file drops its series
            n = len(s["keys"])
        elif "pairs" in s:
            n = len(s["pairs"])
        else:
            raise BuildError(f"paper {p.id}: chart {ch['id']} series {group} needs keys or pairs")
        if n != len(cats):
            raise BuildError(f"paper {p.id}: chart {ch['id']} series {group} has {n} values for {len(cats)} categories")
        if "keys" in s:
            ys = [p.value(s["file"], k) for k in s["keys"]]
        else:
            ys = [p.value(f, k) for f, k in s["pairs"]]
        if any(v is not None and not is_num(v) for v in ys):
            raise BuildError(f"paper {p.id}: chart {ch['id']} series {group} has a non-numeric y value")
        traces.append({"name": group, "group": group, "y": ys})
    return traces


def build_chart(p, ch):
    series = ch["series"]
    if not series:
        raise BuildError(f"paper {p.id}: chart {ch['id']} has no series")
    first = series[0]
    first_file = first["file"] if "file" in first else first["pairs"][0][0]
    x, y = ch.get("x", {}), ch.get("y", {})
    out = {
        "id": ch["id"],
        "title": ch["title"],
        "kind": ch["kind"],
        "x": {"label": x.get("label", ""), "unit": x.get("unit", "")},
        "y": {"label": y.get("label", ""), "unit": y.get("unit", ""), "log": bool(y.get("log", False))},
    }
    if ch["kind"] == "lines":
        out["traces"] = line_traces(p, ch)
    elif ch["kind"] == "bars":
        out["categories"] = list(ch["categories"])
        out["traces"] = bar_traces(p, ch)
    else:
        raise BuildError(f"paper {p.id}: chart {ch['id']} has unknown kind {ch['kind']}")
    out["refs"] = list(ch.get("refs", []))
    out["caption"] = ch.get("caption", "")
    out["evidence"] = p.evidence(first_file)
    return out


def model_page(spec):
    """Dashboard-relative path of the model's markdown page, or None. A named page must exist."""
    rel = spec.get("page")
    if rel is None:
        return None
    if not isinstance(rel, str) or not re.fullmatch(r"models/[a-z0-9_]+\.md", rel):
        raise BuildError(f"paper {spec['id']}: page {rel!r} is not models/<name>.md")
    dashboard = (ROOT / "dashboard").resolve()
    target = (ROOT / "dashboard" / rel).resolve()
    if not target.is_file() or not target.is_relative_to(dashboard) or not target.is_relative_to(ROOT.resolve()):
        raise BuildError(f"paper {spec['id']}: page dashboard/{rel} does not exist")
    return rel


def check_class(spec):
    cls = spec.get("class")
    if cls in RETIRED_CLASSES:
        raise BuildError(f"paper {spec['id']}: class {cls!r} is {RETIRED_CLASSES[cls]}")
    if cls not in CLASSES:
        raise BuildError(f"paper {spec['id']}: class {cls!r} is not one of {list(CLASSES)}")
    if cls in ("in progress", "pending"):
        label = "an in-progress" if cls == "in progress" else "a pending"
        if spec.get("verdict") is not None:
            raise BuildError(f"paper {spec['id']}: {label} paper carries no verdict")
        if not spec.get("stage"):
            raise BuildError(f"paper {spec['id']}: {label} paper needs a non-empty stage")
    if cls == "not started" and (spec.get("verdict") is not None or spec.get("criteria")):
        raise BuildError(f"paper {spec['id']}: a not-started paper carries no verdict and no criteria")
    if cls == "core method":
        # Analytic checks of a core method, not a paper replication: no stage, no verdict,
        # no preregistration. Every criterion takes its verdict from the scorer file and names
        # the independent reference it was scored against; a skippable criterion (a check the
        # scorer can refuse, such as a missing optional dependency) names its scorer entry.
        if not spec.get("criteria"):
            raise BuildError(f"paper {spec['id']}: a core-method entry needs non-empty criteria")
        for c in spec["criteria"]:
            if "verdict" not in c:
                raise BuildError(f"paper {spec['id']}: criterion {c.get('id')!r} takes its verdict "
                                 "from the scorer file")
            if not c.get("reference"):
                raise BuildError(f"paper {spec['id']}: criterion {c.get('id')!r} needs a non-empty reference")
            if c.get("may_skip") and not c.get("entry"):
                raise BuildError(f"paper {spec['id']}: a skippable criterion names its scorer entry "
                                 "in 'entry'")
        return cls
    if cls in SCORED_CLASSES and not spec.get("preregs"):
        raise BuildError(f"paper {spec['id']}: class {cls!r} needs a signed preregistration")
    if cls == "reproduced (conditional)" and not spec.get("verdict_note"):
        raise BuildError(f"paper {spec['id']}: a conditional reproduction states its condition in verdict_note")
    if cls == "mixed" and not spec.get("verdict_note"):
        raise BuildError(f"paper {spec['id']}: a mixed verdict names what reproduced and what missed in verdict_note")
    return cls


STAGES = ("P0", "P1", "P2", "P3", "P4", "P5", "P6", "P7")

# Grammar stages a core-method row supports, in the order of the scientific grammar
# (Emitter -> Source -> Field -> Probe -> Objective -> Optimizer), then the adaptive dynamics
# (RBD/HDP) and the numerics every stage runs on.
GRAMMAR = ("Emitter", "Source", "Field", "Probe", "Objective", "Optimizer", "RBD/HDP", "Numerics")


def check_grammar(spec):
    """The grammar stages of a core-method row: a non-empty list from GRAMMAR, in GRAMMAR order.
    Other classes carry none."""
    grammar = spec.get("grammar")
    if spec.get("class") != "core method":
        if grammar is not None:
            raise BuildError(f"paper {spec['id']}: only a core-method entry names grammar stages")
        return None
    if not grammar or any(g not in GRAMMAR for g in grammar):
        raise BuildError(f"paper {spec['id']}: a core-method entry names grammar stages from {list(GRAMMAR)}")
    if list(grammar) != sorted(set(grammar), key=GRAMMAR.index):
        raise BuildError(f"paper {spec['id']}: grammar stages are unique and in grammar order")
    return list(grammar)


def build_stage_artifacts(p, spec):
    """Per-stage files at the lane SHA, in stage order. A stage past the paper's own stage, an
    unknown stage, or a path the lane does not hold is an error."""
    declared = spec.get("stage_artifacts", {})
    if declared and spec.get("stage") not in STAGES:
        raise BuildError(f"paper {p.id}: stage_artifacts need a stage in {list(STAGES)}")
    out = []
    for stage, items in declared.items():
        if stage not in STAGES:
            raise BuildError(f"paper {p.id}: stage_artifacts key {stage!r} is not one of {list(STAGES)}")
        if STAGES.index(stage) > STAGES.index(spec["stage"]):
            raise BuildError(f"paper {p.id}: stage_artifacts list {stage}, past the paper's stage {spec['stage']}")
        links = []
        for item in items:
            if not p.files.exists(p.sha, item["path"]):
                raise BuildError(f"paper {p.id}: {stage} artifact {item['path']} is missing at lane sha {p.sha}")
            links.append({"label": item["label"], "path": item["path"], "url": p.url(item["path"])})
        out.append({"stage": stage, "items": links})
    out.sort(key=lambda s: STAGES.index(s["stage"]))
    return out


def check_dev_lane(spec):
    """A dev lane SHA must be in HEAD's history: a rebased-away SHA survives in a local clone but not in CI's."""
    lane = spec["lane"]
    if lane["branch"] != "dev":
        return
    if git(["cat-file", "-e", f"{lane['sha']}^{{commit}}"]).returncode != 0:
        raise BuildError(f"lane sha {lane['sha']} is not a commit in this clone")
    if git(["merge-base", "--is-ancestor", lane["sha"], "HEAD"]).returncode != 0:
        raise BuildError(f"paper {spec['id']}: dev lane sha {lane['sha']} is not in HEAD's history")


# Main lesson (HN 2026-12-24, artifacts/etudes/meta/lesson_ruling_2026-12-24.md). The state of a lesson
# is derived here from its tests and conditions; it is never stored in the sources and signs nothing.
LESSON_TEST_STATES = ("holds", "holds with a condition", "partly", "fails", "not tested")
LESSON_HOLDING = ("holds", "holds with a condition")
LESSON_CONDITION_KINDS = ("engine", "seed", "parameter", "scale", "numerics", "setup", "scoring")
LESSON_STATES = ("shown", "shown with conditions", "partly shown", "not shown", "not tested")
LESSON_KEYS = ("claim", "source", "chosen", "tests", "conditions")
LESSON_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def lesson_state(tests, conditions):
    """The state of a lesson from its built tests (dicts with state and discriminating) and its conditions.

    shown: every test holds, no conditions. shown with conditions: every test holds or holds with a
    condition. partly shown: some test holds or partly holds. not shown: none holds, one fails. Otherwise
    not tested. A test that would pass without the lesson being true is not discriminating; with no
    discriminating test that holds, the state cannot exceed partly shown."""
    states = [t["state"] for t in tests]
    every = all(s in LESSON_HOLDING for s in states)
    discriminated = any(t["discriminating"] and t["state"] in LESSON_HOLDING for t in tests)
    if every and discriminated:
        return "shown" if all(s == "holds" for s in states) and not conditions else "shown with conditions"
    if any(s in LESSON_HOLDING or s == "partly" for s in states):
        return "partly shown"
    if "fails" in states:
        return "not shown"
    return "not tested"


def lesson_text(p, owner, value, what):
    if not isinstance(value, str) or not value.strip():
        raise BuildError(f"paper {p.id}: {owner} needs a non-empty {what}")
    return value.strip()


def criteria_test_state(p, owner, ids, criteria):
    """State of a lesson test scored by criteria. A repeated id (groups, seeds) holds only when all its
    rows pass; the test holds when every id holds, fails when none holds and one fails."""
    if not isinstance(ids, list) or not ids:
        raise BuildError(f"paper {p.id}: {owner} names no criteria")
    if len(set(ids)) != len(ids):
        raise BuildError(f"paper {p.id}: {owner} repeats a criterion id in {ids}")
    known = sorted({c["id"] for c in criteria})
    each = []
    rows = 0
    for cid in ids:
        hits = [c["verdict"] for c in criteria if c["id"] == cid]
        if not hits:
            raise BuildError(f"paper {p.id}: {owner} names criterion id {cid!r}, which the paper does not "
                             f"score (known: {known})")
        rows += len(hits)
        if all(v == "pass" for v in hits):
            each.append("holds")
        elif all(v == "pending" for v in hits):
            each.append("not tested")
        elif "pass" in hits:
            each.append("partly")
        else:
            each.append("fails")
    if all(s == "holds" for s in each):
        return "holds", f"every one of {rows} scored rows passes ({', '.join(ids)})."
    if all(s == "not tested" for s in each):
        return "not tested", f"no scored row yet ({', '.join(ids)})."
    if any(s in ("holds", "partly") for s in each):
        return "partly", f"some of {rows} scored rows pass ({', '.join(ids)})."
    return "fails", f"no scored row passes ({', '.join(ids)})."


def build_lesson_test(p, spec, criteria, repo_url):
    if not isinstance(spec, dict):
        raise BuildError(f"paper {p.id}: a lesson test is not an object")
    tid = lesson_text(p, "a lesson test", spec.get("id"), "id")
    owner = f"lesson test {tid!r}"
    text = lesson_text(p, owner, spec.get("text"), "text")
    if not isinstance(spec.get("discriminating"), bool):
        raise BuildError(f"paper {p.id}: {owner} needs discriminating true or false")
    ev = spec.get("evidence")
    if not isinstance(ev, dict) or ("criteria" in ev) == ("record" in ev):
        raise BuildError(f"paper {p.id}: {owner} needs evidence with either criteria or a record")
    if "criteria" in ev:
        if set(ev) != {"criteria"}:
            raise BuildError(f"paper {p.id}: {owner} evidence by criteria carries nothing else")
        state, note = criteria_test_state(p, owner, ev["criteria"], criteria)
        record, record_url, ids = None, None, list(ev["criteria"])
    else:
        if set(ev) != {"record", "state", "note"}:
            raise BuildError(f"paper {p.id}: {owner} evidence by record has exactly record, state and note")
        state = ev["state"]
        if state not in LESSON_TEST_STATES:
            raise BuildError(f"paper {p.id}: {owner} state {state!r} is not one of {list(LESSON_TEST_STATES)}")
        note = lesson_text(p, owner, ev["note"], "note")
        record = lesson_text(p, owner, ev["record"], "record path")
        if "\x00" in record or Path(record).is_absolute() or ".." in Path(record).parts or record.endswith("/"):
            raise BuildError(f"paper {p.id}: {owner} record {record!r} is not a file inside the repository")
        target = (ROOT / record).resolve()
        if not target.is_file() or target != ROOT.resolve() / record:
            raise BuildError(f"paper {p.id}: {owner} record {record} is not in the tree")
        record_url, ids = f"{repo_url}/blob/dev/{record}", None
    return {"id": tid, "text": text, "discriminating": spec["discriminating"], "state": state, "note": note,
            "criteria": ids, "record": record, "record_url": record_url}


def build_lesson(p, spec, criteria, repo_url):
    """The main lesson of a paper (None without one). The state is derived from the tests and the listed
    conditions; a lesson is refused on a core-method row, on an unknown or ambiguous criterion id, on an
    unknown kind or state, on a missing record, and on 'holds with a condition' with no condition listed."""
    block = spec.get("lesson")
    if block is None:
        return None
    if spec.get("class") == "core method":
        raise BuildError(f"paper {p.id}: a core-method entry carries no lesson")
    if not isinstance(block, dict):
        raise BuildError(f"paper {p.id}: lesson is not a block")
    extra = sorted(set(block) - set(LESSON_KEYS))
    if extra:
        raise BuildError(f"paper {p.id}: lesson has unknown key(s) {extra}; its state is derived, not stored")
    claim = lesson_text(p, "lesson", block.get("claim"), "claim")
    source = lesson_text(p, "lesson", block.get("source"), "source")
    chosen = block.get("chosen")
    if not isinstance(chosen, str) or not LESSON_DATE.fullmatch(chosen):
        raise BuildError(f"paper {p.id}: lesson chosen must be a date YYYY-MM-DD, not {chosen!r}")
    specs = block.get("tests")
    if not isinstance(specs, list) or not specs:
        raise BuildError(f"paper {p.id}: lesson needs a non-empty tests list")
    tests = [build_lesson_test(p, t, criteria, repo_url) for t in specs]
    seen = set()
    for t in tests:
        if t["id"] in seen:
            raise BuildError(f"paper {p.id}: lesson test id {t['id']!r} repeats")
        seen.add(t["id"])
    conditions = []
    for c in block.get("conditions", []):
        if not isinstance(c, dict) or c.get("kind") not in LESSON_CONDITION_KINDS:
            raise BuildError(f"paper {p.id}: lesson condition kind must be one of {list(LESSON_CONDITION_KINDS)}")
        conditions.append({"kind": c["kind"], "text": lesson_text(p, "lesson condition", c.get("text"), "text")})
    if not conditions and any(t["state"] == "holds with a condition" for t in tests):
        raise BuildError(f"paper {p.id}: a test holds with a condition but the lesson lists no conditions")
    return {"claim": claim, "source": source, "chosen": chosen, "state": lesson_state(tests, conditions),
            "tests": tests, "conditions": conditions}


def notebook_link(spec):
    """Dashboard-relative path of the paper's notebook, or None. A named notebook must exist."""
    slug = spec.get("notebook")
    if slug is None:
        return None
    rel = f"notebooks/{slug}.html"
    if not isinstance(slug, str) or not re.fullmatch(r"[a-z0-9-]+", slug):
        raise BuildError(f"paper {spec['id']}: notebook {slug!r} is not a file dashboard/notebooks/<slug>.html")
    dashboard = (ROOT / "dashboard").resolve()
    target = (ROOT / "dashboard" / rel).resolve()
    if not target.is_file() or not target.is_relative_to(dashboard) or not target.is_relative_to(ROOT.resolve()):
        raise BuildError(f"paper {spec['id']}: notebook {slug!r} is not a file dashboard/notebooks/<slug>.html")
    return rel


def _build_prereg(p, pr):
    out = {"id": pr["id"], "signed": pr["signed"], "path": pr["path"], "url": p.prereg_url(pr["path"])}
    if "retrospective" in pr:
        retro = pr["retrospective"]
        if not isinstance(retro, bool):
            raise BuildError(f"paper {p.id}: prereg {pr['id']!r} retrospective must be a bool, got {retro!r}")
        if retro:
            out["retrospective"] = True
    return out


def build_paper(spec, files, repo_url, specs_by_id=None):
    check_dev_lane(spec)
    p = Paper(spec, files, repo_url)
    cls = check_class(spec)
    criteria = [build_criterion(p, c) for c in spec.get("criteria", [])]
    library = build_library_path(p, spec)
    return {
        "id": spec["id"],
        "title": spec["title"],
        "citation": spec["citation"],
        "class": cls,
        "question": spec.get("question", ""),
        "page": model_page(spec),
        "notebook": notebook_link(spec),
        "release": spec["release"],
        "tier": spec["tier"],
        "stage": spec.get("stage"),
        "grammar": check_grammar(spec),
        "lane": {"branch": spec["lane"]["branch"], "sha": spec["lane"]["sha"]},
        "stage_artifacts": build_stage_artifacts(p, spec),
        "verdict": spec.get("verdict"),
        "verdict_note": spec.get("verdict_note"),
        "summary": spec["summary"],
        "preregs": [_build_prereg(p, pr) for pr in spec.get("preregs", [])],
        "criteria": criteria,
        "sensitivity": build_sensitivity(p, spec),
        "charts": [build_chart(p, ch) for ch in spec.get("charts", [])],
        "open": list(spec.get("open", [])),
        "verdict_summary": build_verdict_summary(spec, criteria, library),
        "replica": build_replica(spec, specs_by_id or {spec["id"]: spec}),
        "lesson": build_lesson(p, spec, criteria, repo_url),
    }


def build_library_path(p, spec):
    """The scored-apart library route (B1): one value from a lane file, mapped to pass/fail/pending.

    The block names its stage, file and dotted key; the value is derived from the scorer file,
    never hand-written. A missing key is refused; a null, or an absent allow_missing file, is
    pending, never a pass. A paper without the block carries no library verdict."""
    block = spec.get("library_path")
    if block is None:
        return None
    if spec.get("class") == "core method":
        raise BuildError(f"paper {p.id}: a core-method entry carries no library_path")
    if not isinstance(block, dict):
        raise BuildError(f"paper {p.id}: library_path is not a block")
    for field in ("stage", "file", "key"):
        if not block.get(field):
            raise BuildError(f"paper {p.id}: library_path needs a non-empty {field!r}")
    if block["stage"] not in STAGES:
        raise BuildError(f"paper {p.id}: library_path stage {block['stage']!r} is not one of {list(STAGES)}")
    name, key = block["file"], block["key"]
    if p.absent(name):
        return {"stage": block["stage"], "verdict": "pending", "evidence": p.evidence(name)}
    flag = p.value(name, key)
    if flag is None:
        # A scorer row that stays null (a skipped check) shows as pending, never as a pass.
        verdict = "pending"
    elif flag == "pass":
        verdict = "pass"
    elif flag in ("fail", "incomplete"):
        # An incomplete library run scores as a fail, as in verdict_of.
        verdict = "fail"
    else:
        raise BuildError(f"paper {p.id}: library file {name} key {key} is not pass, fail or incomplete")
    return {"stage": block["stage"], "verdict": verdict, "evidence": p.evidence(name)}


# Credit per result panel for the replica score; 100 means every result panel of the paper passes.
REPLICA_CREDIT = {"pass": 1.0, "partial": 0.5, "fail": 0.0, "not run": 0.0}


# Panel states (verdict scale, HN 2026-12-25). The strict status above is never changed; the state is
# derived from it plus the optional recovery, conditions and missing keys of a panel and the open block
# of the replica. A source never stores a state.
STATE_ORDER = ("pass", "conditional pass", "recovery pass (minimal)", "recovery pass (considerable)",
               "partial", "recovery open", "fail", "missing", "not run")
RECOVERY_SIZES = ("minimal", "considerable")
RECOVERY_KEYS = ("adjustment", "size", "mechanism_kept", "mechanism_check", "evidence")
OPEN_KEYS = ("paper", "code", "evidence")


def is_text(v):
    return isinstance(v, str) and bool(v.strip())


PANEL_KEYS = ("id", "status", "note", "evidence", "recovery", "conditions", "missing")


def check_evidence(owner, label, path):
    """Evidence must be a regular file inside the repository, named by a plain relative path (no '..', no link)."""
    if not isinstance(path, str) or "\x00" in path or Path(path).is_absolute() or ".." in Path(path).parts or path.endswith("/"):
        raise BuildError(f"{owner}: {label} {path!r} is not a file inside the repository: "
                         "use a relative path without '..'")
    target = (ROOT / path).resolve()
    if not target.exists():
        raise BuildError(f"{owner}: {label} {path!r} does not exist")
    if not target.is_file() or target != ROOT.resolve() / path:
        raise BuildError(f"{owner}: {label} {path!r} is not a file inside the repository")


def check_open_block(pid, block, panels):
    """The replica's open block or None; an incomplete one raises.

    Keys: paper, code and evidence, and optionally no_public_code, the ids of the panels whose model has
    no public code that we found. Those panels do not count as open."""
    if block is None:
        return None
    if not isinstance(block, dict) or not all(is_text(block.get(k)) for k in OPEN_KEYS):
        raise BuildError(f"paper {pid}: replica open block is incomplete (needs {list(OPEN_KEYS)})")
    extra = sorted(set(block) - set(OPEN_KEYS) - {"no_public_code"})
    if extra:
        raise BuildError(f"paper {pid}: replica open block has unknown key(s) {extra}")
    check_evidence(f"paper {pid}", "replica open evidence", block["evidence"])
    if "no_public_code" in block:
        ids = block["no_public_code"]
        if not isinstance(ids, list) or not ids or not all(is_text(i) for i in ids):
            raise BuildError(f"paper {pid}: replica open no_public_code must be a non-empty list of panel ids")
        absent = sorted(set(ids) - {item["id"] for item in panels})
        if absent:
            raise BuildError(f"paper {pid}: replica open no_public_code names unknown panel(s) {absent}")
    return block


def check_recovery(pid, pan, item):
    """True when the panel carries a complete recovery whose evidence exists; raises on a bad block."""
    rec = item.get("recovery")
    if rec is None:
        return False
    if item["status"] != "fail":
        raise BuildError(f"paper {pid}: replica panel {pan} has a recovery on a panel that did not fail")
    if not isinstance(rec, dict) or not all(is_text(rec.get(k)) for k in RECOVERY_KEYS):
        raise BuildError(f"paper {pid}: replica panel {pan} recovery is incomplete (needs {list(RECOVERY_KEYS)})")
    if rec["size"] not in RECOVERY_SIZES:
        raise BuildError(f"paper {pid}: replica panel {pan} recovery size {rec['size']!r} is not one of "
                         f"{list(RECOVERY_SIZES)}")
    check_evidence(f"paper {pid}", f"replica panel {pan} recovery evidence", rec["evidence"])
    return True


def panel_state(pid, item, open_block):
    """The derived state of one panel (see the verdict scale)."""
    pan = item["id"]
    status = item["status"]
    if "state" in item:
        raise BuildError(f"paper {pid}: replica panel {pan} stores a state; it is derived, not stored")
    extra = sorted(set(item) - set(PANEL_KEYS))
    if extra:
        raise BuildError(f"paper {pid}: replica panel {pan} has unknown key(s) {extra}")
    conditions = item.get("conditions")
    if conditions is not None:
        if status != "pass":
            raise BuildError(f"paper {pid}: replica panel {pan} has conditions on a panel that did not pass")
        if not isinstance(conditions, list) or not conditions or not all(is_text(c) for c in conditions):
            raise BuildError(f"paper {pid}: replica panel {pan} conditions must be a non-empty list of texts")
    if "missing" in item:
        if status != "not run":
            raise BuildError(f"paper {pid}: replica panel {pan} has missing on a panel that was run")
        if not is_text(item["missing"]):
            raise BuildError(f"paper {pid}: replica panel {pan} missing must be a non-empty text")
    if check_recovery(pid, pan, item):
        return f"recovery pass ({item['recovery']['size']})"
    if status == "fail":
        is_open = open_block is not None and pan not in open_block.get("no_public_code", [])
        return "recovery open" if is_open else "fail"
    if status == "pass" and conditions:
        return "conditional pass"
    if status == "not run" and "missing" in item:
        return "missing"
    return status


def replica_panels(pid, block):
    """Validated (panels, excluded) of a replica block that lists panels."""
    panels = block.get("panels")
    if not isinstance(panels, list) or not panels:
        raise BuildError(f"paper {pid}: replica needs at least one panel")
    excluded = block.get("excluded", [])
    seen = set()
    for item in panels:
        pan = item.get("id")
        if pan in seen:
            raise BuildError(f"paper {pid}: replica panel id {pan!r} repeats")
        seen.add(pan)
        if item.get("status") not in REPLICA_CREDIT:
            raise BuildError(f"paper {pid}: replica panel {pan} status {item.get('status')!r} is not one of "
                             f"{list(REPLICA_CREDIT)}")
        ev = item.get("evidence")
        if ev is not None:
            check_evidence(f"paper {pid}", f"replica panel {pan} evidence", ev)
    for item in excluded:
        if item.get("id") in seen:
            raise BuildError(f"paper {pid}: replica id {item.get('id')!r} is both scored and excluded")
        if not item.get("reason"):
            raise BuildError(f"paper {pid}: replica excluded id {item.get('id')!r} needs a reason")
    return panels, excluded


def build_replica(spec, specs_by_id):
    """Replica score 0-100 over the paper's result panels: pass 1, partial 0.5, fail and not run 0.

    No block leaves the paper unscored (score None). `same_as` takes the panels of another paper
    entry, for two dashboard rows of one paper. Excluded panels (schematics) carry a reason and stay
    outside the denominator."""
    pid = spec["id"]
    block = spec.get("replica")
    counts = {s: 0 for s in REPLICA_CREDIT}
    if block is None:
        return {"score": None, "panels": 0, "excluded": 0, "counts": counts,
                "states": {s: 0 for s in STATE_ORDER}, "same_as": None, "scope": None, "items": [],
                "open": None}
    same_as = block.get("same_as")
    source = block
    if same_as is not None:
        target = specs_by_id.get(same_as, {}).get("replica")
        if not isinstance(target, dict) or "panels" not in target:
            raise BuildError(f"paper {pid}: replica same_as {same_as!r} names no paper with panels")
        source = target
    panels, excluded = replica_panels(pid, source)
    open_block = check_open_block(pid, source.get("open"), panels)
    items = [{**item, "state": panel_state(pid, item, open_block)} for item in panels]
    states = {s: 0 for s in STATE_ORDER}
    for item in items:
        counts[item["status"]] += 1
        states[item["state"]] += 1
    credit = sum(REPLICA_CREDIT[item["status"]] for item in panels)
    score = int(100.0 * credit / len(panels) + 0.5)
    return {"score": score, "panels": len(panels), "excluded": len(excluded), "counts": counts,
            "states": states, "same_as": same_as, "scope": source.get("scope"), "items": items,
            "open": open_block}


def build_verdict_summary(spec, criteria, library):
    """The three verdicts side by side, all derived: the paper verdict from the sources entry,
    the library verdict from the lane's library-path score, the methods verdict from the
    core-method criteria. Failed and pending criteria ride along so no fail averages away."""
    failed = [c for c in criteria if c["verdict"] == "fail"]
    pending = [c for c in criteria if c["verdict"] == "pending"]
    if spec.get("class") == "core method":
        if failed:
            methods = "fail"
        elif pending:
            # One live pass and one pending check is pending, not passing.
            methods = "pending"
        else:
            methods = "pass"
        return {"kind": "core_method", "paper": None, "library": None, "methods": methods,
                "failed_criteria": failed, "pending_criteria": pending}
    return {"kind": "paper", "paper": spec.get("verdict"), "library": library, "methods": None,
            "failed_criteria": failed, "pending_criteria": pending}


def build_overview(papers):
    """Paper denominators exclude core-method rows; core checks are counted apart."""
    rows = [p for p in papers if p["verdict_summary"]["kind"] == "paper"]
    core = [p for p in papers if p["verdict_summary"]["kind"] == "core_method"]

    def counts(ps):
        n = {"pass": 0, "fail": 0, "pending": 0}
        for paper in ps:
            for c in paper["criteria"]:
                if c["verdict"] in n:
                    n[c["verdict"]] += 1
        return n

    by_paper = {}
    for paper in rows:
        key = paper["verdict_summary"]["paper"]
        if key is None:
            key = paper["class"]
        by_paper[key] = by_paper.get(key, 0) + 1
    return {
        "papers": len(rows),
        "by_paper": by_paper,
        "criteria": counts(rows),
        "core_methods": {"rows": len(core), "criteria": counts(core)},
    }


# A DOI may hold parentheses ("s0896-6273(02)01092-9"), so the link ends at a ")" followed by a space or the cell end.
DOI_LINK = re.compile(r"\[doi:([^\]]+)\]\(https://doi\.org/(\S+?)\)(?=\s|$)")
# Longest status name first, so "reproduced (conditional)" is a status and not "reproduced" plus a note.
STUDY_OPEN = re.compile(
    "(" + "|".join(re.escape(s) for s in sorted(STUDY_STATUSES, key=len, reverse=True)) + r")"
    r"(?:\s*\(([^()]*)\))?\.\s*(.*)",
    re.IGNORECASE,
)


def split_row(line):
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def study_row(cells, number):
    ref_cell, result_cell, where_cell = cells
    doi = None
    reference = ref_cell
    link = DOI_LINK.search(ref_cell)
    if link:
        if link.group(1) != link.group(2):
            raise BuildError(f"study row {number}: DOI text {link.group(1)!r} differs from its link {link.group(2)!r}")
        doi = link.group(2)
        reference = " ".join(s for s in (ref_cell[:link.start()].strip(), ref_cell[link.end():].strip()) if s)
    opened = STUDY_OPEN.match(where_cell)
    if not opened:
        raise BuildError(
            f"study row {number} ({reference[:60]!r}): Where cell opens with {where_cell[:40]!r}, "
            f"not one of {list(STUDY_STATUSES)} followed by a period"
        )
    note = opened.group(2)
    return {
        "reference": reference,
        "doi": doi,
        "result": result_cell,
        "status": opened.group(1).lower(),
        "status_note": None if note is None else note.strip(),
        "where": opened.group(3).strip(),
    }


def parse_studies(markdown):
    """One dict per row of the study-list table under STUDY_HEADING. A missing table, a header other
    than STUDY_COLUMNS, fewer than MIN_STUDIES rows, or a Where cell that opens with no status is an error.
    A parenthetical after the status (for example 'In progress (pilot).') is kept as status_note."""
    lines = markdown.splitlines()
    starts = [i for i, line in enumerate(lines) if line.rstrip() == STUDY_HEADING]
    if not starts:
        raise BuildError(f"references page has no heading {STUDY_HEADING!r}")
    block = []
    for line in lines[starts[0] + 1:]:
        if line.startswith("## "):
            break
        if line.startswith("|"):
            block.append(line)
    if (
        len(block) < 2
        or split_row(block[0]) != STUDY_COLUMNS
        or not re.fullmatch(r"[|\s:-]+", block[1])
        or "-" not in block[1]
    ):
        raise BuildError(f"study list under {STUDY_HEADING!r} has no header {' | '.join(STUDY_COLUMNS)}")
    rows = block[2:]
    if len(rows) < MIN_STUDIES:
        raise BuildError(f"study list has {len(rows)} rows, expected at least {MIN_STUDIES}")
    out = []
    for number, line in enumerate(rows, 1):
        cells = split_row(line)
        if len(cells) != 3:
            raise BuildError(f"study row {number} has {len(cells)} cells, expected 3")
        out.append(study_row(cells, number))
    return out


# The audit reads a row's reference cell (its first cell) from the references page. HEADING finds the
# section headings; AUTHOR_YEAR the "Authors (year)" opening; FIRST_AUTHOR "Surname, I. I." (hyphenated
# initials such as "J.-M." included). Text after the first author means a further author.
HEADING = re.compile(r"^(#{2,3}) (.+?)\s*$")
AUTHOR_YEAR = re.compile(r"^(?P<authors>.+?)\s*\((?P<year>\d{4}[a-z]?)\)")
FIRST_AUTHOR = re.compile(r"^(?P<surname>[^,]+),\s*(?:[A-Z]\.[\s-]*)+")
# A further author, after the ", " or "& " that joins it to the list (matched on the text after the first author).
AUTHOR_ENTRY = re.compile(r"(?:,\s*|&\s*)(?P<surname>[^,&]+?),\s*(?:[A-Z]\.[\s-]*)+")
AUDIT_METHOD = re.compile(r"^# (OCMA-\S+) council result", re.MULTILINE)


def load_council_json(path):
    try:
        return load_json_strict(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise BuildError(f"cannot read {path}: {exc}")


def page_headings(lines):
    """(line number, text) of each ## and ### heading of the references page, in page order."""
    found = []
    for number, line in enumerate(lines, 1):
        m = HEADING.match(line)
        if m:
            found.append((number, m.group(2)))
    return found


def short_reference(cell, row, line):
    """'Surname (year)' for one author, 'Surname1 and Surname2 (year)' for two, 'Surname1 et al. (year)' for
    three or more or when the cell already says 'et al.'. The page's first author and year must equal the
    consensus row's, or the two sources disagree and the build stops."""
    m = AUTHOR_YEAR.match(cell)
    if not m:
        raise BuildError(f"audit line {line}: reference cell does not open with 'Authors (year)'")
    authors, year = m.group("authors"), m.group("year")
    first = FIRST_AUTHOR.match(authors)
    if not first:
        raise BuildError(f"audit line {line}: first author is not 'Surname, I.' in {authors[:40]!r}")
    surname = first.group("surname")
    if surname != row["first_author"] or year != row["year"]:
        raise BuildError(f"audit line {line}: the page reads {surname} ({year}), consensus.json reads "
                         f"{row['first_author']} ({row['year']})")
    further = [e.group("surname").strip() for e in AUTHOR_ENTRY.finditer(authors[first.end():])]
    if "et al." in authors or len(further) >= 2:
        return f"{surname} et al. ({year})"
    if further:
        return f"{surname} and {further[0]} ({year})"
    return f"{surname} ({year})"


def audit_agreement(agreement):
    """Round-1 alpha and shuffle_p95 per factor group, copied from agreement.json."""
    round1 = None
    if isinstance(agreement, dict) and isinstance(agreement.get("rounds"), dict):
        round1 = agreement["rounds"].get("round1")
    if not isinstance(round1, dict):
        raise BuildError(f"{AGREEMENT} has no rounds.round1 object")
    out = {}
    for group in AUDIT_GROUPS:
        block = round1.get(group)
        if not isinstance(block, dict) or not is_num(block.get("alpha")) or not is_num(block.get("shuffle_p95")):
            raise BuildError(f"{AGREEMENT} rounds.round1.{group} has no numeric alpha and shuffle_p95")
        out[group] = {"alpha": block["alpha"], "shuffle_p95": block["shuffle_p95"]}
    return out


def audit_rows(lines, consensus):
    """One dict per consensus entry, read from its line of the references page: the reference shortened by
    short_reference, the section checked against the page heading above the line, the three factor scores
    (a number or null) and the action. Sorted by section (page order), then line. A missing field, a line
    that is not a table row, or a section the page does not place above it is an error."""
    headings = page_headings(lines)
    order = [text for _, text in headings]
    out, seen = [], set()
    for number, row in enumerate(consensus, 1):
        if not isinstance(row, dict):
            raise BuildError(f"audit entry {number} is not an object")
        missing = [key for key in AUDIT_FIELDS if key not in row]
        if missing:
            raise BuildError(f"audit entry {number} is missing {missing}")
        line = row["line"]
        if not isinstance(line, int) or isinstance(line, bool) or not 1 <= line <= len(lines):
            raise BuildError(f"audit entry {number}: line {line!r} is not a line of the references page")
        if line in seen:
            raise BuildError(f"audit entry {number}: duplicate line {line}")
        seen.add(line)
        text = lines[line - 1]
        if not text.startswith("|"):
            raise BuildError(f"audit line {line} is not a table row of the references page")
        above = [t for n, t in headings if n < line]
        heading = above[-1] if above else None
        if heading != row["section"]:
            raise BuildError(f"audit line {line}: the heading above it is {heading!r}, "
                             f"consensus.json says {row['section']!r}")
        for group in AUDIT_GROUPS:
            if row[group] is not None and not is_num(row[group]):
                raise BuildError(f"audit line {line}: {group} is not a number or null")
        if not isinstance(row["action"], str) or not row["action"]:
            raise BuildError(f"audit line {line}: action is empty")
        out.append({
            "line": line,
            "reference": short_reference(split_row(text)[0], row, line),
            "section": row["section"],
            "H1": row["H1"],
            "H2": row["H2"],
            "H3": row["H3"],
            "action": row["action"],
        })
    out.sort(key=lambda r: (order.index(r["section"]), r["line"]))
    return out


def build_audit(lines):
    """The reference audit: the OCMA method label (RESULT.md), round-1 agreement, one row per audited reference."""
    consensus = load_council_json(CONSENSUS)
    if not isinstance(consensus, list) or not consensus:
        raise BuildError(f"{CONSENSUS} holds no audit rows")
    agreement = load_council_json(AGREEMENT)
    if not isinstance(agreement, dict):
        raise BuildError(f"{AGREEMENT} must be a JSON object")
    try:
        result = AUDIT_RESULT.read_text(encoding="utf-8")
    except OSError as exc:
        raise BuildError(f"cannot read {AUDIT_RESULT}: {exc}")
    method = AUDIT_METHOD.search(result)
    if not method:
        raise BuildError(f"{AUDIT_RESULT} has no '# OCMA-<id> council result' heading")
    return {
        "method": method.group(1),
        "agreement": audit_agreement(agreement),
        "rows": audit_rows(lines, consensus),
    }


def dev_sha():
    proc = git(["rev-parse", "HEAD"])
    sha = proc.stdout.decode("ascii", "replace").strip()
    if proc.returncode != 0 or not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise BuildError("git rev-parse HEAD did not return a 40-hex sha")
    return sha


def content_revision(doc):
    """sha256 over the document without `generated`: a deploy-comparable revision that stays
    stable across regenerations (the timestamp lives in `generated`)."""
    content = {k: v for k, v in doc.items() if k != "generated"}
    canonical = json.dumps(content, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


STALE_AFTER_DAYS = 14


def stale_warning(generated, now=None):
    """None when the data file is fresh; a warning naming its date when the generated stamp is
    older than STALE_AFTER_DAYS or unreadable. Never a silent green badge."""
    if now is None:
        now = datetime.now(timezone.utc)
    utc = (generated or {}).get("utc")
    try:
        seen = datetime.strptime(utc, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return f"stale: generated timestamp {utc!r} is unreadable; treat this data file as stale"
    age_days = (now - seen).days
    if age_days >= STALE_AFTER_DAYS:
        return f"stale: data generated {utc} is {age_days} days old; regenerate before citing it"
    return None


def add_receipt_hashes(papers, files):
    """Give each receipt a paper names a sha256 sibling: the digest of the bytes git holds at that
    paper's lane SHA, which is what the receipt URL links to. An object whose url is null names no
    file (an allow_missing receipt absent at the lane SHA) and gets none. A present receipt that the
    lane SHA does not hold is an error."""
    for paper in papers:
        _hash_named(paper, paper["lane"]["sha"], paper["id"], files)


def _hash_named(node, sha, pid, files):
    if isinstance(node, dict):
        path = node.get("path")
        if isinstance(path, str) and node.get("url", "") is not None:
            if not files.exists(sha, path):
                raise BuildError(f"paper {pid}: receipt {path} is missing at lane sha {sha}")
            node["sha256"] = files.digest(sha, path)
        children = list(node.values())
    elif isinstance(node, list):
        children = node
    else:
        return
    for child in children:
        _hash_named(child, sha, pid, files)


SCHEMA_TYPES = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "boolean": lambda v: isinstance(v, bool),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": is_num,
    "null": lambda v: v is None,
}
SCHEMA_KEYWORDS = {"$schema", "title", "description", "type", "required", "properties", "items", "pattern", "enum"}


def load_schema():
    try:
        schema = load_json_strict(SCHEMA_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise BuildError(f"cannot read {SCHEMA_FILE}: {exc}")
    if not isinstance(schema, dict):
        raise BuildError(f"{SCHEMA_FILE} must be a JSON object")
    return schema


def schema_errors(value, schema, where="$"):
    """Problems of `value` against `schema`, as 'where: problem' strings; [] when it conforms.
    A pattern must match the whole string. A keyword this checker does not read is an error, so a
    misspelt keyword cannot pass unread."""
    if not isinstance(schema, dict):
        raise BuildError(f"schema at {where} must be an object")
    unknown = sorted(set(schema) - SCHEMA_KEYWORDS)
    if unknown:
        raise BuildError(f"schema at {where} uses keyword(s) {unknown} that this checker does not read")
    types = schema.get("type")
    if types is not None:
        names = [types] if isinstance(types, str) else types
        for name in names:
            if name not in SCHEMA_TYPES:
                raise BuildError(f"schema at {where} names unknown type {name!r}")
        if not any(SCHEMA_TYPES[name](value) for name in names):
            return [f"{where}: {json.dumps(value)[:60]} is not {types}"]
    errors = []
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{where}: {json.dumps(value)[:60]} is not one of {schema['enum']}")
    if "pattern" in schema and isinstance(value, str) and not re.fullmatch(schema["pattern"], value):
        errors.append(f"{where}: {value[:60]!r} does not match {schema['pattern']}")
    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{where}: missing required key {key!r}")
        for key, sub in schema.get("properties", {}).items():
            if key in value:
                errors.extend(schema_errors(value[key], sub, f"{where}.{key}"))
    if isinstance(value, list) and "items" in schema:
        for i, item in enumerate(value):
            errors.extend(schema_errors(item, schema["items"], f"{where}[{i}]"))
    return errors


def build_document():
    try:
        sources = load_json_strict(SOURCES.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise BuildError(f"cannot read {SOURCES}: {exc}")
    if not isinstance(sources, dict):
        raise BuildError(f"{SOURCES} must be a JSON object")
    if sources.get("schema") != SOURCES_SCHEMA:
        raise BuildError(f"sources schema is {sources.get('schema')!r}, expected {SOURCES_SCHEMA!r}")
    paper_specs = sources.get("papers")
    if not isinstance(paper_specs, list):
        raise BuildError(f"{SOURCES} papers must be a list")
    files = Files()
    specs_by_id = {}
    for s in paper_specs:
        if not isinstance(s, dict) or not is_text(s.get("id")):
            raise BuildError(f"{SOURCES} papers entries must be objects with a non-empty string id")
        pid = s["id"]
        if pid in specs_by_id:
            raise BuildError(f"duplicate paper id {pid!r} in {SOURCES}")
        specs_by_id[pid] = s
    papers = [build_paper(s, files, sources["repo_url"], specs_by_id) for s in paper_specs]
    try:
        references = REFERENCES.read_text(encoding="utf-8")
    except OSError as exc:
        raise BuildError(f"cannot read {REFERENCES}: {exc}")
    studies = parse_studies(references)
    doc = {
        "schema": SCHEMA,
        "sample": False,
        "generated": {
            "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "dev_sha": dev_sha(),
        },
        "papers": papers,
        "overview": build_overview(papers),
        "roadmap": list(sources.get("roadmap", [])),
        "studies": studies,
        "audit": build_audit(references.splitlines()),
    }
    add_receipt_hashes(papers, files)
    doc["generated"]["data_revision"] = content_revision(doc)
    return doc


def join(path, key):
    return f"{path}.{key}" if path else str(key)


def first_diff(a, b, path=""):
    """Path of the first difference between two parsed documents, or None when they match."""
    if type(a) is not type(b):
        return path or "$"
    if isinstance(a, dict):
        extra = sorted(set(a) ^ set(b))
        if extra:
            return join(path, extra[0])
        for k in a:
            found = first_diff(a[k], b[k], join(path, k))
            if found is not None:
                return found
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return path or "$"
        for i, (x, y) in enumerate(zip(a, b)):
            found = first_diff(x, y, f"{path}[{i}]")
            if found is not None:
                return found
        return None
    return None if a == b else (path or "$")


def check(doc, out):
    problems = schema_errors(doc, load_schema())
    if problems:
        for line in problems[:10]:
            print("invalid: " + line.encode("ascii", "backslashreplace").decode("ascii"), file=sys.stderr)
        print(f"invalid: {len(problems)} schema problem(s) in the built document", file=sys.stderr)
        return 1
    if not out.is_file():
        raise BuildError(f"{out} does not exist; run without --check to write it")
    try:
        committed = load_json_strict(out.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise BuildError(f"cannot read {out}: {exc}")
    if not isinstance(committed, dict):
        raise BuildError(f"{out} must be a JSON object")
    gen = committed.get("generated")
    if (
        not isinstance(gen, dict)
        or not is_text(gen.get("dev_sha"))
        or not is_text(gen.get("data_revision"))
    ):
        raise BuildError(f"{out} is missing a valid generated block (needs non-empty dev_sha and data_revision)")
    committed.pop("generated", None)
    doc.pop("generated", None)
    where = first_diff(doc, committed)
    if where is not None:
        print(
            f"stale: {out} differs from the regenerated data at {where}; "
            "run scripts/build_dashboard_data.py",
            file=sys.stderr,
        )
        return 1
    print(f"fresh: {out} matches the sources and lane files (generated ignored)")
    return 0


def write(doc, out):
    write_bytes(
        Path(out),
        (json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build the replication dashboard data file.")
    parser.add_argument(
        "--check", action="store_true", help="exit 1 if the data file is stale (generated is ignored)"
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="data file to write or check")
    args = parser.parse_args(argv)
    try:
        doc = build_document()
        if args.check:
            return check(doc, args.out)
        write(doc, args.out)
    except BuildError as exc:
        print("error: " + str(exc).encode("ascii", "backslashreplace").decode("ascii"), file=sys.stderr)
        return 1
    print(f"wrote {args.out} ({len(doc['papers'])} papers)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
