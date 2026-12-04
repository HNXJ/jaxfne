"""Aggregate the layer-rule probe's JSON-lines logs (observe mode). Usage: <logdir>"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

logdir = Path(sys.argv[1])
stats = Counter()
errors = []
diff = defaultdict(lambda: {"calls": 0, "added": 0, "removed": 0, "tests": set(), "areas": Counter()})
sup_calls = Counter()
for f in sorted(logdir.glob("probe_observe_*.jsonl")):
    for line in f.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if "stats" in r:
            stats.update(r["stats"])
            continue
        if "probe_error" in r:
            errors.append(r)
            continue
        test_file = r["test"].split("::")[0]
        sup_calls[(test_file, r["compiler"])] += 1
        if r["differs"]:
            key = (test_file, r["compiler"], tuple(r["requested"]))
            d = diff[key]
            d["calls"] += 1
            d["added"] += r["n_added"]
            d["removed"] += r["n_removed"]
            d["tests"].add(r["test"].split("::", 1)[-1])
            for area, delta in r["delta_by_area"].items():
                d["areas"][area] += delta["added"] - delta["removed"]
print("process files:", len(list(logdir.glob("probe_observe_*.jsonl"))), "| stats:", dict(stats), "| probe errors:", len(errors))
for e in errors[:5]:
    print("  ERROR", e)
print("\nselector calls with a superficial layer name, by test file and compiler:")
for (tf, comp), n in sorted(sup_calls.items()):
    print(f"  {n:5d}  {tf}  [{comp}]")
print("\nselectors whose selected cells differ under the proposal (cells, summed over calls):")
for (tf, comp, req), d in sorted(diff.items()):
    print(f"  {tf} [{comp}] layers={list(req)}: calls={d['calls']} cells added={d['added']} removed={d['removed']} "
          f"areas(net)={dict(d['areas'])}")
    for t in sorted(d["tests"])[:6]:
        print(f"      {t[:120]}")
print("\naffected test node ids (for pass 2):")
nodes = sorted({f"{k[0]}::{t}" for k, d in diff.items() for t in d["tests"]})
print(len(nodes))
(Path(logdir) / "affected_nodes.txt").write_text("\n".join(nodes) + "\n", encoding="utf-8")
