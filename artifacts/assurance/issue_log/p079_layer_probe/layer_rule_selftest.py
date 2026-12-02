"""Self-test of the proposed area-local layer rule in the probe plugin against the owner's table,
plus the mixed-area case that separates area-local from selector-wide resolution.

Usage: layer_rule_selftest.py   (run with PYTHONPATH on the plugin's folder)
"""
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from layer_probe_plugin import SUPERFICIAL, proposed_selection, resolve_in_area

TABLE = [  # (labels present in the area, selector name, expected labels)
    ({"L2", "L3"}, "L2", {"L2"}),
    ({"L2", "L3"}, "L2/3", {"L2", "L3"}),
    ({"L2/3"}, "L2", {"L2/3"}),
    ({"L2/3"}, "L3", {"L2/3"}),
    ({"L2", "L3", "L2/3"}, "L2", {"L2"}),
    ({"L2", "L3", "L2/3"}, "L2/3", {"L2/3"}),
]
ok = True
for present, name, expected in TABLE:
    got = resolve_in_area([name], present | {"L4"})
    flag = got == expected
    ok &= flag
    print(f"  present {sorted(present)} selector {name!r}: {sorted(got)} expected {sorted(expected)} {'ok' if flag else 'MISMATCH'}")

# absent, non-superficial name; and a name absent with no superficial label present
ok &= resolve_in_area(["L9"], {"L2", "L3", "L4"}) == set()
ok &= resolve_in_area(["L2/3"], {"L4", "L5"}) == set()
print("  absent labels select nothing:", resolve_in_area(["L9"], {"L2", "L3"}), resolve_in_area(["L2/3"], {"L4", "L5"}))

# Mixed areas: A is split (L2, L3, L4), B is merged (L2/3, L4). Selector layers ['L2'], no area key.
cells = {0: ("A", "L2"), 1: ("A", "L3"), 2: ("A", "L4"), 3: ("B", "L2/3"), 4: ("B", "L4")}
area_of = {i: a for i, (a, _) in cells.items()}
layer_of = {i: lay for i, (_, lay) in cells.items()}
area_local, breakdown = proposed_selection(["L2"], list(cells), area_of, layer_of)
present_all = set(layer_of.values())
wide_labels = {"L2"} if "L2" in present_all else SUPERFICIAL & present_all  # selector-wide resolution
selector_wide = {i for i in cells if layer_of[i] in wide_labels}
print("  mixed areas, layers ['L2']: area-local picks", sorted(area_local), "| selector-wide would pick", sorted(selector_wide))
ok &= area_local == {0, 3} and selector_wide == {0}
print("SELFTEST_OK" if ok else "SELFTEST_FAIL")
sys.exit(0 if ok else 1)
