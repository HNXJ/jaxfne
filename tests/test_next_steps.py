"""scripts/next_steps.py ranks open directions by V * q / C from an append-only ledger.

Planted ledgers: value over cost beats file order and random, and loses that edge when the values are
shuffled; an item waiting for HN is never ranked, however high it would score; a changed input fails
--check; a clean negative counts as decisive; each malformed ledger is refused.
"""

from __future__ import annotations

import importlib.util
import json
import random
import statistics
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "next_steps.py"
spec = importlib.util.spec_from_file_location("next_steps", SCRIPT)
NS = importlib.util.module_from_spec(spec)
spec.loader.exec_module(NS)


def op(i, kind="replication", value="conditional", hours=1.0, unblocks=(), waits_for=None, **kw):
    d = {"op": "open", "id": i, "kind": kind, "lesson": f"lesson of {i}", "falsifier": f"falsifier of {i}",
         "value": value, "unblocks": list(unblocks), "hours": hours, "hours_basis": "test", "forecast": 0.5,
         "waits_for": waits_for}
    d.update(kw)
    return d


def cl(i, result="present", hours=1.0, **kw):
    d = {"op": "close", "id": i, "result": result, "hours": hours, "sha": "abc1234", "receipt": "r/receipt.json"}
    d.update(kw)
    return d


def ledger(tmp_path, lines, name="l.jsonl"):
    p = tmp_path / name
    p.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    return p


def state(tmp_path, lines):
    return NS.read_ledger(ledger(tmp_path, lines))


# planted advantage -------------------------------------------------------------------------------------

LS = ("untested_or_absent", "conditional", "extra")


def _payoff(order, truth, budget=20.0):
    """True value collected by doing items in this order until the budget is spent."""
    got = spent = 0.0
    for i in order:
        if spent + truth[i]["hours"] <= budget:
            spent += truth[i]["hours"]
            got += NS.L_WEIGHTS[truth[i]["value"]] * (1 + len(truth[i]["unblocks"]))
    return got


def _trial(rng, shuffle_values):
    n = 30
    ids = [f"i{k}" for k in range(n)]
    truth = {}
    for k, i in enumerate(ids):
        later = ids[k + 1:]
        truth[i] = op(i, value=rng.choice(LS), hours=rng.choice([0.25, 0.5, 1, 2, 4, 8]),
                      unblocks=rng.sample(later, min(len(later), rng.choice([0, 0, 1, 3]))))
    seen = {i: dict(d) for i, d in truth.items()}
    if shuffle_values:  # the ranker sees the values, unblock lists and hours of other items
        vals = [(d["value"], d["unblocks"], d["hours"]) for d in truth.values()]
        rng.shuffle(vals)
        for d, (v, u, h) in zip(seen.values(), vals):
            d["value"], d["unblocks"], d["hours"] = v, u, h
    ranked = [r["id"] for r in NS.build(seen, {})["ranked"]]
    perm = [rng.sample(ids, n) for _ in range(10)]
    return (_payoff(ranked, truth), _payoff(ids, truth),
            statistics.mean(_payoff(p, truth) for p in perm))


def test_value_over_cost_beats_file_order_and_random_and_not_when_shuffled():
    rng = random.Random(7)
    real = [_trial(rng, False) for _ in range(60)]
    shuf = [_trial(rng, True) for _ in range(60)]
    def m(rows, k):
        return statistics.mean(r[k] for r in rows)
    vc, file_, rand = m(real, 0), m(real, 1), m(real, 2)
    assert vc > 1.25 * file_ and vc > 1.25 * rand, (vc, file_, rand)
    gain, gain_shuffled = vc - rand, m(shuf, 0) - m(shuf, 2)
    assert gain_shuffled < 0.25 * gain, (gain, gain_shuffled)


# owner boundary, staleness ------------------------------------------------------------------------------

def test_hn_item_with_top_score_never_enters_the_ranked_list(tmp_path):
    lines = [op("small", hours=2.0), op("hn", hours=0.1, value="untested_or_absent",
                                        unblocks=["small"], waits_for="HN")]
    opens, closes = state(tmp_path, lines)
    out = NS.build(opens, closes)
    assert [r["id"] for r in out["ranked"]] == ["small"]
    assert [w["id"] for w in out["waiting_for_HN"]] == ["hn"]
    opens["hn"]["waits_for"] = None  # control: without the hold it would be first
    assert NS.build(opens, closes)["ranked"][0]["id"] == "hn"


def test_changed_input_fails_check_and_the_script_edits_only_its_output(tmp_path):
    led, out = tmp_path / "l.jsonl", tmp_path / "out" / "n.json"
    led.write_text(json.dumps(op("a")) + "\n", encoding="utf-8")
    before = led.read_bytes()
    args = ["--ledger", str(led), "--out", str(out)]
    assert NS.main(["--check", *args]) == 1, "no output yet is stale"
    assert NS.main(["--write", *args]) == 0 and NS.main(["--check", *args]) == 0
    assert led.read_bytes() == before
    with led.open("a", encoding="utf-8") as f:
        f.write(json.dumps(op("b")) + "\n")
    assert NS.main(["--check", *args]) == 1
    NS.main(["--write", *args])
    assert NS.main(["--check", *args]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    out.write_text(json.dumps(dict(data, weights={})), encoding="utf-8")
    assert NS.main(["--check", *args]) == 1


# learning -----------------------------------------------------------------------------------------------

def _terms(tmp_path, result):
    opens, closes = state(tmp_path, [op("done"), cl("done", result), op("next")])
    return NS.build(opens, closes)["ranked"][0]["terms"]


def test_a_clean_negative_counts_as_decisive(tmp_path):
    assert _terms(tmp_path, "absent")["q"] == pytest.approx(2 / 3)
    assert _terms(tmp_path, "present")["q"] == pytest.approx(2 / 3)
    assert _terms(tmp_path, "undecided")["q"] == pytest.approx(1 / 3)


def test_q_enters_the_ranking_only_from_twenty_closures_and_cost_uses_the_median_ratio(tmp_path):
    def lines(n_closed):
        out = []
        for k in range(n_closed):  # estimated 1 h, took 2 h; every result undecided
            out += [op(f"c{k}", hours=1.0), cl(f"c{k}", "undecided", hours=2.0)]
        return out + [op("x", hours=1.0), op("y", kind="jdna", hours=1.0)]
    few = NS.build(*state(tmp_path, lines(19)))
    many = NS.build(*state(tmp_path, lines(20)))
    assert not few["q_used"] and "not used" in few["note"] and many["q_used"]
    t = {r["id"]: r for r in few["ranked"]}
    assert t["x"]["score"] == pytest.approx(0.5 / 2.0)  # V/C with ratio 2, q shown only
    assert t["x"]["terms"]["q"] == pytest.approx(1 / 21) and t["y"]["terms"]["q"] == pytest.approx(1 / 2)
    t = {r["id"]: r for r in many["ranked"]}
    assert t["x"]["score"] == pytest.approx(0.5 * (1 / 22) / 2.0) and t["y"]["score"] == pytest.approx(0.5 / 1.0 * 0.5)


def test_every_fifth_place_goes_to_the_least_tried_kind_and_each_top_five_change_is_shown(tmp_path):
    lines = [op("done"), cl("done")] + [op(f"r{k}", hours=1.0 + k * 0.1) for k in range(5)]
    lines.append(op("j", kind="jdna", hours=50.0, value="extra"))
    out = NS.build(*state(tmp_path, lines))
    assert [r["id"] for r in out["ranked"]][4] == "j" and out["ranked"][4]["place_reason"] == "least_tried_kind"
    rep = NS.report(ledger(tmp_path, lines, "s.jsonl"))
    assert set(rep["top5_sensitivity"]) == {f"L[{k}]x{f}" for k in NS.L_WEIGHTS for f in (0.5, 2.0)}
    assert rep["least_tried_ranked_kind"] == "jdna" and rep["unranked_kinds"] == ["tensor", "integrated", "fitting"]


def test_cost_ratio_is_the_median_and_value_and_cost_each_order_the_list(tmp_path):
    lines = []
    for k, took in enumerate((1.0, 1.0, 4.0)):
        lines += [op(f"c{k}", hours=1.0), cl(f"c{k}", hours=took)]
    lines += [op("cheap", hours=1.0), op("dear", hours=3.0), op("dear_valuable", hours=3.0, value="untested_or_absent")]
    ranked = NS.build(*state(tmp_path, lines))["ranked"]
    assert ranked[0]["terms"]["cost_ratio"] == 1.0
    assert [r["id"] for r in ranked] == ["cheap", "dear_valuable", "dear"]


def test_an_unblocked_item_that_waits_for_hn_adds_no_value(tmp_path):
    lines = [op("free"), op("held", waits_for="HN"), op("a", unblocks=["free"]), op("b", unblocks=["held"])]
    t = {r["id"]: r["terms"]["unblocked"] for r in NS.build(*state(tmp_path, lines))["ranked"]}
    assert (t["a"], t["b"]) == (1, 0)


# refusals -----------------------------------------------------------------------------------------------

def _no(**kw):
    d = op("a")
    d.update(kw)
    return d


REFUSED = {
    "missing falsifier": [_no(falsifier="  ")],
    "unknown kind": [_no(kind="pharmacology")],
    "duplicate open": [op("a"), op("a")],
    "close without open": [cl("ghost")],
    "close without receipt": [op("a"), cl("a", receipt="")],
    "no receipt key": [op("a"), {k: v for k, v in cl("a").items() if k != "receipt"}],
    "zero hours": [_no(hours=0)],
    "negative hours": [_no(hours=-1.5)],
    "hours not a number": [_no(hours=float("nan"))],
    "infinite close hours": [op("a"), cl("a", hours=float("inf"))],
    "non-positive close hours": [op("a"), cl("a", hours=0)],
    "second close": [op("a"), cl("a"), cl("a")],
    "unknown unblock": [_no(unblocks=["nowhere"])],
}


@pytest.mark.parametrize("name", sorted(REFUSED))
def test_refusal(tmp_path, name):
    p = ledger(tmp_path, REFUSED[name])
    with pytest.raises(NS.Refusal):
        NS.read_ledger(p)
    out = tmp_path / "n.json"
    assert NS.main(["--write", "--ledger", str(p), "--out", str(out)]) == 2 and not out.exists()


def test_the_committed_ledger_and_output_are_valid_and_current():
    root = SCRIPT.parents[1]
    opens, closes = NS.read_ledger(NS.LEDGER)
    assert len(opens) >= 12 and {d["kind"] for d in opens.values()} == set(NS.KINDS)
    assert NS.build(opens, closes)["unranked_kinds"] == [], "every direction needs an item with hours"
    assert NS.main(["--check"]) == 0, f"run python scripts/next_steps.py --write ({root})"
