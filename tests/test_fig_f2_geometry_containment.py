"""F2 generator: containment checks on N_20, planted defects, and refusals (no simulation)."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
GENERATOR = ROOT / "scripts" / "publication_figures" / "fig_f2_geometry_containment.py"
RECEIPT = ROOT / "artifacts" / "publication" / "atlas" / "v0.5.10" / "AT-10-N20" / "atlas_run.json"
CHECKS = ("identity", "positions", "signs", "topology")


def _load_generator():
    spec = importlib.util.spec_from_file_location("fig_f2_geometry_containment", GENERATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def f2():
    return _load_generator()


@pytest.fixture(scope="module")
def n20(f2):
    from artifacts.atlas import at10_n20_055 as runner
    from artifacts.atlas import g20_genome as genome

    expected = f2.expected_from_tensor(genome.develop_n20())
    realized = f2.realized_from_model(runner.build_model())
    return expected, realized


def test_real_n20_has_zero_mismatches(f2, n20):
    expected, realized = n20
    result = f2.containment_checks(expected, realized)
    assert set(result) == set(CHECKS)
    for name in CHECKS:
        assert result[name]["examined"] > 0, name
        assert result[name]["mismatches"] == 0, (name, result[name])
    assert result["identity"]["examined"] == 1000
    assert result["signs"]["examined"] == len(realized["pre"]) == 68620


def test_caption_claims_hold_on_n20_and_break_on_a_changed_declaration(f2, n20):
    expected, _ = n20
    assert f2.caption_claims_broken(expected) == []
    counts = dict(expected["counts"])
    counts[("H05", "L", "E")] = 39
    classes = dict(expected["classes"])
    classes[("H01", "PV", "H02", "E")] = 1
    changed = {**expected, "counts": counts, "classes": classes,
               "sign_by_type": {"E": 1, "PV": 1}, "areas": expected["areas"][::-1]}
    broken = f2.caption_claims_broken(changed)
    assert len(broken) == 4, broken


def _plant(realized: dict, defect: str) -> dict:
    planted = {**realized, "rows": copy.deepcopy(realized["rows"])}
    cell_type = np.asarray([row["cell_type"] for row in realized["rows"]])
    if defect == "sign":
        weight = np.array(realized["weight"], copy=True)
        weight[0] = -weight[0]
        planted["weight"] = weight
    elif defect == "position":
        positions = np.array(realized["positions"], copy=True)
        positions[3, 0] += 1.0  # 1 mm in x: outside the 0.5 mm column
        planted["positions"] = positions
    elif defect == "depth":
        positions = np.array(realized["positions"], copy=True)
        positions[3, 2] += 2.0  # 2 mm in z only: below the 1.6 mm column
        planted["positions"] = positions
    elif defect == "relabel":
        first_e = int(np.nonzero(cell_type == "E")[0][0])
        planted["rows"][first_e]["cell_type"] = "PV"
    return planted


@pytest.mark.parametrize(
    ("defect", "check"),
    [("sign", "signs"), ("position", "positions"), ("depth", "positions"), ("relabel", "identity")],
)
def test_planted_defect_is_counted(f2, n20, defect, check):
    expected, realized = n20
    assert f2.containment_checks(expected, realized)[check]["mismatches"] == 0
    result = f2.containment_checks(expected, _plant(realized, defect))
    assert result[check]["mismatches"] == 1, result
    if defect in ("sign", "position", "depth"):
        others = [name for name in CHECKS if name != check]
        assert all(result[name]["mismatches"] == 0 for name in others), result


def test_planted_undeclared_edge_is_counted(f2, n20):
    expected, realized = n20
    area = np.asarray([row["area"] for row in realized["rows"]])
    h01, h20 = int(np.nonzero(area == "H01")[0][0]), int(np.nonzero(area == "H20")[0][0])
    planted = {
        **realized,
        "pre": np.append(realized["pre"], h01),
        "post": np.append(realized["post"], h20),
        "weight": np.append(realized["weight"], realized["weight"][0]),
    }
    assert f2.containment_checks(expected, planted)["topology"]["mismatches"] == 1


def test_planted_dropped_cross_area_edge_is_counted(f2, n20):
    expected, realized = n20
    area = np.asarray([row["area"] for row in realized["rows"]])
    cross = int(np.nonzero(area[realized["pre"]] != area[realized["post"]])[0][0])
    keep = np.arange(len(realized["pre"])) != cross
    planted = {**realized, **{k: realized[k][keep] for k in ("pre", "post", "weight")}}
    assert f2.containment_checks(expected, planted)["topology"]["mismatches"] == 1


def _argv(receipt: Path, tmp_path: Path) -> list[str]:
    return [
        "--receipt", str(receipt),
        "--out", str(tmp_path / "f2.png"),
        "--receipt-out", str(tmp_path / "f2_receipt.json"),
    ]


def test_refuses_spec_digest_mismatch(f2, tmp_path):
    bad = json.loads(RECEIPT.read_text(encoding="utf-8"))
    assert bad["at_id"] == "AT-10-N20"
    bad["spec_digest"] = "0" * 64
    bad_path = tmp_path / "atlas_run.json"
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(SystemExit, match="spec_digest"):
        f2.main(_argv(bad_path, tmp_path))
    assert not (tmp_path / "f2.png").exists()
    assert not (tmp_path / "f2_receipt.json").exists()


def test_refuses_wrong_at_id(f2, tmp_path):
    bad = json.loads(RECEIPT.read_text(encoding="utf-8"))
    bad["at_id"] = "AT-10"
    bad_path = tmp_path / "atlas_run.json"
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(SystemExit, match="at_id"):
        f2.main(_argv(bad_path, tmp_path))


@pytest.mark.parametrize("existing", ["f2.png", "f2_receipt.json"])
def test_refuses_existing_output(f2, tmp_path, existing):
    target = tmp_path / existing
    target.write_bytes(b"keep")
    with pytest.raises(SystemExit, match="exists"):
        f2.main(_argv(RECEIPT, tmp_path))
    assert target.read_bytes() == b"keep"
