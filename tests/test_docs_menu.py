"""The documentation menu: every topic has its page, and the code on the model guides runs."""
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
GUIDES = ("neuron_models", "pharmacology", "coupled_systems")


def _nav_pages(node) -> list[str]:
    if isinstance(node, str):
        return [node]
    children = node.values() if isinstance(node, dict) else node
    return [page for child in children for page in _nav_pages(child)]


def test_menu_lists_every_published_page_once():
    config = yaml.safe_load((ROOT / "mkdocs.yml").read_text(encoding="utf-8"))
    excluded = config["exclude_docs"].split()
    assert [p for p in excluded if set(p) & set("*?!")] == [], "patterns need a real matcher here"
    published = {p.relative_to(DOCS).as_posix() for p in DOCS.rglob("*.md")} - set(excluded)
    assert sorted(_nav_pages(config["nav"])) == sorted(published)


def test_multiscale_page_names_every_public_symbol():
    import jaxfne.multiscale as jms

    text = (DOCS / "reference/api/model/multiscale.md").read_text(encoding="utf-8")
    missing = [
        name
        for name in jms.__all__
        if (f"`{name}(" if callable(getattr(jms, name)) else f"`{name}`") not in text
    ]
    assert missing == []


def test_neuron_model_table_matches_the_routes():
    """The table's families and routes against the two sets that `construct` checks."""
    from jaxfne._construct_core import _SUPPORTED_EMITTER_FAMILIES
    from jaxfne.neuronal_tensor import ROUTABLE_TENSOR_EMITTER_FAMILIES

    text = (DOCS / "guides/models/neuron_models.md").read_text(encoding="utf-8")
    table = dict(re.findall(r"^\| `(\w+)` \|.*\| ([^|]+) \|$", text, re.MULTILINE))
    assert {f for f, route in table.items() if "`Configuration`" in route} == _SUPPORTED_EMITTER_FAMILIES
    assert {f for f, route in table.items() if "`NeuronalTensor`" in route} == ROUTABLE_TENSOR_EMITTER_FAMILIES


@pytest.mark.parametrize("guide", GUIDES)
def test_guide_code_runs_and_gives_the_stated_numbers(guide):
    text = (DOCS / f"guides/models/{guide}.md").read_text(encoding="utf-8")
    blocks = re.findall(r"^```python\n(.*?)^```", text, re.DOTALL | re.MULTILINE)
    assert blocks
    scope: dict = {}
    for block in blocks:
        exec(compile(block, f"{guide}.md", "exec"), scope)
    if guide == "neuron_models":
        assert scope["signals"].V_m.shape == (200, 20)
    elif guide == "pharmacology":
        stated = {"c_effect": 2.0, "occupancy": 2 / 3, "g_scale": 4 / 3}
        for name, value in stated.items():
            assert float(scope[name][299]) == pytest.approx(value, rel=1e-3)
            assert float(scope[name][-1]) < float(scope[name][299]), "washout must lower it"
        assert float(abs(scope["control"].V_m - scope["drug"].V_m).max()) > 1e-2
        assert scope["g_final"][scope["is_gaba"]].mean() == pytest.approx(6.0, rel=0.02)
        assert scope["g_final"][~scope["is_gaba"]].mean() == pytest.approx(1.0, rel=1e-6)
    else:
        assert float(scope["rate"][-1]) == pytest.approx(20 - 10 * 4 / 3, rel=1e-3)
        assert 9.0 < float(scope["rate"][50]) < 10.0
