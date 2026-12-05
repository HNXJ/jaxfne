"""F02: API documentation parity checks against live Python defaults and symbols."""

from __future__ import annotations

import inspect
from pathlib import Path

import jaxfne as jtfne
from jaxfne._construct_core import _SUPPORTED_EMITTER_FAMILIES
from jaxfne.optim.handles import tune_handles

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_runtime_doc_matches_live_defaults_and_surrogate():
    rt_doc = (REPO_ROOT / "docs" / "reference" / "api" / "core" / "runtime.md").read_text(encoding="utf-8")
    rc = jtfne.RuntimeConfig()
    assert rc.jit == "auto"
    assert 'jit="auto"' in rt_doc
    assert "bfloat16" in rt_doc
    assert "SurrogateConfig" in rt_doc
    assert "1/mV" in rt_doc
    assert "0.05" in rt_doc and "0.1" in rt_doc


def test_core_doc_has_no_nonexistent_skill_refs_and_documents_tune():
    core_doc = (REPO_ROOT / "docs" / "reference" / "api" / "core" / "core.md").read_text(encoding="utf-8")
    assert "jaxfne-config" not in core_doc
    assert "jaxfne-modeling-optimization-schema" not in core_doc
    assert "batch_candidates" in inspect.signature(jtfne.Model.tune).parameters
    assert "batch_candidates" in core_doc
    assert callable(tune_handles)
    assert "tune_handles" in core_doc


def test_emitters_doc_covers_all_supported_families_and_class1():
    em_doc = (REPO_ROOT / "docs" / "reference" / "api" / "model" / "emitters.md").read_text(encoding="utf-8")
    for fam in _SUPPORTED_EMITTER_FAMILIES:
        assert fam in em_doc
    for fam in ("lif", "rate", "adex", "hh"):
        assert f'"{fam}"' in em_doc
    assert "4.1*v + 108" in em_doc
    # F03: all 6 emitter families have equations/units documented
    assert "I_bias_pA = C_pF * b" in em_doc
    assert "-tau_m * expm1(-dt/tau_m) * b" in em_doc
    assert "tau_ms * dr/dt" in em_doc


def test_tutorials_index_points_to_existing_dirs():
    tut_doc = (REPO_ROOT / "docs" / "tutorials" / "index.md").read_text(encoding="utf-8")
    assert "docs/tutorials/construct/" in tut_doc
    assert "docs/etudes/" in tut_doc
    assert "examples/08_neuronal_tensor_first.py" in tut_doc
    assert "examples/v031_single_izhikevich_neuron.py" in tut_doc
    assert (REPO_ROOT / "docs" / "tutorials" / "construct").is_dir()
    assert (REPO_ROOT / "docs" / "etudes").is_dir()
    assert (REPO_ROOT / "examples" / "08_neuronal_tensor_first.py").is_file()


def test_f05_gpu_regimes_crossover_faq_and_solvers_pointer():
    rt_doc = (REPO_ROOT / "docs" / "reference" / "api" / "core" / "runtime.md").read_text(encoding="utf-8")
    faq_doc = (REPO_ROOT / "docs" / "start" / "faq.md").read_text(encoding="utf-8")
    sol_doc = (REPO_ROOT / "docs" / "reference" / "api" / "core" / "solvers.md").read_text(encoding="utf-8")
    assert "Regime `D`" in rt_doc and "Regime `HI`" in rt_doc and "Regime `HF`" in rt_doc
    assert "9.30x" in rt_doc
    assert "enable_x64" in faq_doc and "recompilation_guard" in faq_doc and "delay_ms" in faq_doc
    assert "jaxfne.fields.proxy" in sol_doc and "jaxfne.compute_fields" in sol_doc
