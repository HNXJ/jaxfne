"""AT-00-R3: mechanical source-vs-registry inheritance check (import, not subprocess)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import artifacts.atlas.at_manifest as M  # noqa: E402 (repo root on sys.path, see lines above)
import scripts.check_atlas_inheritance as C  # noqa: E402 (repo root on sys.path, see lines above)

SOURCE = ROOT / "artifacts" / "project_sources" / "8_atlas.md"


def test_source_block_parses_to_registry_stage_sets():
    sets, notes = C.parse_source_sets(SOURCE)
    assert list(sets) == ["S1", "S2-4", "S5-7", "S8-9", "S10"]
    for stage in C.STAGE_ORDER:
        assert sets[stage] == set(M.STAGE_COMPONENTS[stage]), stage
    assert any("8_atlas.md" in n for n in notes)


def test_inheritance_valid_on_current_tree():
    errors, sets, _notes = C.check(SOURCE, ROOT)
    assert errors == []
    assert C.diff_against_registry(sets) == []
    assert M.inheritance_check() == []


def test_parse_source_flags_duplicate_and_unknown_stages(tmp_path):
    dup = tmp_path / "dup_atlas.md"
    dup.write_text(
        "\\begin{array}{rcl}\n"
        "S_1 &:& X, Q, \\Phi \\\\\n"
        "S_1 &:& X, Q, \\Phi \\\\\n"
        "S_{2-4} &:& + W, B, r, \\text{interaction} \\\\\n"
        "S_{5-7} &:& + N, \\rho, \\text{collective state} \\\\\n"
        "S_{8-9} &:& + \\text{area hierarchy, long delays} \\\\\n"
        "S_{10} &:& + G, D \\\\\n"
        "\\end{array}\n",
        encoding="utf-8",
    )
    assert C.main(["--source", str(dup)]) == 2

    unk = tmp_path / "unk_atlas.md"
    unk.write_text(
        "\\begin{array}{rcl}\n"
        "S_1 &:& X, Q, \\Phi \\\\\n"
        "S_{2-4} &:& + W, B, r, \\text{interaction} \\\\\n"
        "S_{5-7} &:& + N, \\rho, \\text{collective state} \\\\\n"
        "S_{8-9} &:& + \\text{area hierarchy, long delays} \\\\\n"
        "S_{10} &:& + G, D \\\\\n"
        "S_{11} &:& + Z \\\\\n"
        "\\end{array}\n",
        encoding="utf-8",
    )
    assert C.main(["--source", str(unk)]) == 2


def test_parse_source_handles_bad_utf8_and_uses_doc_name(tmp_path):
    bad = tmp_path / "bad.md"
    bad.write_bytes(b"\xff\xfe")
    assert C.main(["--source", str(bad)]) == 2

    custom = tmp_path / "custom_atlas.md"
    custom.write_text(SOURCE.read_text(encoding="utf-8"), encoding="utf-8")
    _sets, notes = C.parse_source_sets(custom)
    assert any("custom_atlas.md:" in n for n in notes), notes
    assert not any("8_atlas.md:" in n for n in notes), notes
