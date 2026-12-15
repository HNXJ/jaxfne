"""Receipt durability manifest verification (11C, task-receipts).

Verifies that every scored paper lane, hh-at01, and all 8 core_checks entries in
dashboard/sources.json have tracked score JSON anchors and (for the 9 external
paper lanes) portable external receipt SHA-256 anchors in
artifacts/release/receipt_durability_manifest_2026-12-02.json, without requiring
host drives (/mnt/d or /mnt/f) at test runtime.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO / "artifacts" / "release" / "receipt_durability_manifest_2026-12-02.json"
SOURCES_PATH = REPO / "dashboard" / "sources.json"

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

EXPECTED_EXTERNAL_LANES = frozenset(
    {
        "brunel2000",
        "caminos",
        "destexhe2009",
        "gsdr2026",
        "izhikevich2003",
        "jansenrit1995",
        "pcl-fig3",
        "potjans2014",
        "vogels2011",
    }
)

EXPECTED_CORE_LANES = frozenset(
    {
        "emitter-closed-form",
        "field-invariants",
        "granger-geweke",
        "head-forward",
        "numerics-references",
        "objective-optimizer-references",
        "plasticity-hand-values",
        "port-oracle-parity",
    }
)


def _sha256_file(path: Path) -> tuple[int, str]:
    data = path.read_bytes()
    return len(data), hashlib.sha256(data).hexdigest()


def _matches_published(actual_hex: str, token: str, kind: str) -> bool:
    if kind == "exact":
        return actual_hex == token
    if kind == "prefix":
        return actual_hex.startswith(token)
    if kind == "prefix_suffix":
        pre, suf = token.split("...")
        return actual_hex.startswith(pre) and actual_hex.endswith(suf)
    return False


def _source_file_path(source_ref: str, repo_root: Path) -> Path:
    rel = source_ref.split(":", 1)[0]
    return repo_root / rel


def validate_manifest(manifest: dict, repo_root: Path = REPO) -> list[str]:
    """Validate receipt durability manifest against repo files; return violations."""
    violations: list[str] = []
    if manifest.get("schema") != "jaxfne.receipt_durability_manifest.v1":
        violations.append(f"bad schema: {manifest.get('schema')!r}")
        return violations

    sources = json.loads((repo_root / "dashboard" / "sources.json").read_text(encoding="utf-8"))
    lanes = manifest.get("scored_lanes")
    if not isinstance(lanes, dict):
        return ["missing or non-dict scored_lanes"]

    expected_scored = {p["id"]: p for p in sources["papers"] if p.get("files")}
    anchored_ids = EXPECTED_EXTERNAL_LANES | EXPECTED_CORE_LANES | {"hh-at01"}
    missing_anchored = sorted(anchored_ids - set(expected_scored))
    if missing_anchored:
        violations.append(
            f"missing 2026-12-02 anchored scored lane(s) in sources.json: {missing_anchored}"
        )

    for pid in sorted(anchored_ids & set(expected_scored)):
        paper = expected_scored[pid]
        if pid not in lanes:
            violations.append(f"missing scored lane in manifest: {pid}")
            continue
        entry = lanes[pid]
        if entry.get("sources_lane_sha") != paper["lane"]["sha"]:
            violations.append(
                f"{pid}: sources_lane_sha mismatch "
                f"{entry.get('sources_lane_sha')} != {paper['lane']['sha']}"
            )

        tracked = entry.get("tracked_score_jsons") or []
        tracked_by_path = {item["path"]: item for item in tracked}
        for fkey, fval in (paper.get("files") or {}).items():
            sp = fval["path"] if isinstance(fval, dict) else fval
            rp = (
                "artifacts/etudes/papers/caminos/" + sp[len("artifacts/etudes/caminos/") :]
                if sp.startswith("artifacts/etudes/caminos/")
                else sp
            )
            if rp not in tracked_by_path:
                violations.append(f"{pid}: sources file {fkey} ({rp}) missing from tracked_score_jsons")

        for item in tracked:
            rel = item.get("path", "")
            digest = item.get("sha256", "")
            size_b = item.get("bytes")
            if not HEX64_RE.match(str(digest)):
                violations.append(f"{pid}: invalid sha256 for {rel}: {digest!r}")
            if not isinstance(size_b, int) or size_b <= 0:
                violations.append(f"{pid}: non-positive bytes for {rel}: {size_b!r}")
            disk = repo_root / rel
            if not disk.is_file():
                violations.append(f"{pid}: missing repo score JSON on disk: {rel}")
            else:
                actual_b, actual_hx = _sha256_file(disk)
                if actual_b != size_b or actual_hx != digest:
                    violations.append(
                        f"{pid}: repo score JSON mismatch for {rel}: "
                        f"manifest=({size_b}, {digest}) disk=({actual_b}, {actual_hx})"
                    )

        ext_list = entry.get("external_receipts") or []
        if pid in EXPECTED_EXTERNAL_LANES and not ext_list:
            violations.append(f"{pid}: external paper lane has no external_receipts")
        for ext in ext_list:
            eid = ext.get("external_id", "?")
            digest = ext.get("sha256", "")
            size_b = ext.get("bytes")
            if not HEX64_RE.match(str(digest)):
                violations.append(f"{pid}: invalid external sha256 for {eid}: {digest!r}")
            if not isinstance(size_b, int) or size_b <= 0:
                violations.append(f"{pid}: non-positive external bytes for {eid}: {size_b!r}")
            for pub in ext.get("published_hashes") or []:
                src = pub["source"]
                token = pub["published_hash"]
                kind = pub["match_kind"]
                src_path = _source_file_path(src, repo_root)
                if not src_path.is_file():
                    violations.append(f"{pid}: missing cited doc/json {src}")
                    continue
                text = src_path.read_text(encoding="utf-8")
                if kind == "prefix_suffix":
                    pre, suf = token.split("...")
                    if pre not in text or suf not in text:
                        violations.append(f"{pid}: {token!r} not found in {src}")
                elif token not in text:
                    violations.append(f"{pid}: {token!r} not found in {src}")
                if pub.get("verified"):
                    if not _matches_published(digest, token, kind):
                        violations.append(
                            f"{pid}: published hash mismatch for {eid}: "
                            f"anchor={digest} published={token} ({src})"
                        )
                elif not str(pub.get("discrepancy_note", "")).strip():
                    violations.append(
                        f"{pid}: unverified published hash {token} for {eid} lacks discrepancy_note"
                    )

        for diff in entry.get("repo_vs_warehouse_diffs") or []:
            rpath = repo_root / diff["repo_path"]
            if not rpath.is_file():
                violations.append(f"{pid}: missing repo_vs_warehouse_diffs file {diff['repo_path']}")
                continue
            actual_b, actual_hx = _sha256_file(rpath)
            if actual_b != diff["repo_bytes"] or actual_hx != diff["repo_sha256"]:
                violations.append(f"{pid}: repo_vs_warehouse_diffs repo hash mismatch for {diff['repo_path']}")
            if not HEX64_RE.match(str(diff.get("warehouse_sha256", ""))):
                violations.append(f"{pid}: invalid warehouse_sha256 in repo_vs_warehouse_diffs")

    # Cross-check external sha256 dicts embedded inside tracked score JSONs.
    ext_digests_by_lane = {
        pid: {e["archive_relpath"]: e["sha256"] for e in (lanes.get(pid, {}).get("external_receipts") or [])}
        for pid in EXPECTED_EXTERNAL_LANES
    }
    _check_embedded_score_hashes(repo_root, ext_digests_by_lane, violations)

    # Check caminos mapping covers every sources.json path.
    caminos_src = expected_scored.get("caminos", {})
    caminos_map = manifest.get("caminos_sources_mapping") or {}
    mapped = {m["sources_path"]: m for m in caminos_map.get("path_mappings") or []}
    want_caminos_paths = set()
    for items in (caminos_src.get("stage_artifacts") or {}).values():
        for item in items:
            want_caminos_paths.add(item["path"])
    for pr in caminos_src.get("preregs") or []:
        want_caminos_paths.add(pr["path"])
    for v in (caminos_src.get("files") or {}).values():
        want_caminos_paths.add(v["path"] if isinstance(v, dict) else v)
    missing_cam = sorted(want_caminos_paths - set(mapped))
    if missing_cam:
        violations.append(f"caminos_sources_mapping missing paths: {missing_cam}")
    for m in mapped.values():
        wp = repo_root / m["working_tree_path"]
        if not wp.is_file():
            violations.append(f"caminos working_tree_path missing: {m['working_tree_path']}")
        elif _sha256_file(wp)[1] != m["working_tree_sha256"]:
            violations.append(f"caminos working_tree_sha256 mismatch: {m['working_tree_path']}")

    return violations


def _check_embedded_score_hashes(
    repo_root: Path,
    ext_digests_by_lane: dict[str, dict[str, str]],
    violations: list[str],
) -> None:
    checks: list[tuple[str, str, str, str]] = []

    vogels = json.loads((repo_root / "artifacts/etudes/papers/vogels2011/run/p3_v4_score.json").read_text(encoding="utf-8"))
    for k, hx in (vogels.get("inputs") or {}).items():
        checks.append(("vogels2011", f"vogels2011/scored_P3v4_b23c9b49/scored/{k}", hx, "vogels p3_v4_score.json"))

    gsdr = json.loads((repo_root / "artifacts/etudes/papers/gsdr2026/run/p3_fit_score.json").read_text(encoding="utf-8"))
    for k, hx in (gsdr.get("sha256") or {}).items():
        checks.append(("gsdr2026", f"gsdr/P3_fit_8516a005/{k}", hx, "gsdr p3_fit_score.json"))

    dest = json.loads((repo_root / "artifacts/etudes/papers/destexhe2009/run/p3_v3_verdict.json").read_text(encoding="utf-8"))
    for k, hx in (dest.get("inputs") or {}).items():
        checks.append(("destexhe2009", f"destexhe2009/P3v3_signed_2d17488b/scored/{k}", hx, "destexhe p3_v3_verdict.json"))

    jr = json.loads((repo_root / "artifacts/etudes/papers/jansenrit1995/score/p3_v1_score.json").read_text(encoding="utf-8"))
    for k, hx in (jr.get("receipt_sha256") or {}).items():
        checks.append(("jansenrit1995", f"jansen_rit1995/p3_v1_scored_7ef8ff99/{k}", hx, "jansenrit p3_v1_score.json"))

    plos = json.loads((repo_root / "artifacts/etudes/papers/caminos/scores/plos/plos_rasters_2_3.json").read_text(encoding="utf-8"))
    checks.append(("caminos", "caminos/plosr_7f7a660e/manifest.json", plos["manifest_sha256"], "plos_rasters_2_3.json"))

    for lane_id, relpath, expected_hx, src_label in checks:
        got = ext_digests_by_lane.get(lane_id, {}).get(relpath)
        if got != expected_hx:
            violations.append(
                f"{lane_id}: embedded hash in {src_label} for {relpath} "
                f"expected={expected_hx} got={got}"
            )


def test_every_scored_lane_has_durability_anchor():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert len(manifest["scored_lanes"]) == 18
    assert validate_manifest(manifest, REPO) == []


def test_no_host_drive_paths_required_and_counts():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    lanes = manifest["scored_lanes"]
    assert set(lanes) == EXPECTED_EXTERNAL_LANES | EXPECTED_CORE_LANES | {"hh-at01"}
    for pid in EXPECTED_EXTERNAL_LANES:
        assert len(lanes[pid]["external_receipts"]) >= 1
    for pid in EXPECTED_CORE_LANES | {"hh-at01"}:
        assert len(lanes[pid]["tracked_score_jsons"]) >= 1


@pytest.mark.parametrize(
    "mutator",
    [
        "tamper_repo_sha256",
        "tamper_repo_bytes",
        "drop_scored_lane",
        "tamper_external_sha256",
        "zero_external_bytes",
    ],
)
def test_planted_breaks_fail_validation(mutator: str):
    manifest = copy.deepcopy(json.loads(MANIFEST_PATH.read_text(encoding="utf-8")))
    if mutator == "tamper_repo_sha256":
        manifest["scored_lanes"]["brunel2000"]["tracked_score_jsons"][0]["sha256"] = "0" * 64
    elif mutator == "tamper_repo_bytes":
        manifest["scored_lanes"]["hh-at01"]["tracked_score_jsons"][0]["bytes"] += 1
    elif mutator == "drop_scored_lane":
        del manifest["scored_lanes"]["head-forward"]
    elif mutator == "tamper_external_sha256":
        manifest["scored_lanes"]["gsdr2026"]["external_receipts"][0]["sha256"] = "f" * 64
    elif mutator == "zero_external_bytes":
        manifest["scored_lanes"]["potjans2014"]["external_receipts"][0]["bytes"] = 0

    violations = validate_manifest(manifest, REPO)
    assert violations, f"planted break {mutator} unexpectedly passed validation"
