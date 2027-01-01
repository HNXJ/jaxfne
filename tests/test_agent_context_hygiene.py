"""
Hygiene test for Claude agent context.

Validates that durable agent context is properly maintained and protected.
"""

import json
import re
import subprocess
import sys
from pathlib import Path


class TestAgentContextHygiene:
    """Validate Claude agent context structure and discipline."""

    def test_durable_context_exists(self):
        """Assert durable context file exists at canonical location."""
        context_path = Path("artifacts/legacy/internal_docs/agent_context/claude/CLAUDE.md")
        assert context_path.exists(), f"Durable context missing: {context_path}"

    def test_durable_context_not_empty(self):
        """Assert context file has substantive content."""
        context_path = Path("artifacts/legacy/internal_docs/agent_context/claude/CLAUDE.md")
        content = context_path.read_text(encoding="utf-8")
        assert len(content) > 500, "Context file too short (< 500 chars)"

    def test_durable_context_has_key_sections(self):
        """Assert the archived context includes key guidance sections."""
        context_path = Path("artifacts/legacy/internal_docs/agent_context/claude/CLAUDE_ARCHIVE.md")
        content = context_path.read_text(encoding="utf-8").lower()

        required_sections = [
            "project identity",
            "repository",
            "api contract",
            "public vs private",
            "public wording",
            "tutorial deliverable",
            "generated output",
            "validation",
            "failure mode",
            "always do",
            "never do",
        ]

        for section in required_sections:
            assert section in content, f"Missing section: {section}"

    def test_durable_context_mentions_canonical_api(self):
        """Assert the archived context documents the historical Configuration API."""
        context_path = Path("artifacts/legacy/internal_docs/agent_context/claude/CLAUDE_ARCHIVE.md")
        content = context_path.read_text(encoding="utf-8")

        api_terms = [
            "Configuration()",
            ".runtime(",
            ".column(",
            ".cell_types(",
            ".probes(",
            "jtfne.construct(",
            "jtfne.simulate(",
            "signals.field",
        ]

        for term in api_terms:
            assert term in content, f"Missing API reference: {term}"

    def test_durable_context_mentions_public_private_separation(self):
        """Assert the archived context explains public/private surface boundaries."""
        context_path = Path("artifacts/legacy/internal_docs/agent_context/claude/CLAUDE_ARCHIVE.md")
        content = context_path.read_text(encoding="utf-8")

        # Should mention docs, tutorials as public
        assert "docs" in content.lower(), "Missing public surface: docs"
        assert "tutorial" in content.lower(), "Missing public surface: tutorial"

        # Should mention internal_docs as private
        assert "internal_docs" in content.lower(), "Missing private surface: internal_docs"

    def test_durable_context_mentions_generated_output_policy(self):
        """Assert the archived context documents generated output handling."""
        context_path = Path("artifacts/legacy/internal_docs/agent_context/claude/CLAUDE_ARCHIVE.md")
        content = context_path.read_text(encoding="utf-8")

        assert "tutorial_outputs" in content, "Missing generated output location"
        assert "JAXFNE_VALIDATE_TUTORIAL_OUTPUTS" in content, "Missing artifact gate env var"

    def test_durable_context_mentions_report_contract(self):
        """Assert the archived context specifies validation report requirements."""
        context_path = Path("artifacts/legacy/internal_docs/agent_context/claude/CLAUDE_ARCHIVE.md")
        content = context_path.read_text(encoding="utf-8")

        report_items = ["SHA", "branch", "test", "report", "receipt"]
        for item in report_items:
            assert item.lower() in content.lower(), f"Report contract missing: {item}"

    def test_claude_local_is_not_tracked(self):
        """Assert .claude/ directory is not tracked by git."""
        import subprocess

        result = subprocess.run(["git", "ls-files", ".claude"], capture_output=True, text=True, timeout=120)

        # Should return empty (no tracked .claude files)
        assert result.stdout.strip() == "", ".claude/ files are tracked (should be ignored)"

    def test_claude_is_ignored(self):
        """Assert .claude/ is in .gitignore."""
        gitignore_path = Path(".gitignore")
        assert gitignore_path.exists(), ".gitignore not found"

        content = gitignore_path.read_text(encoding="utf-8")
        assert ".claude" in content, ".claude/ not in .gitignore"

    def test_durable_context_warns_against_common_mistakes(self):
        """Assert the archived context documents known failure modes."""
        context_path = Path("artifacts/legacy/internal_docs/agent_context/claude/CLAUDE_ARCHIVE.md")
        content = context_path.read_text(encoding="utf-8")

        mistake_keywords = [
            "jbiophysic",  # wrong repo
            "stale artifact",  # stale outputs
            "API contract",  # assumption risk
            "low-level kernel",  # wrong API layer
            "tutorial milestone",  # version confusion
            "public wording",  # language discipline
            "generated output",  # tracking discipline
        ]

        for keyword in mistake_keywords:
            assert keyword.lower() in content.lower(), f"Missing failure mode guidance: {keyword}"

    def test_archived_context_is_explicitly_non_authoritative(self):
        """Historical context must not masquerade as current doctrine."""
        context_path = Path("artifacts/legacy/internal_docs/agent_context/claude/CLAUDE.md")
        content = context_path.read_text(encoding="utf-8")

        assert "ARCHIVAL ONLY" in content
        assert "not active worker authority" in content

        # The live CLAUDE.md is a pointer; stale identity/API strings must
        # only live in CLAUDE_ARCHIVE.md.
        assert "0.3.5" not in content, "Pointer file revives stale version string: 0.3.5"
        assert "Configuration()" not in content, "Pointer file revives stale API name"

    def test_active_context_uses_current_grammars(self):
        """The active guide keeps scientific and software grammars distinct."""
        content = Path("artifacts/AGENTS.md").read_text(encoding="utf-8")

        assert (
            "Emitter -> Source -> Field -> Probe -> Objective -> Optimizer -> Manifest" in content
        )
        assert "CircuitSpec -> construct -> Model -> simulate -> Signals" in content
        assert "Config -> Net -> Paradigm -> Objective -> Trainer" not in content
        assert "optional downstream workflow components" in content
        assert "not stages of either invariant grammar" in content

    def test_public_surfaces_terminate_in_manifest(self):
        """No current public-facing grammar may terminate in Evidence or revive the legacy chain."""
        surfaces = [
            # README and docs/index.md are minimum-word entry pages; grammars live
            # in artifacts/context.md and deeper docs.
            "artifacts/context.md",
            "docs/reference/api/index.md",
            "docs/theory/operator_doctrine.md",
        ]
        for path in surfaces:
            content = Path(path).read_text(encoding="utf-8")
            assert "Optimizer -> Manifest" in content or "Optimizer → Manifest" in content, (
                f"{path} does not terminate its scientific grammar in Manifest"
            )
            assert "Optimizer -> Evidence" not in content, f"{path} uses stale Evidence terminal"
            assert "Optimizer → Evidence" not in content, f"{path} uses stale Evidence terminal"
            assert "Config -> Net -> Paradigm" not in content, f"{path} revives the legacy chain"
            assert "Config → Net → Paradigm" not in content, f"{path} revives the legacy chain"

    def test_agent_router_is_root_file_not_public_pages(self):
        """Agents route through the root AGENTS.md; public pages carry no agent pointer (fact_stack, Hamm 2026-11-23)."""
        assert Path("artifacts/AGENTS.md").exists()
        assert "artifacts/AGENTS.md" in Path("AGENTS.md").read_text(encoding="utf-8")
        for page in ("README.md", "docs/reference/contributing.md"):
            text = Path(page).read_text(encoding="utf-8")
            assert "If you are an AI agent" not in text, f"{page} carries an agent pointer"

    def test_public_docs_carry_no_agent_governance(self):
        """fact_stack public-docs row: no agent governance under docs/ (task-ai-doc, 2026-11-23).

        Allowed: the changelog (verbatim history; its scope note names the internal documents) and the
        RBS/RBD terminology inventory (lists `AGENTS.md` as a file to align, carries no rule)."""
        allowed = {"docs/reference/changelog.md", "docs/theory/doctrine/rbs_rbd_hdp_inventory.md"}
        pattern = re.compile(r"agent governance|jarness|AGENTS\.md", re.IGNORECASE)
        pages = [p for p in Path("docs").rglob("*.md") if "archive" not in p.parts]
        assert len(pages) > 50, "the scan must see the docs tree"
        hits = sorted(p.as_posix() for p in pages
                      if p.as_posix() not in allowed and pattern.search(p.read_text(encoding="utf-8")))
        assert hits == [], f"agent governance text on public docs pages: {hits}"

    def test_repository_state_script_is_present(self):
        """Volatile checkout facts have a read-only derivation command."""
        script = Path("scripts/repo_state_snapshot.py")
        assert script.exists()
        assert "read-only" in script.read_text(encoding="utf-8")

    def test_revised_project_source_set_is_present(self):
        """The six-file mathematical source set has one canonical location."""
        source_root = Path("artifacts/project_sources")
        source_names = [
            "1_global_rules_and_restrictions.md",
            "2_jaxfne_objective_grammar.md",
            "3_jaxfne_visualization_rules.md",
            "4_tfne_theory_and_neural_tensor.md",
            "5_docs_tutorials_etudes_and_suites.md",
            "6_other_important_notes.md",
        ]
        for name in source_names:
            source = source_root / name
            assert source.is_file(), f"Missing project source: {source}"
            assert source.read_text(encoding="utf-8").strip()

    def test_no_secrets_in_context(self):
        """Assert context contains no API keys or credentials."""
        context_path = Path("artifacts/legacy/internal_docs/agent_context/claude/CLAUDE.md")
        content = context_path.read_text(encoding="utf-8")

        secret_patterns = [
            "api_key",
            "password",
            "token",
            "secret",
            "credential",
            "private_key",
        ]

        for pattern in secret_patterns:
            assert pattern.lower() not in content.lower(), f"Potential secret in context: {pattern}"


# Paths that were dead in the pre-P0 harness and must never return.
_REMOVED_DEAD_SKILL_PATHS = (
    "artifacts/control/skills/catalog-glossary-jaxfne/SKILL.md",
    "artifacts/control/skills/jaxfne-worker-context-router/SKILL.md",
    "artifacts/control/skills/jaxfne-frozen-use/SKILL.md",
)

_ACTIVE_SKILLS = (
    "jaxfne-core",
    "jaxfne-repo",
    "jaxfne-science",
    "jaxfne-audit",
    "jaxfne-release",
    "jaxfne-seal",
    "jaxfne-workflow",
    "vocabulary-audit",
    # Task-shaped skills around jaxfne.agent (0.5.5 item 5b).
    "jaxfne-model",
    "jaxfne-network",
    "jaxfne-state",
    "jaxfne-plasticity",
    "jaxfne-fields",
    "jaxfne-simulate",
    "jaxfne-verify",
    "jaxfne-inspect",
    # Lane dashboard refresh after a push (2026-10-20).
    "jaxfne-dashboard",
)

_TASK_ROUTES = {
    "ordinary modeling": "artifacts/control/skills/jaxfne-core/SKILL.md",
    "code modification": "artifacts/control/skills/jaxfne-repo/SKILL.md",
    "scientific experiment": "artifacts/control/skills/jaxfne-science/SKILL.md",
    "independent audit": "artifacts/control/skills/jaxfne-audit/SKILL.md",
    "release": "artifacts/control/skills/jaxfne-release/SKILL.md",
    "independent seal": "artifacts/control/skills/jaxfne-seal/SKILL.md",
    "vocabulary review": "artifacts/control/skills/vocabulary-audit/SKILL.md",
    "neuron model": "artifacts/control/skills/jaxfne-model/SKILL.md",
    "network specification": "artifacts/control/skills/jaxfne-network/SKILL.md",
    "hidden state": "artifacts/control/skills/jaxfne-state/SKILL.md",
    "plasticity": "artifacts/control/skills/jaxfne-plasticity/SKILL.md",
    "fields and probes": "artifacts/control/skills/jaxfne-fields/SKILL.md",
    "simulation": "artifacts/control/skills/jaxfne-simulate/SKILL.md",
    "identity verification": "artifacts/control/skills/jaxfne-verify/SKILL.md",
    "inspection": "artifacts/control/skills/jaxfne-inspect/SKILL.md",
    "lane dashboard refresh": "artifacts/control/skills/jaxfne-dashboard/SKILL.md",
}

_REQUIRED_AI_PATHS = (
    "artifacts/context.md",
    "artifacts/AGENTS.md",
    "artifacts/control/vocabulary/JAXFNE_VOCABULARY.md",
    "artifacts/control/subagents/vocabulary_critic.md",
    "artifacts/release/current_release_authorities.json",
    "scripts/run_test_gate.py",
    "scripts/harness/gate0_git_reality.py",
    *(f"artifacts/control/skills/{name}/SKILL.md" for name in _ACTIVE_SKILLS),
)


class TestAgentPathIntegrity:
    """Required local paths referenced by the active AI harness must exist."""

    def test_required_ai_paths_exist(self):
        missing = [p for p in _REQUIRED_AI_PATHS if not Path(p).exists()]
        assert not missing, f"Missing required AI paths: {missing}"

    def test_removed_dead_skill_paths_stay_absent(self):
        """Regression: pre-P0 dead skills must not reappear under artifacts/control/skills/."""
        for path in _REMOVED_DEAD_SKILL_PATHS:
            assert not Path(path).exists(), f"Dead skill path returned: {path}"

    def test_context_is_canonical_router(self):
        context = Path("artifacts/context.md").read_text(encoding="utf-8")
        agents_doc = Path("artifacts/AGENTS.md").read_text(encoding="utf-8")
        assert "## Task router (canonical)" in context
        # 751d0fe renamed "## TODO stack" to "## Project control" (two-file
        # control model); the router contract is the section, not the old name.
        assert "## Project control" in agents_doc
        assert "artifacts/todo_stack.md" in agents_doc
        assert "jaxfne-worker-context-router" not in context


class TestFreshAgentRouter:
    """Each ordinary task class resolves to one existing active skill."""

    def test_task_routes_resolve(self):
        for task, skill_path in _TASK_ROUTES.items():
            assert Path(skill_path).exists(), f"{task} route missing: {skill_path}"

    def test_active_skill_inventory(self):
        found = sorted(p.parent.name for p in Path("artifacts/control/skills").glob("*/SKILL.md"))
        assert found == sorted(_ACTIVE_SKILLS), f"Active skill inventory mismatch: {found}"

    def test_archived_frozen_use_not_in_active_inventory(self):
        assert not Path("artifacts/control/skills/jaxfne-frozen-use/SKILL.md").exists()
        assert Path("artifacts/legacy/skills/jaxfne-frozen-use/SKILL.md").exists()


class TestActiveSkillStaleness:
    """Active skills must not embed expired release/freeze policy."""

    _STALE_FRAGMENTS = (
        "40-day frozen-use",
        "Delta C_core = 0 during frozen period",
        "jaxfne_v0_4_17_final_100_goals.md` with direct procedure steps",
        "All 95 goals must be audited",
    )

    def test_generic_skills_have_no_expired_release_literals(self):
        offenders: list[str] = []
        for name in _ACTIVE_SKILLS:
            text = Path(f"artifacts/control/skills/{name}/SKILL.md").read_text(encoding="utf-8")
            if "40-day frozen-use" in text:
                offenders.append(name)
            if name == "jaxfne-repo" and "Delta C_core = 0" in text:
                offenders.append(f"{name}: Delta C_core freeze rule")
            if name in {"jaxfne-release", "jaxfne-seal"}:
                if (
                    "jaxfne_v0_4_17_final_100_goals.md" in text
                    and "current_release_authorities" not in text
                ):
                    offenders.append(f"{name}: hardcoded v0.4.17 acceptance path")
                if "95 goals" in text and "current_release_authorities" not in text:
                    offenders.append(f"{name}: hardcoded 95-goal count")
        assert not offenders, f"Stale release state in active skills: {offenders}"


class TestReleaseAuthorityInvariant:
    """RELEASE mode must refuse stale release authority."""

    def test_stale_release_target_fails_for_current_package(self):
        from scripts.harness.gate0_git_reality import (
            read_package_version,
            validate_release_authorities,
        )

        root = Path.cwd()
        package_version = read_package_version(root)
        authorities = json.loads(
            (root / "artifacts/release/current_release_authorities.json").read_text(
                encoding="utf-8"
            )
        )
        target = authorities["release_target_version"]
        err = validate_release_authorities(root, "RELEASE")
        if package_version == target:
            assert err is None
        else:
            assert err is not None
            assert "STALE_RELEASE_AUTHORITY" in err

    def test_release_authority_validation_ignored_for_code_mode(self):
        from scripts.harness.gate0_git_reality import validate_release_authorities

        assert validate_release_authorities(Path.cwd(), "CODE") is None


class TestFreshCloneTaskState:
    """Missing gitignored CURRENT_TASK must not block ordinary work."""

    def test_detect_task_mode_defaults_code_when_absent(self, tmp_path):
        from scripts.harness.gate0_git_reality import detect_task_mode

        mode, status = detect_task_mode(tmp_path, None)
        assert mode == "CODE"
        assert status == "absent"

    def test_current_task_example_is_tracked(self):
        assert Path("artifacts/control/harness/CURRENT_TASK.example.md").is_file()


class TestRepoStateSnapshotDetachedHead:
    """A detached HEAD is observable Git state, not missing Git data."""

    def test_detached_head_reports_detached_branch_and_passes_check(
        self, monkeypatch, capsys
    ):
        import scripts.repo_state_snapshot as rss

        def fake_run_git(*args):
            if args == ("branch", "--show-current"):
                return ""
            if args == ("rev-parse", "HEAD"):
                return "f" * 40
            if args[0] == "status":
                return ""
            if args[0] == "ls-remote":
                return None
            raise AssertionError(f"unexpected git call: {args}")

        monkeypatch.setattr(rss, "_run_git", fake_run_git)
        monkeypatch.setattr(
            rss,
            "_package_state",
            lambda: (
                {"version": "test", "jax_version": "test", "root_export_count": 0},
                [],
            ),
        )
        snapshot = rss.build_snapshot()
        assert snapshot["git"]["branch"] == "(detached)"
        assert snapshot["errors"] == []
        assert rss.main(["--check"]) == 0


class TestRepositoryStructure:
    """Validate core repository structure."""

    def test_canonical_repo_path(self):
        """Assert we're in the jaxfne repository."""
        repo_path = Path.cwd()
        assert (repo_path / "jaxfne").exists(), "jaxfne/ package directory not found"
        assert (repo_path / "tests").exists(), "tests/ directory not found"
        assert (repo_path / "docs").exists(), "docs/ directory not found"

    def test_internal_docs_exists(self):
        """Assert internal_docs directory exists."""
        assert Path("artifacts/legacy/internal_docs").exists(), (
            "artifacts/legacy/internal_docs/ directory not found"
        )

    def test_agent_context_directory_structure(self):
        """Assert agent context has expected structure."""
        context_dir = Path("artifacts/legacy/internal_docs/agent_context/claude")
        assert context_dir.exists(), "agent_context/claude directory not found"
        assert (context_dir / "CLAUDE.md").exists(), "CLAUDE.md not found in context dir"

    def test_report_hygiene_check(self):
        """Assert that scripts/report_hygiene_check.py reports clean.

        Invoked as a subprocess so the gate matches the real CLI entry point and
        does not depend on pytest's sys.path layout (repo root is not always
        importable as the ``scripts`` package under default collection).
        """
        script = Path("scripts/report_hygiene_check.py")
        assert script.is_file(), f"Missing hygiene gate script: {script}"
        result = subprocess.run(
            [sys.executable, str(script)],
            cwd=Path.cwd(),
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        assert result.returncode == 0, (
            f"report_hygiene_check failed\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
