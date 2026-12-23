---
name: jaxfne-release
description: Release candidate preparation — packaging, gates, artifacts, and authorized publication steps.
metadata:
  audience: agents
---
# jaxfne release procedure

## WHEN
Release-checkpoint work: candidate identity, version consistency, test gates, packaging, hashes, clean install, and authorized tag/release/PyPI/docs steps.

## AUTHORITIES
1. Repository `artifacts/AGENTS.md` (release identities, completion rule).
2. Version-specific paths: `artifacts/release/current_release_authorities.json`.
3. Active task mode: `artifacts/_temp/CURRENT_TASK.md` (local, gitignored; Gate 0 reads `mode:`). <!-- optional -->

## RULES
- Distinguish C_core, C_release, C_receipt, and C_head in receipts.
- Read the current release receipt and acceptance list from `current_release_authorities.json`; do not assume a version from skill prose.
- Release/tag/push/upload happens only with explicit user authorization.
- Record newly detected problems in the issue log immediately with IDs; a
  release with a non-empty Open section is blocked.

## STANDING ACCEPTANCE (per release)

- Docs: low-verbosity, theme matched, TFNE grammar + `mkdocs.yml` nav consistent.
- Code: canonical flattening; official JAX switches (`float32`/`64`, `cuda`/`cpu`).
- Stacks & issue log clean per `artifacts/AGENTS.md` and `artifacts/release/current_release_authorities.json`.
- Single full release executes once on green sealed commit; no partial releases.
- **Per-release OCMA Enhancement Tournament (`ocma-tournament-preegdss`):** Governed by `artifacts/AGENTS.md` (read-only/planning scan across disjoint zones before final Stage A qualification; promote actionable items to `artifacts/todo_stack.md`).

## STEPS
1. Run Gate 0 to verify branch alignment and required authorities for RELEASE mode.
2. Confirm candidate identity: version strings, changelog, and immutable candidate SHA.
3. Build and verify wheel/sdist packages; ensure zero private-tree leaks.
4. Run required gates (`scripts/run_test_gate.py` per scope), MkDocs strict, and clean-room install smoke.
5. Record exact immutable SHAs, package hashes, and release receipts.

## STOP
- Missing explicit authorization for any remote/release operation; gate confusion; hash mismatch.

## VERIFY
- Package hashes match the release receipt; clean checkout install passes smoke test.

## DONE
- Release candidate finalized and ready for independent seal.
