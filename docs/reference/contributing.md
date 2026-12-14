# Contributing to jaxfne

This guide covers setup, validation, and
expectations for human contributors.

## Quick links

- [Changelog](changelog.md)
- [Documentation](https://jaxfne.readthedocs.io/)
- [Scope & status](project/scope_and_status.md)
- [Code of Conduct](https://github.com/HNXJ/jaxfne/blob/main/.github/CODE_OF_CONDUCT.md)
- [GitHub Issues](https://github.com/HNXJ/jaxfne/issues) · [Discussions](https://github.com/HNXJ/jaxfne/discussions)

## Development setup

```bash
git clone https://github.com/HNXJ/jaxfne.git
cd jaxfne
pip install -e ".[dev,viz]"
```

Use **`python3`** (3.11 and 3.15 tested). Canonical import: `import jaxfne as jtfne`.

## Before you open a PR

1. **Scope:** Small, focused changes. Preserve public APIs unless the PR explicitly documents a break.
2. **Claims:** Don't overclaim simulated outputs; see [Scope & status](project/scope_and_status.md).
3. **Visualization:** Simulation-signal plotting belongs in `jaxfne/vis/*` only.
4. **Tests:** Add or extend tests for behavior you change. Do not weaken tests to hide failures.
5. **Docs:** User-facing behavior changes need matching docs in the same PR.

### Validation commands

```bash
python3 scripts/evidence_inventory.py
python3 scripts/run_test_gate.py dev
JAX_PLATFORMS=cpu python3 scripts/run_test_gate.py broad
python3 -m mkdocs build --strict
```

Docs-only PRs: run `python3 -m mkdocs build --strict` at minimum.

## Code style

- PEP 8, type hints where practical, docstrings on public APIs
- JAX: `jax.numpy`, explicit PRNG keys, `lax.scan` for time, `vmap` for batches
- Keep I/O, plotting, and JSON outside `jit`

## Pull request expectations

- Link related issues
- Describe validation you ran (exact commands + results)
- Keep proxy/scaffold outputs labeled as such (see [Scope & status](project/scope_and_status.md))

## Questions?

Open a [discussion](https://github.com/HNXJ/jaxfne/discussions) or issue on GitHub.
