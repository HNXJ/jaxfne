---
name: jaxfne-repo
description: Bounded implementation, debugging, testing, API changes, and repository verification for jaxfne.
metadata:
  audience: agents
---
# jaxfne repository procedure

## WHEN
CODE work on jaxfne: bounded implementation, debugging, testing, API changes, and repository verification.

## AUTHORITIES
1. Repository `artifacts/AGENTS.md` (branches, step completion rule).
2. Live code and executable bindings.

## RULES
- Pre-existing user changes are preserved.
- Patch the smallest semantic boundary; preserve compatibility and current declared invariants.
- Git remote mutation requires explicit authorization unless the active task authorizes it.

## STEPS
1. Execute Gate 0 (`scripts/harness/gate0_git_reality.py`).
2. Identify parameter/storage bindings in the selected backend.
3. Write cheap property/unit tests; attach assertions to shared minimal-circuit runs.
4. Run targeted tests and exact receipts.
5. Update affected docs and register in `mkdocs.yml` nav when public surfaces change.

## STOP
- Dirty tree ambiguity; unverified symbol; contradiction between authority and live code.

## CONTRIBUTION RECIPES (extend existing modules; no parallel engines)
- **New emitter / `ChannelSpec`:** declare units & `dt_ms` stiffness bound -> register in `jaxfne/emitter_registry.py` -> classify in `jaxfne/public_surface.py` -> add `dt`-invariance + `x64` + `jit`/`grad` tests in `tests/test_emitters*.py` -> update `docs/reference/api/model/emitters.md`.
- **New HDP / PK-PD / multiscale rule:** implement with `register_hdp_rule` (`jaxfne/hdp_rule.py`), declare `QuantityKind` + `aux_layout`, enforce positive bounded scale parameters, well-defined initial-step denominators, `dt`-invariance of stochastic moments, explicit spike-derivative width, and test fixed-`W` null & `plasticity_mask` invariance.
- **New field / analysis operator:** declare SI units vs `RELATIVE_PROXY`, add double-where AD guards at zero, `Precision.HIGHEST` where sensitive, update `docs/reference/api/readout/`.
- **PR gate chain:** `python scripts/run_test_gate.py dev` -> `python scripts/run_test_gate.py docs` -> `python scripts/audit_vocabulary.py --check` -> `JAX_PLATFORMS=cpu python scripts/run_test_gate.py broad`.

## VERIFY
- Targeted tests (both `JAX_ENABLE_X64=0` and `1` for numerics/optim) and exact receipts with output traces; delta report when material.

## DONE
- Scoped delta committed under step completion rule; `dev == origin/dev` verified when push is authorized.
