# `task-repl-tfne` (`11D`, T-105) — TFNE-2 AdEx Replication Lanes. CLOSED.

**Committed SHA:** `b37a5c3603cf2ba3afbd9a955e0395786afd2139` (`jaxfne/` unchanged through `fc8a679a` / `9f19c339`; `tests/test_tfne_replication_lanes.py` re-verified `4 passed in 5.35s` on CPU at `9f19c339`)
**Scope:** `jaxfne/tfne.py`, `tests/test_tfne_replication_lanes.py`, `artifacts/programme/receipts/tfne/tfne_replication_lanes_receipt.md`, `artifacts/programme/design/plans/arxiv_paper_plan.md`, and regenerated `docs/reference/errors.md`. No changes to `jaxfne.__all__`, `jaxfne.tfne.__all__`, `jaxfne/_construct_adex.py` (`ADEX_CONSUMED` / `ADEX_UNSET_IS_DEFAULT`), or etude sources.

## Delivered

1. **Per-statement rule options in `jaxfne/tfne.py`:**
   - `RuleStmt` and `RelationRecord` carry optional `weight`, `tau_ms`, and `reversal_mV` (`None` default).
   - `_parse_rulestmt` accepts `mech`, `delay`, `weight`, `tau_ms`, `reversal_mV`, rejecting duplicates, booleans, non-numeric or non-finite values, and `tau_ms <= 0` (`TFNEMechanismNotPermitted`).
   - `_emit_rulestmt` emits the new options only when set, preserving byte-identical normalization for existing specs and replay idempotency (`normalize(parse(normalize(p))) == normalize(p)`).
   - `resolve_mechanism` validates canonical `reversal_mV` against `standard_receptor_specs()` (`TFNEMechanismNotPermitted` on mismatch) and populates `ResolvedMechanism.reversal_mV` on custom mechanisms.
   - `_resolve_relation_mechanism` merges per-statement `tau_ms`/`reversal_mV` and blocks rule-level custom kinetics from leaking onto a differing per-statement `mech` (`TFNEMechanismUnresolved`).
   - `_rule_connection_params` optionally reads and validates `sampling in ("bernoulli", "capped_bernoulli", "density")` (`E_SAMPLING_UNSUPPORTED`), omitting `"sampling"` from `connection_specs` when unset; `realize()` applies per-statement `rel.weight` overrides.

2. **`to_configuration(..., emitter="adex")` in `jaxfne/tfne.py`:**
   - Signature extended with `adex_decay=None`, `adex_step_order=None`, `sampling=None`; non-`adex` emitters refuse `adex_decay` / `adex_step_order` and preserve their existing path.
   - Validates `adex_decay in _DECAYS`, `adex_step_order in _STEP_ORDERS` (default `"default"`), contiguous single-block cell types matching `_counts_from_fractions`, explicit non-zero-step `delay_ms` (`_tfne_delay_steps`), and finite `(tau_ms > 0, reversal_mV)` per distinct `(mech, tau_ms, reversal_mV)`.
   - Emits a clean `Configuration` inside `ADEX_CONSUMED` (no extra metadata keys; `sign=None`; `with_rule_allow_self_connections` only when `allow_self=True`).

3. **Replication lanes (`tests/test_tfne_replication_lanes.py`):**
   - **Lane 1 (`destexhe2009`, `n_rs=160, n_fs=40, p=0.02, seed=1`):**
     - `digest`: `23bf5daad6f6b291da1a3ed1f05ab9a24df3504d95c9b118218fdb93765421d4`
     - `realization_sha256`: `3e6879a489939e01d611380a45766efdb1b1131e05cd74b3a6679428eb400cc4`
     - Provenance: `Net.E == (0, 160)`, `Net.PV == (160, 200)`, 511 realized and compiled edges.
     - Bit-exact compiled edges (`edge_pre`, `edge_post`, `edge_weight_nS`, `receptor_tau_ms`, `receptor_reversal_mV`, `edge_delay_steps`) and bit-exact `(spikes, V_m)` (`spikes.sum() == 2028` over 50 ms kick) against `destexhe_api.build_spec(n_rs=160, n_fs=40, seed=1)`.
   - **Lane 2 (`caminos`):**
     - Small `p=1.0` (`16 E, 2 PV, 2 SOM`, 50 ms, `adex_decay="euler"`, 374 edges): bit-exact edge multiset, zero `PV->SOM` and `SOM->SOM` edges, and bit-exact `(spikes, V_m)` (`spikes.sum() == 31`) across explicit 7-rule, S14 exclusion (`PV !> SOM`, `SOM !> SOM`), and matched `Configuration` builder.
     - Scaled `N=950` (`800:75:75, p=0.05, 100 ms`, `n_sources=40, rate_hz=40.0`, `seed=1`):
       - Explicit 7-rule `digest`: `1a6d87c6686b7542ab9d783f7b468cfc7520d7908d07517aff033af3581ad4cd`, `realization_sha256`: `25749f543a7cc4b8883ca60bd5e2d9789500b82e088715686db39a58ed7e5393`, `n_edges=44654`.
       - S14 exclusion `digest`: `7a0a5a2c03895ced703208e5ca3829902dda7bf700948df79a8fae6780308310`, `realization_sha256`: `cbc7e6d28d3d739b0e2024ef93f3f7e392ea433a9f8d9f3fa78d8c66925360ed`, `n_edges=44654`, `exclusions`: `['e9:direct[-]:Net.Inh.PV[PV]!>Net.Inh.SOM[SOM]', 'e10:direct[-]:Net.Inh.SOM[SOM]!>Net.Inh.SOM[SOM]']`.
       - Provenance: `Net.E == (0, 800)`, `Net.Inh.PV == (800, 875)`, `Net.Inh.SOM == (875, 950)`, zero `PV->SOM` / `SOM->SOM` edges, bit-exact `caminos_api.spikes_to_counts` and `V_m` (`spikes.sum() == 2604`).
   - Boundary note: external Poisson drives and emitter-parameter overrides (`apply_destexhe_params`) remain outside `tfne/2`, and the other 7 scored replication lanes remain simulator validation on the public API.

## Historical pre-commit verification command (`b37a5c36` clone; re-verified at `9f19c339` above)

```
# Original B-2026-12-02-9 clone run (superseded by clean-dev 9f19c339 rerun above):
JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false TMPDIR=/home/hamm/.cache/claude-tmp \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
/home/hamm/.venvs/jaxfne/bin/pytest -q \
  tests/test_tfne_*.py tests/test_adex_route.py \
  tests/test_public_surface_contract_v0413.py tests/test_public_api_snapshot_v034.py \
  tests/test_artifacts_root_layout.py tests/test_artifacts_tree_degree.py
-> 443 passed, 36 warnings in 90.29s

/home/hamm/.venvs/jaxfne/bin/python scripts/generate_errors_index.py --write
-> errors index rewritten: 2623 raise sites in 121 modules
```
