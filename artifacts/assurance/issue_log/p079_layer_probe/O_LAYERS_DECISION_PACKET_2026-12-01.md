# O-LAYERS Owner-Decision Packet (P-079, 2026-12-01)

- **Status:** **AWAITING OWNER AUTHORIZATION** — no selector code in `jaxfne/` or `tests/` has changed (`git diff --stat 3702887f 61d2c424 -- jaxfne/ tests/` is empty).
- **Baseline SHA:** `61d2c424c198d46a75d75e9c446b36f3eeff87bb` (`jaxfne/` and `tests/` identical to `3702887f` and `026247e7`).
- **Probe tooling (read-only):** `artifacts/assurance/issue_log/p079_layer_probe/` (`layer_probe_plugin.py`, `layer_probe_run.sh`, `layer_probe_aggregate.py`, `layer_rule_selftest.py`).

---

## 1. Proposed Contract (Option 1, Area-Local — Not Implemented)

After applying all other selector keys (`area`, `cell_type`/`cell_types`, `ids`, `model` in ensembles), each anatomical area resolves requested `layer`/`layers` names on its own against the layer labels present among the candidate cells in that area:

1. A requested label that exists in that area selects **only itself** there.
2. An absent superficial name (`L2`, `L3`, `L2/3`, `L23`) falls back to the superficial labels present in that area.
3. Any other absent name selects nothing in that area.

| Labels present in area | Selector | Proposed match | Current `sign_only` | Current `mechanism_aware` |
|---|---|---|---|---|
| `L2, L3` | `L2` | `L2` | `L2, L3` (diverges) | `L2` |
| `L2, L3` | `L2/3` | `L2, L3` | `L2, L3` | *(none)* (diverges) |
| `L2/3` | `L2` | `L2/3` | `L2/3` | *(none)* (diverges) |
| `L2/3` | `L3` | `L2/3` | `L2/3` | *(none)* (diverges) |
| `L2, L3, L2/3` | `L2` | `L2` | `L2, L3, L2/3` (diverges) | `L2` |
| `L2, L3, L2/3` | `L2/3` | `L2/3` | `L2, L3, L2/3` (diverges) | `L2/3` |

- **Self-test (`layer_rule_selftest.py` at `61d2c424`):** `SELFTEST_OK` (exit 0) across all six rows above, absent non-superficial / no-superficial-present checks, and the mixed-area separator (`A` split `L2/L3`, `B` merged `L2/3`, selector `layers=['L2']` with no `area` key: area-local picks `{0, 3}` vs selector-wide `{0}`).

---

## 2. Measured Probe Coverage (`observe` Mode)

### 2.1 Whole `tests/` Tree (Pass 1, `026247e7` — `tests/` unchanged at `61d2c424`)
- **Pytest:** `8731 passed, 53 skipped, 4 xfailed` (0 failed).
- **Probe counts:** `18,289` selector calls; `14,206` with a `layer`/`layers` key; `1,740` with a superficial layer name across `25` test files; `4` differing calls (`tests/test_connections_compiler.py`); `0` probe errors.

### 2.2 All 9 Pytest Paper Lanes (`61d2c424`, `rc=0` on all 9)

| Lane | Pytest result | Selector calls | With layer key | Superficial calls (compiler) | Differing calls | Probe errors | Scientific meaning / impact |
|---|---|---|---|---|---|---|---|
| `brunel2000` | `25 passed` | 136 | 136 | 0 | 0 | 0 | Uses `AreaConnection` with non-superficial layer label; zero superficial selectors, zero change. |
| `caminos` | `300 passed` | 350 | 0 | 0 | 0 | 0 | Uses `Configuration.connections()` on `cell_type` only; zero layer selectors, zero change. |
| `gsdr2026` | `15 passed` | 396 | 0 | 0 | 0 | 0 | Uses `Configuration.connections()` on `cell_type` only; zero layer selectors, zero change. |
| `jansenrit1995` | `19 passed` | 0 | 0 | 0 | 0 | 0 | Neural-mass lane; does not call either rule compiler. |
| `mejias2016` | `10 passed` | 150 | 150 | 74 (`mechanism_aware`) | 0 | 0 | Declares `("L23", "L56")` (`mejias2016_api.py:57`) and queries `"L23"` via `AreaConnection`; exact label present, so Option 1 = current behavior, zero scientific change. |
| `pcl` | `89 passed, 14 skipped` | 0 | 0 | 0 | 0 | 0 | Custom LIF/STDP path; does not call either rule compiler. |
| `potjans2014` | `36 passed` | 1,764 | 1,764 | 454 (`mechanism_aware`) | 0 | 0 | Declares `("L23", "L4", "L5", "L6")` (`potjans2014_api.py:69`) and queries `"L23"` via `AreaConnection`; exact label present, so Option 1 = current behavior, zero scientific change. |
| `qlearning` | `9 passed` | 10 | 0 | 0 | 0 | 0 | Uses `Configuration.connections()` on `cell_type` only; zero layer selectors, zero change. |
| `vogels2011` | `35 passed` | 224 | 224 | 0 | 0 | 0 | Uses `AreaConnection` with non-superficial layer label; zero superficial selectors, zero change. |
| **Total (9 lanes)** | **`538 passed, 14 skipped, 0 failed`** | **3,030** | **2,274** | **528** | **0** | **0** | **Zero cell or edge change in any of the 9 pytest paper lanes.** |

---

## 3. Affected Configurations — Cell Deltas (Separate from Edge Deltas)

Across `tests/` (`18,289` calls) and the 9 paper lanes (`3,030` calls), **only the 4 pinned cases** in `tests/test_connections_compiler.py::test_superficial_layer_names_select_the_same_cells_on_both_compilers` (`_two_area_base()`: V1 E = 49 cells; V2 = `{L1: 10, L2: 25, L3: 20, L4: 10, L5: 20, L6: 15}`) change selected cells under Option 1:

| Test case / parameter | Compiler | Selector | Area | Current cells | Proposed (Option 1) cells | Cells added | Cells removed |
|---|---|---|---|---:|---:|---:|---:|
| `[L2/3]` | `mechanism_aware` | `{"area": "V2", "layers": ["L2/3"]}` | `V2` | 0 | 45 | +45 | 0 |
| `[L23]` | `mechanism_aware` | `{"area": "V2", "layers": ["L23"]}` | `V2` | 0 | 45 | +45 | 0 |
| `[L2]` | `sign_only` | `{"area": "V2", "layers": ["L2"]}` | `V2` | 45 | 25 | 0 | -20 |
| `[L3]` | `sign_only` | `{"area": "V2", "layers": ["L3"]}` | `V2` | 45 | 20 | 0 | -25 |

*(The complementary compiler in each case already selects those exact proposed counts: `sign_only` selects 45 for `L2/3` and `L23`; `mechanism_aware` selects 25 for `L2` and 20 for `L3`.)*

---

## 4. Affected Configurations — Realized Edge Deltas Under Identical Seeds (Pass 2)

Pass 2 ran both `observe+capture` and `apply+capture` at `61d2c424` over all **25 superficial-using test files** and both **superficial-using paper lanes** (`mejias2016`, `potjans2014`):

- **25 test files (`-n 8`):**
  - `observe`: `522 passed, 4 xfailed`, `5,211` calls, `4,854` with layer key, `1,744` superficial, `4` differ, `0` probe errors; `340` `.npz` captures.
  - `apply`: `522 passed, 4 failed` (all 4 failures confirmed `[XPASS(strict)]` on the 4 pinned `test_superficial_layer_names_select_the_same_cells_on_both_compilers` cases), `5,211` calls, `4,851` with layer key, `1,744` superficial, `4` differ, `0` probe errors; `340` `.npz` captures.
  - **Paired edge comparison:** `339` paired captures (`335` with **0** edge delta; **4** with non-zero edge delta, listed below). One unpaired capture pair in `tests/test_protocol_e_e4_implementation.py` resulted from `-n 8` scheduling of module-scoped fixture `e4_null`; a serial Pass 2 rerun of `tests/test_protocol_e_e4_implementation.py` (`16 passed` in both modes, `64` calls, `32` with layer key, `16` superficial, `0` differ, `0` errors) yielded `8` paired captures, `0` unpaired, `0` uncaptured superficial tests, and `0` edge deltas.
- **Paper lanes (`mejias2016`, `potjans2014`):**
  - `mejias2016`: `10 passed` in both `observe` and `apply`; `7` paired captures, `0` unpaired, `0` uncaptured, **`0` edge deltas**.
  - `potjans2014`: `36 passed` in both `observe` and `apply`; `21` paired captures, `0` unpaired, `0` uncaptured, **`0` edge deltas**.
- **Capture-coverage disclosure:** `16` superficial-using test IDs across 8 files (`test_augment.py` [5], `test_balanced_preset_acceptance.py` [4], `test_closure_hp_reconciliation.py` [1], `test_connection_selector_plural_keys.py` [1], `test_neuronal_tensor.py` [1], `test_neuronal_tensor_geometry.py` [1], `test_paradigm_model_targets.py` [1], `test_pcl_topology.py` [2]) had no `.npz` capture because they call `construct_neuronal_tensor`, `compile_connection_rules`, or a local `from jaxfne import construct` binding rather than `jaxfne.construct`/`jaxfne.connect`. All 16 recorded `differs=0` in both `observe` and `apply` modes (identical selected cells → inferred 0 edge delta under identical seeds; observed on all 339 + 8 + 7 + 21 paired captures).

### Realized Edge Deltas (Model `edge_list` Totals, `probability=1.0`, Baseline = 19,800 Within-Area Edges)

| Test ID (`tests/test_connections_compiler.py::...`) | Capture ord | Compiler | Selector | Area | Edges (`observe`) | Edges (`apply`) | Edges added | Edges removed | `apply` cross-compiler parity |
|---|---:|---|---|---|---:|---:|---:|---:|---|
| `...[L2/3]` | `002` | `mechanism_aware` | `{"area": "V2", "layers": ["L2/3"]}` | `V2` | 19,800 | 22,005 | **+2,205** | 0 | `equal=True` (`001` & `002` = 22,005) |
| `...[L23]` | `002` | `mechanism_aware` | `{"area": "V2", "layers": ["L23"]}` | `V2` | 19,800 | 22,005 | **+2,205** | 0 | `equal=True` (`001` & `002` = 22,005) |
| `...[L2]` | `001` | `sign_only` | `{"area": "V2", "layers": ["L2"]}` | `V2` | 22,005 | 21,025 | 0 | **-980** | `equal=True` (`001` & `002` = 21,025) |
| `...[L3]` | `001` | `sign_only` | `{"area": "V2", "layers": ["L3"]}` | `V2` | 22,005 | 20,780 | 0 | **-1,225** | `equal=True` (`001` & `002` = 20,780) |

*(Each cross-area edge count equals `49` V1 `E` cells × target cells added/removed: `49 * 45 = 2,205`; `49 * 20 = 980`; `49 * 25 = 1,225`.)*

---

## 5. Configurations Outside Probe Coverage (Static Repo Inventory)

| Location | Mechanism / pattern | Superficial layer usage & status |
|---|---|---|
| `jaxfne/neuronal_tensor.py:3240,3438` | Tensor bridge (`_wire_connection`) emits `cfg.connections(source={"layer": conn.source_layer, ...}, ...)` | Dynamic from tensor specs; covered only where a test or lane builds a tensor. |
| `artifacts/protocol_e_integration/e1_hierarchy_runtime_spec.json:37,44` & `jaxfne/protocol_e_integration/e1_execution.py:103,109` | Split areas `["L2", "L3", "L4", "L5"]`; FF/FB selectors use `layers: ["L2", "L3"]` together | Covered indirectly by `test_protocol_e_e1..e5` (`0` diff); unexecuted standalone JSON spec matches exact split labels. |
| Non-pytest paper folders: `destexhe2009/destexhe_api.py:102`, `izhikevich2003/core/run_izh_core.py:132-134`, `pcl_h/`, `lee2025/`, `mazzoni2015/` | `destexhe2009` and `izhikevich2003` select by `cell_type` only (no layer key); `pcl_h` has no `.connections()`; `lee2025` and `mazzoni2015` hold `NOTES.md` only | Outside pytest probe; no layer selectors present. |
| `scripts/` (`cortical_column_localized_workflow.py:90`, `perf/w10_allocation_map.py:347`, `archive/benchmark_054_scaling.py:82-97`, `internal/onum_measure.py:164`) | `.connections()` / `connect(..., edges=...)` with `{}` or `area`/`cell_type`/`model` only (no layer key) | Outside probe; no layer selectors present. |
| `scripts/hdp_1000_neuronal_tensor_column.py:98-101`, `scripts/build_canonical_neuronal_tensor_configs.py:63-82` | `InterConnection` rules match exact layer names of the same script's declared layers (`L2`/`L3` or `L2/3`) | Outside probe; exact match = Option 1. |
| `examples/`, `artifacts/tutorials/**/*.ipynb`, `docs/` | `examples/` has no `.connections()` with superficial layers; `docs/start/quickstart.md:126` uses `L4`; notebooks call `inter_column_connectivity` without `layer_to_layer_map` override; `docs/guides/grammar/configuration_grammar.md:128-131` documents the current compiler split | Outside probe; grammar doc will need update if Option 1 is authorized. |
| Inter-column layer maps: `jaxfne/_construct_connectivity.py:29-106`, `jaxfne/_construct_population.py:812`, `jaxfne/builders.py:327,563,570,623`, `jaxfne/configs/legacy/spectrolaminar_default.json:161` | `_interarea_W` uses `_interarea_layer_set` (unconditional superficial alias) on default pairs `[("L2/3", "L4"), ("L6", "L1"), ("L6", "L5")]` or explicit `layer_to_layer_map` (`builders.py:327` uses `{"L2/3": "core"}`) | Outside `.connections()` contract (Scope Question 1 below); no repo caller passes `"L2"` or `"L3"` in `layer_to_layer_map` on a split column. |

---

## 6. Owner Decisions Requested (Ranked Options, Recommendation First)

### Decision 1 — Main Rule (`O-LAYERS`)
1. **(Recommended) Authorize Option 1 (area-local) on both `.connections()` compilers:** after other selector keys, resolve layer labels per area (exact match if present in that area; superficial fallback `{"L2", "L3", "L2/3", "L23"}` only when that superficial name is absent in that area; other absent names select nothing). Aligns both compilers, preserves `L2/3` feedforward tolerance across split/merged columns, and makes `L2` vs `L3` exact on split columns (impact outside the 4 pinned tests: 0 cell/edge changes across `tests/` and all 9 pytest paper lanes).
2. **Option 2 (global superficial alias on both compilers):** apply `_interarea_layer_set` on `mechanism_aware` as well; makes `"L2"` select `L3` too on split columns.
3. **Option 3 (exact names only on both compilers):** remove `_interarea_layer_set` from `.connections()`; breaks documented `"L2/3"` → split-column tolerance (`test_connections_layer_merged_scheme_tolerant`).
4. **Decline:** leave the two compilers divergent and keep the 4 strict xfails.

### Decision 2 — Scope Question 1: Inter-Column Layer Maps (`_interarea_W` / `layer_to_layer_map`)
- **Context:** `_interarea_W` (`jaxfne/_construct_connectivity.py:41-106`, called at `jaxfne/_construct_population.py:812`) calls the same `_interarea_layer_set` function (`:81-82`). Default pairs use `"L2/3"` → `"L4"` (`:68`), and `builders.py:327` passes `{"L2/3": "core"}`.
1. **(Recommended) Govern `_interarea_W` by the same area-local Option 1 rule** (resolve `src_layer` against labels present in `src_area` and `dst_layer` against `dst_area`). Keeps default `"L2/3"` → `"L4"` and `{"L2/3": "core"}` identical on both split and merged columns while making explicit `layer_to_layer_map={"L2": ...}` exact on split columns, leaving one layer-resolution rule across `jaxfne`.
2. **Restrict Option 1 to `.connections()` selectors** and leave `_interarea_W` on legacy `_interarea_layer_set`.

### Decision 3 — Scope Question 2: What Counts as an "Area" on the Ensemble `connect()` Path
- **Context:** `connect()` (`jaxfne/_construct_connectivity.py:783-848`) compiles `edges` via `_compile_connection_rules` (`sign_only`) using pre-namespace `orig_area` and `model_labels`, while `merged_rows` stores `area = prefix + a_orig` and `row["model"] = k` (`:811-812`). Two member models can share an `orig_area` name (e.g., `namespace=("A", "B")` or `strict=False`), and a cross-model rule may omit `"model"`.
1. **(Recommended) Key areas by `(model_idx, orig_area)` on the ensemble path** (matching the probe's `sign_only` convention `f"model{int(m)}:{a}"`, `layer_probe_plugin.py:125-126`; equivalent to `(row["model"], orig_area)` if `mechanism_aware` ever handles ensembles). Keeps each member model's column independent so a split-layer `V1` in model 0 and a merged-layer `V1` in model 1 never cross-contaminate.
2. **Key areas by bare `orig_area`** (merging same-named areas across member models during layer resolution).
