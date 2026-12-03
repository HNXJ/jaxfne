# jaxfne closed issues, batch of 2026-12-02 (0.5.11)

Moved verbatim from the open log (`artifacts/assurance/issue_log/ISSUE_LOG.md`) after its resolution line.
Earlier closed entries: `issues_closed_2026-12-01.md`, `../issues_closed_2026-10-26.md` to `../issues_closed_2026-11-30.md`, and
`../../issues_closed.md`, `../../issues_closed_2026-10-20.md` and `../../issues_closed_2026-10-25.md`, pinned write-once.

### P-079

- Date: 2026-12-01. Type: BUG (contract divergence). Area: selector matching of `Configuration.connections` on
  the two rule compilers: sign-only `_connection_selector_mask` (`jaxfne/_construct_connectivity.py:115-147`) and
  mechanism-aware `_select_indices` (`jaxfne/connectivity.py:417-466`). Severity: medium (a rule can compile to
  every cell on one compiler and to no cell on the other; which compiler runs depends on whether every rule
  names a declared mechanism). Found by the plan review of 2026-12-01, reproduced here.
- Observation (probe on the `tests/test_connections_compiler.py` two-area fixture, source V1 E, probability 1,
  CPU, jax 0.10.2; sign-only | mechanism-aware):
  - unknown key `{"bogus": 1}`: compiled, 9751 edges (the key is ignored) | `compiled_no_matching_edges`, 0;
  - merged layer `{"area": "V2", "layers": ["L2/3"]}`: 2205 edges | 0 (split `["L2", "L3"]`: 2205 | 2205);
  - list under a singular key `{"cell_type": ["E", "PV"]}`: 6223 edges | 0;
  - singular with plural `{"layer": "L4", "layers": ["L5"]}`: 1957 edges (`layers` wins silently) | ValueError.
- Expected: one contract on both compilers. The sign-only handling of an unknown key also contradicts the fact
  "declared fields a route would ignore are refused at construct".
- Ruled 2026-12-01 (open stack O-0511): an unknown selector key is refused on both compilers, with consistent
  fail-fast semantics and valid behaviour preserved.
- Part 1 done 2026-12-01: `_connection_selector_mask` and `_select_indices` refuse an unknown key (the
  mechanism-aware one checks the key against the fields of the neuron rows) and a key given in both forms,
  naming the rule and the side. Tests in `tests/test_connections_compiler.py`: 16 refusal cases over both
  compilers and both sides (12 failed on the code before), and 7 valid forms that realize the same edge count
  on both. The 62 test files that build connection rules: 1693 passed, 0 failed.
- Ruled 2026-12-01 (reply in the session, taken as Hamm's): tolerate the forms on both compilers where they are
  unambiguous and give identical selector semantics; "if any form changes selection semantics rather than
  merely syntax, escalate that specific form"; add parameterized cross-compiler parity tests.
- Part 2 done 2026-12-01 for the three syntax forms: a list under a singular key (the mechanism-aware compiler
  matched no cell), `ids` (the sign-only compiler now reads it; neuron id = row index), and a `None` value as
  absent (the sign-only compiler dropped `layer` beside `layers=None`). Tests in
  `tests/test_connections_compiler.py`: each form against its canonical selector, the same V1 to V2 edge set on
  both compilers (5 of the 7 parity cases failed before); malformed `ids` refused on both.
- Open, escalated: layer names. This form changes which cells are selected, not syntax. Probe (same fixture,
  49 V1 E sources; V2 has L2 25, L3 20, L4 10 cells; sign-only | mechanism-aware): `layers: ["L2"]` 2205 | 1225
  edges; `["L3"]` 2205 | 980; `["L2/3"]` or `["L23"]` 2205 | 0; `["L2", "L3"]` 2205 | 2205; `["L4"]` 490 | 490.
  The sign-only compiler maps any superficial name to every superficial layer (`_interarea_layer_set`,
  `_construct_connectivity.py:29-38`), so `L2` also selects L3 cells; the mechanism-aware one matches a name
  exactly. Options: (1) recommended: an alias only where the exact label is absent: a merged name selects the
  split layers of a column that has no merged label, and a split name selects a merged layer only where the
  column has no split label; a label that exists is matched exactly. It changes the sign-only result for `L2`
  or `L3` on split columns (today all superficial cells) and the mechanism-aware result for a merged name
  (today none). (2) the sign-only rule on both: changes mechanism-aware results for `L2` and `L3`. (3) exact
  names on both: breaks the documented merged-name tolerance. Any option changes realized edges for some
  existing configuration. Pinned as a strict expected failure in the test file until ruled. Closes when Hamm
  picks and the parity test passes.
- Layer names, state at the seal of 2026-12-01: recommended Option 1 refined by Hamm's reply to resolve area
  by area (after the selector's other keys, each anatomical area on its own: a label that exists there selects
  only itself; an absent superficial name falls back to the superficial labels present there; any other
  absent name selects nothing). Table given in the reply (labels in the area, selector, match): L2 L3, L2, L2;
  L2 L3, L2/3, L2 and L3; L2/3, L2, L2/3; L2/3, L3, L2/3; L2 L3 L2/3, L2, L2; L2 L3 L2/3, L2/3, L2/3. Not
  authorized: the reply asks for an owner-decision packet first. Read-only probe tooling:
  `p079_layer_probe/` beside this file; its rule reproduces the table and a mixed-area case
  (`layer_rule_selftest.py`). Measured, observe mode, the whole `tests/` tree at 026247e7 (8731 passed, 53
  skipped, 4 xfailed): 18,289 selector calls, 14,206 with a layer key, 1,740 with a superficial name in 25
  test files; the selected cells differ in 4 calls, all the pinned test cases (mechanism-aware `L2/3` and
  `L23`: 45 cells added in V2 each; sign-only `L2`: 20 removed, `L3`: 25 removed). Apply mode on
  `tests/test_connections_compiler.py`: the four pinned cases agree across the compilers, the other 49 pass.
  Not measured: the paper lanes (run stopped at the seal), realized edges (pass 2), configurations no test
  compiles. Not covered by the contract: inter-column layer maps (`_interarea_W`), which use the same alias
  function.
- Owner-decision packet complete (2026-12-01, baseline `61d2c424`, `jaxfne/` and `tests/` untouched; **still awaiting authorization, no selector code changed**): `artifacts/assurance/issue_log/p079_layer_probe/O_LAYERS_DECISION_PACKET_2026-12-01.md`.
  - All 9 pytest paper lanes (`observe` at `61d2c424`, `rc=0` on all 9): `538 passed, 14 skipped, 0 failed`; `3,030` calls, `2,274` with layer key, `528` superficial (`mejias2016`: 74; `potjans2014`: 454, both `mechanism_aware` querying exact `"L23"`), `0` diffs, `0` probe errors.
  - Pass 2 realized-edge diff (`observe+capture` vs `apply+capture` at `61d2c424`) across all 25 superficial-using test files (`observe`: `522 passed, 4 xfailed`; `apply`: `522 passed, 4 [XPASS(strict)]`; `339` paired captures + serial `test_protocol_e_e4_implementation.py` `8` paired captures) plus `mejias2016` (`7` paired) and `potjans2014` (`21` paired): realized edge deltas occur **only in the 4 pinned cases** (`tests/test_connections_compiler.py`: `[L2/3]` & `[L23]` `mechanism_aware` 19,800 → 22,005, +2,205; `[L2]` `sign_only` 22,005 → 21,025, -980; `[L3]` `sign_only` 22,005 → 20,780, -1,225; cross-compiler parity `equal=True` in `apply` mode for all 4). Zero edge deltas in `mejias2016` and `potjans2014`; `16` uncaptured superficial test IDs (`construct_neuronal_tensor` / direct `compile_connection_rules`) all had `differs=0` in both modes.
  - Packet includes static out-of-coverage inventory and ranked options for the main rule plus both scope questions (`_interarea_W` / `layer_to_layer_map` and `(model_idx, orig_area)` on ensemble `connect()`).
- Ruled and resolved 2026-12-01 (Hamm approved `1a, 2a, 3a`; block `B-2026-12-01-9`): one shared area-local resolution primitive (`_resolve_area_layer_names` / `_filter_positions_by_area_layers` in `jaxfne/connectivity.py`) now governs `_select_indices`, `_connection_selector_mask` (keyed by `(model_idx, orig_area)` in ensembles), and `_interarea_W` (independent source/destination resolution). Red-first tests (`14` failed on prior code) now pass (`293 passed` across 17 connection/ensemble/interarea/Protocol E test files; 4 xfails converted to regression tests; 3 targeted mutants killed; extended probe `569` calls, `0` diffs, `0` errors); `docs/guides/grammar/configuration_grammar.md`, `jaxfne/_config.py`, and `artifacts/changelog.d/selector_layer_resolution.changed.md` updated.
- Resolved 2026-12-01 (`task-reviewfu` (s)): both compilers now share `_parse_selector_ids` (`jaxfne/connectivity.py`), refusing strings/bytes, non-iterables, bools, and floats such as `[100.7]` (red-first `tests/test_connections_compiler.py::test_malformed_ids_are_refused`). Not probed, read in the code: the mechanism-aware compiler accepts any field of the neuron rows as a key (`x`, `neuron_id`), the sign-only one refuses them.

### P-076

- Resolved 2026-12-01 (`task-p076parity`): added `tests/test_hdp_zero_rule_public_identity.py::test_return_state_parity_bounded_on_edge_list` pinning `spikes` bitwise and `V_m` within `rtol=1e-6` / `<= 2` ULPs; passes on both `jax 0.10.2` (py314, measured `0` ULPs) and `jax 0.11.2` (py315, measured `1` ULP, `max_rel=1.11e-7`).

- Date: 2026-11-28. Type: FRICTION. Area: `simulate(..., return_state=True)` (`jaxfne/_model_simulate.py`, the
  continuation path) on jax/jaxlib 0.11.2, CPU, float32. Severity: low (1 ulp; output-only parity is not bitwise).
- Observation: on the `_small_model` fixture of `tests/test_hdp_zero_rule_public_identity.py` (n 40, 20 ms, dt 0.5,
  seed 0, `recurrent_backend="edge_list"`), `return_state=True` moves 1 of 1600 V_m values by 1 ulp (-68.7956314 vs
  -68.7956390) against the same run without it; 0 differ on jax 0.10.2. Hosted 3.15 leg of release_ci 46220025840;
  reproduced in `~/.venvs/py315`. Cause inferred: `return_state` opts into the continuation path, another compiled
  graph, and XLA 0.11 reassociates it.
- Applied: the backend-selection test now compares two `return_state=True` runs (b0d762a4).
- Possible change: a bounded parity test (`return_state` vs none, rtol about 1e-6) if parity is a public promise.

### P-047

- 2026-11-23 (Hamm): kept as designed, moved to 0.5.11. Closes when: the selector docs state that `"all"` is
  not a wildcard and `test_connections_no_match_marked_compiled_no_edges` still passes.
- Resolved 2026-12-01: `docs/guides/grammar/configuration_grammar.md` ("Selectors") states it;
  `test_connections_all_is_a_name_not_a_wildcard` pins `{"cell_type": "all"}` to zero edges and `{}` to every
  cell on both rule compilers (d318b1de, 4de5255f). Moves with the next closed batch.

- Date: 2026-10-26. Type: FRICTION. Area: `Configuration.connections` selectors. Severity: low.
- A rule with `target={"cell_type": "all"}` compiles 0 edges on both compilers (`{}` selects every
  cell). It is recorded, not silent: the rule's status reads `compiled_no_matching_edges`, a design
  pinned by `test_connections_no_match_marked_compiled_no_edges`. A refusal would reverse it and break
  that test (9C-E1 core packet, 2026-10-27); left as is. An `"all"` value is not a wildcard.
