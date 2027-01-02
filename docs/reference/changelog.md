# Changelog

All notable changes are documented here in [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format.

Scope note: entries are preserved verbatim as history. Early entries reference
internal governance documents (for example `AGENTS.md` review rules) that live
in maintainer-facing areas outside this public documentation tree; they record
the rules those releases were held to and are historical context for readers.

## [Unreleased]

### Fixed

- Compiled-entry captures (`a1e5e7e4`, merged `4124c298`): snapshotted `_private_copy` state in `simulate_batch` and `simulate_lif_seed_batch`, fixed `disconnected_null` and `H0` handling under `jit=True`, and added concrete `edges_fingerprint` and `params.sign` validation in `event_plan`.
- `jaxfne/streaming.py` (`93607576`, merged `a85fe4f1`): cast spikes to `v.dtype` (`spiked.astype(v.dtype)`).
- Non-supervised `agsdr_optax_transform` guard (`b32b4cad`, `5e844d3e`, `fa379ad8`, `6cab66cd`): rejected non-supervised transforms in `OptimizerSpec` and `_resolve_optax_tx`, including inside `optax.chain` closures and remaining `optax 0.2.9` wrapper combinators.
- Per-call scan/vmap kernel hoisting (`fd98ecbe`, `c5600b17`, `cfa3e108`, `6c753cb1`, `55bdb09a`, `a0afa3fe`, `923f52b1`, `d5e50edc`, `8d8b624a`, `0bc49ed5`): eliminated per-call recompilation in `simulate_adex`, `simulate_adex2comp`, `simulate_hh`, `simulate_adex_hdp_registered`, `simulate_lif_edge`, `simulate_edge_recurrent_izhikevich`, `simulate_eig_izhikevich`, `simulate_adex2comp_hdp_registered`, `simulate_hh_batch`, homeostatic/HDP edge-recurrent Izhikevich kernels, `simulate_receptor_exponential_izhikevich`, and `simulate_dynamic_ei_coupling`.
- Candidate batching (`941c196f`, `10468fc5`, `51a40c2d`, `8b9d1f9e`, `3ac000e3`): validated `uint32` batch seeds, supported zero-delay `edge_list` Izhikevich and record flags, failed `group_rate_targets` batch candidates when mean rate overflows to `inf`, fixed compact-storage `gAMPA` scaling and wired batch record flags, and corrected a stale `gAMPA` comment.
- Compact storage, checkpoint, and LIF/util fixes (`f8b67f00`, `852026f5`, `c5300e39`, `e6ea05db`, `d8dde429`, `cc8aaf8f`): resolved compact `weight_storage`, `tau_storage`, `delay_storage`, and `receptor_index` reads across tuning, auditing, utils, `edge_list` readers, and matrix tune helpers; fixed LIF `synaptic_gain`, `EdgeList` optional dtypes, and non-Izhikevich util checks; preserved compact table dtypes, array `weight_magnitude`, and `params` keys during checkpoint restore.
- Claim-ledger CLI path resolution (`893ec380`, `57ea47d7`): resolved defaults relative to `REPO_ROOT` and relative CLI overrides against the caller's working directory in `scripts/check_claim_ledger_055.py`.
- Numerical and validation hardening (`c847df69`, `07430f78`, `f7bc71d6`, `da7eb39b`, `766db068`, `010e2f25`, `03445a99`, `f47029a6`, `6e6e70e9`, `cdefdeee`, `2b6de8c8`, `e9a76744`, `c8153ad5`, `8d234a5c`, `dd30bbb2`, `37d99d05`, `c7e5b966`, `1cf5f7fc`, `321da835`, `ded3462c`): added domain, dtype, finiteness, and AD-safe tracer guards across `analysis/` (`granger`, `metrics`, `cluster_profile_ci`, `fisher_design`, `spectral`, `field_spectral`), `fields/` (`proxy`, `probes`, `ephaptic`, `head`, `kernel_lfp`, `solvers`), `optim/` (`optax_loops`, `agsdr`, `bounds`, `core`, `gsdr`, `transforms`), `streaming.py`, `objectives.py`, `plasticity.py`, `istdp_vogels2011.py`, `stimulus.py`, `inputs.py`, `emitters_adex.py` (delay-0 tracer guards), `multiscale/pkpd.py`, `hdp_network.py`, `hdp_rule.py`, and `hdp_rules_*` (including finite `w_fb` gradient at zero in the macro bridge rule).
- Validation, tracing, and dtype hardening (`ab9ed7e6^..bf32c558`, 18 commits inclusive): tightened eager and tracer-safe validation, bool/complex/non-finite rejection, overflow checks, and AD/JIT edge-case handling across `connectivity.py` and `intervene.py` (`ab9ed7e6`); `emitters_homeostatic_ei.py`, `solvers.py`, `emitters_rate.py`, and `adex_destexhe.py` (`9619507f`); `emitters_hh.py` (`5b3806d9`); `multiscale/` (`coupling.py`, `mechanisms.py`, `observation.py`, `pkpd.py`: `03b7bb26`, `5f12f8fd`); `io.py`, `runtime.py`, and `compilation_cache.py` (`36dd5adb`); `h3_decodability.py`, `h4_matrix.py`, and `export.py` (`5dc4b86e`); `emitters_adex2comp.py` and `emitters_adex.py` (`6be9ec1b`, `7ed20a9e`); `validation.py` (`73a78c74`); `neuronal_tensor.py` (`c4861fc5`); `_signals.py` and `util.py` (`81c22825`); `emitters_lif.py` (`57867cdc`, `71c97138`); `emitters.py` (`381f53c5`, `47b1c0f6`, including activity RBD `tau`, homeostatic `eta`/bounds, and neuron order); and `tfne.py` (`cd46f83b`, `bf32c558`, preserving member granularity in projection redundancy checks).
- Input validation, guard, visualization, and sync hardening (`19cd4d3d^..d6a1a2c4`, 14 commits inclusive, including refresh commits `45a18236` and `f002d9d0`): tightened `Configuration` validation and key-collision guards (`_config.py`: `19cd4d3d`); hardened `simulate`, batch, candidate-batch, and `simulate_adex_seed_batch` guards while keeping `record_fields=False`/`record_sources=False` valid and removing a redundant host sync in `_simulate_param_dict_candidate_batch_arrays` (`_model_simulate.py`: `2cce446e`, `08083be3`, `a9a810f2`); fixed visualization panel binning, axis labels, finite weight filters, figure cleanup, and Plotly error fallbacks (`vis/visualize.py`: `a676ebb5`); hardened JDNA validation, development, compression, and reporting while preserving integer `in_degree` in `compress_to_jdna` (`jdna/genome.py`: `6ea159f5`, `507c3c0c`); allowed delayed HDP partial `H_final`/`w_final` initializers when `delay_state` is omitted (`emitters.py`: `599bbdda`); tightened `pcl_topology` validation and integer/rounding guards (`pcl_topology.py`: `31749785`, `e484a534`); hardened tuning, gate evaluation `cfg_meta` forwarding, AdEx cell-param/drive guards, and `homeostatic_ei` dropped-declaration/`x_min`/`x_max` checks while keeping `intra_step_rounds` scoped to `adex` (`_model_tune.py`, `_model_evaluate.py`, `_construct_adex.py`, `_construct_core.py`: `0d5d0920`, `d6a1a2c4`). Regenerated `docs/reference/errors.md` (`3,643/146` -> `3,730/146`).
- Validation, numerical, AD, and integrity hardening across 60 `jaxfne/` modules (`610195ce^..baf4be0f`, 65 commits inclusive): tightened scalar, bool, complex, non-finite, overflow, shape, and dtype guards, tracer/AD safety, and manifest/serialization checks across augmentation, anatomy, bridges, connectivity, construction, pipeline, and paradigms (`augment.py`: `610195ce`; `anatomy_chen2023.py`: `5fb227ce`; `bridges.py`: `be17fe1b`; `_construct_connectivity.py`, `_construct_population.py`, `connectivity.py`, `emitters_lif.py`, `emitters.py`, `builders.py`, `_hdp_registrable_kernel.py`: `352854db`, `2748a2cc`, `0d0f7b9c`, `a78a0cbf`, `a85b384c`, `5c8f9367`, `035c6793`; `paradigm.py`, `_pipeline.py`: `d91d3eca`, `0e8ce8b7`, `18ea3a23`); `hdp_rule.py`, `_signals.py`, `inputs.py`, `experimental_hpc/{fractal_jdna,physical_field_solver_v040}.py`, and `jdna/` (`c7e61ff6`, `089568c3`, `5da6482f`, `1231c621`, `26714ec2`, `06a962ed`, `032b0d09`, `041b90e7`); `analysis/` (`99a2b5fb`, `e0091ccd`, `b8a1db6a`, `c56a881c`, `e0f148ad`, `960cec6d`, `fff1d7e4`); `fields/` (`4efe8f45`, `8b3f9ae2`, `f4727887`, `1898ad4e`, `aa10cc5c`, `9468bdc8`, `b31e75ce`, `1319ecb0`, `98aa9160`, `18d2a45b`); `multiscale/` (`485245d9`, `d3d46ba4`, `ffd7206d`, `3b578591`, `a3575fa0`, `6a6b2e33`, `f67df4a0`, `c0d82c7b`, `ed67b9dd`, plus example updates in `propofol_multiscale_flagship.py` and `propofol_three_cell_motif_tutorial.py`); `optim/` and `_model_evaluate.py` (`168ca2d3`, `bea7f898`, `6d5632b0`, `8084ce3a`, `9deb4f0e`, `cc538d68`, `a35c90f6`, `44d3f2ed`, `b4530f04`, `def5d5f3`, `baf4be0f`, propagating empty rate-window errors in matrix inner-loop tuning and refreshing the overflow-safe AGSDR baseline); and `_model.py`, `emitters_hh.py`, `tutorial_utils.py`, `vis/`, `neuronal_tensor.py`, `hdp_rules_pkpd.py`, and sibling scalar/JVP guards (`aecd2387`, `34ac8253`, `fef638cc`, `96bf28a2`, `2c6dccad`, `614232ac`, `f61d56ab`). Regenerated `docs/reference/errors.md` (`3,730/146` -> `4,244/150`).
- Validation, mathematical, visualization, and sweep-fix hardening across 47 `jaxfne/` modules (`c46da6e1^..3caac0e8`, 14 commits inclusive): tightened unit, layout, overflow, and validation guards in `agent.py`, `bridges.py`, NWB export view, `augment.py`, and `geometry.py` (`c46da6e1`), and in `emitters_jansen_rit.py`, `billeh2020.py`, `anatomy_chen2023.py`, and `tasks/` including numpy real-scalar acceptance, bool-leaf rejection, and `Fraction` allocation (`bb74d3b5`, `ba7648d0`); hardened `expm_2x2_step` AD, `FlatNet` pytree, edge-class storage, noise blocks, manifest, readout, and parameter-handle guards (`15564e3e`, `adc28cb7`, `2c774617`); hardened construct families (`_construct_adex2comp.py`, `_construct_hh.py`, `_construct_jansen_rit.py`, `_construct_lif.py`, `emitters_rate.py`) including boolean-leaf rejection in `adex2comp` positions (`2db2077f`, `6ff2eb9d`); fixed mathematical and validation defects in protocol W modules (`w1a_omega_plasticity.py`, `w1b_shadow_plasticity.py`, `w2_parameter_expression.py`, `w3_stability_analysis.py`, `w3a_stability_analysis.py`, `w3b_parameter_domain.py`), including Floquet neutral-multiplier selection and `inf - inf` avoidance (`7b4a7993`, `9de1983d`); hardened `sanity_delta.py`, `sanity_runtime.py`, and `public_surface.py` including `missing_one` status, backup snapshot comparison, and `np.bool_` `dt` guard (`36cc387f`, `15dd5767`); fixed validation, indexing, geometry, and rendering defects in 13 `vis/` modules (`6e1823c4`); and resolved 6 sweep test failures covering validation wording, `P-025` guards, operator inventory, `dynamic_state` order, and `gsdr` import (`3caac0e8`). Regenerated `docs/reference/errors.md` (`4,244/150` -> `4,396/165`).
- Post-sweep guards, LIF normalization, and test/notebook alignment (`c450b86b..0f5ff1e9`, 5 commits after `26b3c945`): hardened scalar/array, overflow, and finiteness guards across `connectivity.py`, `fields/{ephaptic,kernel_lfp,proxy}.py`, `neuronal_tensor.py`, `optim/optax_loops.py`, `tutorial_utils.py`, and `vis/{exporters,spectra,traces}.py`, and aligned `test_poisson_drive_target.py` regex with the `[0, 1]` contract message (`c450b86b`); added `runs/benchmark` and `runs/benchmark/workload_defaults_0520` exemptions in `test_artifacts_tree_degree.py`, hardened `experiment_a/{canonical,metrics,observe,protocol,receipt}.py` and `optim/optax_loops.py` midpoint checks, and raised `test_experiment_a_b3_receipt.py` duration from `120` to `250 ms` (`f0903175`); tightened `experiment_a/{canonical,receipt}.py` UTF-8/bool/non-finite/path checks and `optim/{core,optax_loops}.py` overflow-safe midpoint and span handling (`31f29f63`); normalized `LIFNetworkParams` via `.to_lif_params()` at entry to `simulate_lif_edge` (fixing `R06` in `scripts/replications/papers_circuits.py`) with a bit-identical zero-extra-compile regression test (`821eaf6c`); and updated `test_mcc.py::test_mcc2_vector_h_batch_dispatch_forwards_configuration` for `hdp_initial_H` rejection plus `v0310` tutorial notebook `n_sensors=lfp_data.shape[-1]` (`0f5ff1e9`). Regenerated `docs/reference/errors.md` (`4,396/165` -> `4,407/166`).
- Script, builder, auditor, and replication hardening (`f215a98e`, `cf1ec937`, `95aaba66`, `b4587444`, `a4315a50`, `dd4005ff`, `72008af9`; 7 commits in `63c94f3e..72008af9`): fixed EMM figure handle reuse (`f215a98e`) and double `.png.png` output extension in `jaxfne_v0310_eeg_meg_emm_proxy_bundle.ipynb`, R11 laminar depth units (`0..1000` -> `0.0..1.0` with kernel-mass and nonzero CSD checks), and `flagship_closed_loop` `sigma_eps > 0` finiteness guard (`cf1ec937`: `2` of the `6` `scripts/replications/*.py` modules); and hardened `16` top-level `scripts/*.py` checker/builder/auditor scripts (`95aaba66`, `b4587444`, `a4315a50`, `dd4005ff`, `72008af9`) plus the remaining `4` `scripts/replications/*.py` modules (`95aaba66`: `papers_cellular.py`, `papers_circuits.py`, `rubric.py`, `run_foundational_suite.py`; `22` unique `scripts/**/*.py` total) with strict JSON parsing, symlink and path-traversal checks, `NaN`/bool/duplicate-key rejection, PNG signature checks, non-vacuous DOI validation, PDF `/ID` 2-element hex array checks, and fail-closed figure and `.tex` handling.
- Scoring, release, API snapshot, hygiene, tutorial, and test-gate hardening (`b6f640c0`, `00c044eb`, `97af8944`; 3 commits in `913e38e9..97af8944`, `13` unique `scripts/*.py` files): hardened `_score_common.py` and the `6` `score_*_checks.py` scripts (`b6f640c0`: NaN-propagating `max_err` across `24` call sites, strict JSON loading, symlink-safe atomic writes, finite non-bool tolerance and skip-of-failing checks, `gc_yx >= 0`, `zip(..., strict=True)`, shared-permutation `layer_shuffle_null`, and loader guards), `release_body.py`, `sync_release_metadata.py`, `snapshot_public_api.py`, `report_hygiene_check.py`, and `validate_tutorial_outputs.py` (`00c044eb`), and `run_test_gate.py` (`97af8944`: fail closed on empty lanes, git errors, and bad RC state).
- Parity, telemetry, notebook-export, changelog, G-0 LaTeX, and docs-asset builder hardening (`d753858e`, `4230f3fe`; 2 commits in `100b8fcd..4230f3fe`, `8` unique `scripts/*.py` files): hardened `compare_pytest_junit.py`, `check_junit_parity.py`, `check_environment_parity.py`, `gdss_telemetry.py`, and `export_dashboard_notebook.py` (`d753858e`: strict XML/JSON parsing, full-SHA and duplicate-node/path checks, non-empty finite telemetry samples, symlink guards), and `assemble_changelog.py`, `build_g0_latex.py`, and `build_docs_assets.py` (`4230f3fe`: fragment symlink/date and unfenced-heading checks, strict JSON, path-containment and NUL/traversal guards, LaTeX comment stripping, `\includegraphics` target checks, and etude site-mode verification).
- Evidence-figure, `gate_etude_no_resim.py`, and publication-figure hardening (`33060da2`, `c3e6efe6`; 2 commits in `c6c80786..c3e6efe6`, `20` files changed, `+1,329 / -179`, `16` unique `scripts/**/*.py` files, `4` test files): hardened `11` `scripts/evidence_figures/*.py` modules (`33060da2`, `12` files, `+616 / -103`: `_figure_common.py` and `ed01`–`ed10` with strict JSON parsing, repo-local `jaxfne` checks, path-containment guards, non-empty subprocess output check, strict report JSON typing, and fail-closed manifest/archive checks), and `scripts/gate_etude_no_resim.py` plus `4` `scripts/publication_figures/*.py` modules (`c3e6efe6`, `8` files, `+713 / -76`: `_experiment_a_frozen.py`, `_pub_figure_common.py`, `equivalence_gate.py`, and `figures_1_7_cross_audit.py` with AST alias/git-subprocess/call scanning, strict JSON parsing, atomic byte writes, and fail-closed equivalence and cross-audit guards).
- Evidence-figure (`fig04`–`fig07`), manifest, and publication-figure builder hardening (`897ca7aa`, `893454a8`; 2 commits in `faa31e48..893454a8`, `18` files changed, `+1,008 / -113`, `14` unique `scripts/**/*.py` files, `1` `jaxfne/vis/` module, `3` test files): hardened `scripts/evidence_figures/{fig04_minimal_install_run,fig05_runtime_scaling,fig06_readout_family_panel,fig07_reproducibility_artifacts}.py` and `jaxfne/vis/evidence_manifest.py` (`897ca7aa`, subprocess `timeout=60` and fail-closed manifest/figure checks), plus `10` `scripts/publication_figures/*.py` builders and supplement validators (`893454a8`, `12` files, `+700 / -74`: `_pub_figure_common.py`, `build_g0_latex_figures.py`, `fig01_grammar.py`, `fig02_04_experiment_a.py`, `fig05_protocol_c.py`, `fig06_hwd_evidence.py`, `fig07_e_integration.py`, `fig07_validation.py`, `fig_f2_geometry_containment.py`, and `supplement.py` with `P-025` `RuntimeError` guards, `timeout=60`, strict JSON and path-containment checks, `allow_pickle=False`, NaN-propagating normalization, post-build stale PDF pruning, and atomic manifest writes).
- Release, harness, atlas/protocol, scorer, lab, benchmark, audit, dashboard, and generator script hardening (`5b0338e1`..`c1930be8`; `9` commits in `53f35538..c1930be8`, `67` files changed, `+5,597 / -559`, `55` unique `scripts/**/*.py` files, `1` manifest, `11` test files): hardened `scripts/release/{assert_release_freeze,reconcile_release_target,validate_release_artifacts}.py` (`5b0338e1`: strict JSON, bool exit-code rejection, checked `git`/`gh` return codes, `tomllib` sdist and `email` wheel metadata checks); `scripts/harness/{gate0_git_reality,check_harness_integrity,sync_skills,check_agent_refs,audit_public_private_boundary,audit_81_docs_pages}.py` plus `HARNESS_MANIFEST.json` (`c5fd28be`); `promote_atlas_state.py`, `repo_state_snapshot.py`, `internal/publication/{pec_protocol,cross_figure_audit}.py`, `lane_dashboard/standalone_page.py`, and `publication_figures/polish/_polish_common.py` (`5bbfb30d`: resolved-path frozen checks, `html.escape`, `write_once` refusal, re-wired cross-audit boundary checks); review follow-ups in `run_test_gate.py`, `gate_etude_no_resim.py`, `build_docs_assets.py`, and `compare_pytest_junit.py` (`62c4809d`); `10` scorer/auditor/tutorial/lab/lane/gallery scripts (`2f5cff2d`); `12` benchmark/perf/replication/checkpoint/internal-publication scripts (`39e6a447`, `d45dae36`, with a narrow exact-path/key/`is True` legacy carve-out for `artifacts/protocol_w/w3_stability/w3_stability_receipt.json`); `4` fail-open logic fixes in `generate_tutorial_figures.py`, `generate_operator_inventory.py`, `benchmark_protocol_v1.py`, and `audit_vocabulary.py` (`0fe817ac`); and `10` audit/dashboard/polish/generator/evidence/perf scripts preserving CRLF on `audit_w7_dense_nxn_sites.py` and `perf/w8_benchmark_harness.py` (`c1930be8`, with an exact-field `load_frozen_a1a_receipt()` carve-out for `p2v_a1a_receipt.json:2456`).
- Example smoke coverage, test determinism/timeouts, and script P1 bug fixes (`43f6ad24`, `f85e6a34`, `deff0c71`; `3` commits in `9c34ba9c..deff0c71`, `35` files changed, `+1,415 / -525`, `9` `scripts/`, `25` `tests/`, `1` `examples/`): created `outputs/` with UTF-8 output in `examples/03_jaxley_bridge_smoke.py` and added `tests/test_examples_smoke_coverage.py` covering `ast.parse` on all `27` `examples/*.py` plus fast end-to-end execution (`43f6ad24`); replaced `99` global `np.random.*` calls with local `default_rng` across `9` test files, replaced `19` silent `pytest.skip` checks with assertions in `tests/test_public_docs_hygiene.py` (using `ROOT / ...`) and `tests/test_signals_get_v0329.py`, and added `19` explicit `subprocess.run` `timeout=` arguments across `13` test files (`f85e6a34`); and fixed `run_tutorial_smoke.py` (`\a` regex typo, all-example compile check, atomic report), `generate_meg_eeg_figures.py` (guarded `main()`, scoped `GENERATED_FILES` PNG trim, restored `jax_enable_x64`), `generate_release_gallery.py` (removed silent flat-line `_last_hdp_diag` fallbacks), `perf/w10_allocation_map.py` (boolean `perturb()` inversion, RSS underflow clamp, atomic JSON), `run_delta_notebook_01.py` (observed unfloored vs `regularized_*` separation), plus atomic/escaping hardening in `mkdocs_redirects.py`, `new_lane.py`, `next_steps.py`, and `benchmark_jaxfne.py` (`deff0c71`).
- Tutorial docs accuracy, recursive link smoke, and etude-script reliability fixes (`904130cc`, `4356fee9`; `2` commits in `19f3bb15..4356fee9`, `20` files changed, `+817 / -92`, `6` `docs/`, `12` `scripts/`, `2` `tests/`): fixed `docs/tutorials/extend/05_observe_fields.md` (`spectrolaminar_psd_jax(lfp[None, ...], fs=2000.0)`), `notebook_standard.md` template and legacy filenames, `08_compare_nulls.md` and `index.md` (`2000n` and `LESION_SPEC` note), `07_add_dynamics.md` (`hdp_1000` `AVAILABLE` panel links), and `construct/02_develop_genome.md` (`03_inspect_tensor.md`), and expanded `scripts/run_tutorial_smoke.py` to scan `docs/tutorials/**/*.md` recursively for relative `.md` and image links (`904130cc`); and upgraded `scripts/_eol.py` (`write_bytes` atomic write preserving EOL and file mode), fixed `build_v037_source_column_3d.py` (`record_fields=True`, `signals.field.lfp_proxy` mid-column contact, `signals.sources is not None`), `snt_pipeline.py` (non-zero exit on `FAIL` and `RuntimeError` guards), `hdp_v2_rho_sweep.py` (narrowed numerical error catch), `ed10_release_archive_receipt.py` (fail-closed git helper with `timeout=60`), plus `timeout=60`, `RuntimeError` repo guards, and strict JSON loading across `6` more etude scripts (`4356fee9`).
- Guide and reference snippet fixes, atomic JSON writes, `P-025` `RuntimeError` guards, and `sanity_delta` validation (`7ee43dec`, `45744552`, `82b317b0`, `6281bfb0`; `4` commits in `f1edd9c9..6281bfb0`, `55` files changed, `+1,664 / -206`, `10` `docs/`, `1` `jaxfne/`, `41` `scripts/`, `3` `tests/`): fixed `6` `docs/guides/` snippets and report keys (`probe_operators.md`, `showcases.md`, `model_inspection.md`, `poisson_admissibility.md`, `calibration.md`, `tensor_field_workflows.md`; `7ee43dec`); converted `16` JSON writes across `15` top-level `scripts/*.py` files to atomic `scripts._eol.write_bytes` with `json.dumps(..., allow_nan=False).encode("utf-8")` and converted `36` top-level `site-packages` `assert` guards to null-safe `RuntimeError` guards (`45744552`); replaced `4` input-validation `assert`s in `jaxfne/sanity_delta.py` with `ValueError` (verified under `python -O`), regenerated `docs/reference/errors.md` (`4,407` -> `4,411` raise sites in `166` modules), and fixed `docs/reference/api/core/validation.md` plus `2` line citations (`82b317b0`); and added module-level repo-root insertion in `scripts/snapshot_public_api.py` plus tightened AST/fixed-point `P-025` checks in `tests/test_script_repo_root_guard.py` (`6281bfb0`).
- Post-sweep hardening, figure/script fixes, and GPU continuation parity (`643ce3c3`, `40bfbaf2`, `b5c632a7`, `ad6fe48c`, `17b2d0d0`, `328c419e`, `8c957fa9`; plus PR `#160` `5d79714c` and PR `#164` `7f317e6e`; `20` files changed, `+422 / -62`): restored pre-`168ca2d3` AGSDR midpoint baseline in `tests/test_agsdr_log_scale.py` and rejected symlinked parent anchors in `scripts/check_ci_qualification_reuse.py` (`643ce3c3`); aligned `tests/test_validation_polish_guards.py` with split overflow-safe midpoints (`40bfbaf2`); aligned `scripts/consolidate_hdp_controllability_etude.py` docs and fail-closed guards with local receipts (`b5c632a7`); removed the runtime version header from `scripts/gen_methods_055.py` and regenerated `artifacts/programme/coverage/methods_055.md` (`ad6fe48c`); captioned `heterogeneous_emitters.md` and `multiscale_observation.md` bundle figures from rendered stills (`17b2d0d0`); normalized laminar z depth by `column_height_mm` in `scripts/generate_meg_eeg_figures.py` (`328c419e`); and kept bitwise CPU/spike parity while allowing `rtol=1e-6, atol=1e-6` for 1-ULP `float32` GPU fusion differences in `tests/test_runtime_backend_device_v0340.py` (`8c957fa9`).

### Performance

- Candidate batching in `Model.tune(batch_candidates=True)` (`b632cc95`, `7334a18b`, `03c7c2b9`, `2f5d384a`): fused scalar batch setup/fields and vectorized metric scoring, vectorized `group_rate_targets` scoring, added population-level `batch_candidates=True` for multi-parameter AGSDR tuning, and added `jax.lax.map` candidate batching for `LIFNetworkParams`.
- Shared compiled cache migrations (`1a3a58b3`, `d9ddf0f2`, `163bdcd6`, `595c4e1e`): moved `_simulate_lif` (with LIF dtype/`rounds` lookup guards), `_simulate_adex`, `_simulate_adex2comp`, `_simulate_izhikevich_event`, `_homeo_packed`, `_hdp_packed`, `simulate_batch`, `_run_cached_lax_map`, and candidate batch routes onto `_SHARED_COMPILED_CACHE`.
- Benchmark receipts (runtime defaults unchanged):
  - `scan_unroll` CPU (`float32`/`float64`) and shared `cuda:0` `float32` receipts (`d7fb9c48`, `bb161a3e`; `artifacts/runs/benchmark/scan_unroll_0520/scan_unroll_0520.json`): CPU unrolling regressed cold compile and warmed latency and exposed unreset `Vd_cand` amplification in `jaxfne/emitters_adex2comp.py:505-506`; on shared `cuda:0` `float32`, unrolling regressed cold compile `2.11–8.95x` while speeding up warmed latency (`1.59–2.27x` dense, `1.26–1.48x` sparse edge, `1.28–1.64x` `adex2comp`).
  - Workload-defaults and candidate-batching shared `cuda:0` receipts (`986c949f`, `928e44b4`, `941c196f`, `3ac000e3`, `dbb8494e`, `4d3ecab0`; `artifacts/runs/benchmark/workload_defaults_0520/`): CPU vs GPU crossover at `N=256..512`, `simulate_batch` `14.25x` (`B=16`) / `30.38x` (`B=64`), `(record_v=False, record_sources=False)` trace bytes `-66.7%`; `Model.tune(batch_candidates=True)` steady-state speedups vs serial of `1.64–2.04x` post-hoist (`928e44b4`), `21.28–99.03x` after fusion/vectorization (`941c196f`), `22.04–102.74x` across dense, sparse edge, and windowed `group_rate_targets` (`3ac000e3`), `8.34–12.65x` for multi-parameter AGSDR (`dbb8494e`), and `23.20–42.65x` for `LIFNetworkParams` `jax.lax.map` batching (`4d3ecab0`).

### Internal / Verification

- Added built-in Tsodyks-Markram short-term depression (`std_u_dep`, `std_tau_rec_ms`, `std_x_init`) to `jaxfne/streaming.py` with analytical, 200 s coupled-stream, and `float32`/`float64` stall checks (`93607576`).
- Expanded `release_ci.yml` `static-docs` fail-fast checks and documented bounded `v0.5.21` qualification reuse (`b60dcd05`); added pure-stdlib fail-closed verifier `scripts/check_ci_qualification_reuse.py` and tests (`4c19582b`, `63b39e17`).
- Added CSD-free speed-guard reference and planted-slowdown test (`a8ce8825`, merged `448bfa6f`), pinned CPU device scope in `float32` parity tests (`2c389e0d`, `778f8d93`), removed dead `scan_cache` kwarg and deduplicated receipt hygiene (`6a98ca6a`, `fa379ad8`), refreshed bundled skills documentation (`2bdb287b`, merged `ecc4ac37`; `9a17f05a`), updated the `step_gsdr_transform` docstring in `jaxfne/optim/gsdr.py` to match `_resolve_optimizer`'s raw `optax.GradientTransformation` branch, and regenerated `docs/reference/errors.md` (`b9ba5b14`: `3,154` raise sites in `141` modules).
- Regenerated `docs/reference/errors.md` (`3,389` raise sites in `144` modules, up from `3,154` in `141`), documented `synchrony_bin_ms` and `synchrony_dt_ms` in `docs/reference/api/readout/objectives.md`, and pinned `_device_scope("cpu")` in `tests/test_gsdr_mcdp_options.py::test_defaults_reproduce_old_trajectory_bit_for_bit`.
- Regenerated `docs/reference/errors.md` (`3,643` raise sites in `146` modules, up from `3,389` in `144`) and pinned `runtime=jtfne.RuntimeConfig(jit=False)` plus `_device_scope("cpu")` in `tests/test_balanced_preset_acceptance.py::test_caller_argument_overrides_preset` to match `RuntimeConfiguration(jit=False)` and avoid nondeterministic GPU `edge_list` `float32` `atomicAdd` differences in the bit-equality check.
- Pinned `_device_scope("cpu")` for bit-exact and 2-ULP `edge_list` `float32` parity checks in `tests/test_hdp_dispatch.py` (`486c0826`) and `tests/test_hdp_zero_rule_public_identity.py` (`704935fa`; `2` files changed, `+70 / -45`), leaving remaining tests in those modules unpinned across GPU runs (`34` suites total: `963` passed, `5` skipped, `0` failed on `CudaDevice(id=0)`).
- Consolidated `146` small test files into `31` by topic via PR `#165` (`cb145478`, closing Issue `#161`: `3,224 -> 3,109` files against `budget_files=3118`, `17,393` collected tests preserved), hoisted `52` `ruff` `E402` imports across `6` merged files (`0770fd3f`), pinned `_device_scope("cpu")` inside `tests/test_hdp_zero_rule_public_identity.py::test_auto_rule_free_return_state_runs_edge_list` (`649736f6`), and added `paper/source_to_field/run_paper_benchmarks.py` with smoke tests in `tests/test_benchmark_protocol_v1.py` (`78848982`, Issue `#162`: `files=3110 <= 3118`).

## v0.5.20 (2026-12-30)

### Added

- `enable_compilation_cache` (ADVANCED-tier root attribute): opt-in JAX persistent compilation cache with a folder, a minimum compile time of 0 and a size limit, so later processes reuse compiled programs. Off until called; a new folder is created with mode 0700, and an existing folder owned by another user or writable by group or others is refused. The size limit needs the `filelock` package.
- `FractalGenome.instar_source` and `instar_slow` (experimental, off by default): below a chosen trace of the source, a step of the gated rule (`instar_rate`) is made smaller, so that a stored weight fades slowly when its receiver is driven while the source is silent.
- `RuntimeConfig(edge_delivery="event")` now also runs the plain Izhikevich edge-list route (`recurrent_backend="edge_list"`, exponential synaptic kernel), as it already did on AdEx. A step visits the out-edges of the cells that spiked (a step with more spiking cells than the largest capacity tier runs the all-edges sum, preserving every spike) and the synaptic state is kept once per target neuron and distinct time constant instead of once per edge, so a step costs about (spiking sources) x (max out-degree) instead of the edge count and the state shrinks from one value per edge to one per neuron and time constant. Uneven fan-out, mixed delays and several receptor time constants (at most 16) are handled; the option is off by default, which keeps default results bit-identical. It is refused, naming the route, on the dense backend, the homeostasis and HDP kernels, the `receptor_exponential` kernel, continuation and `simulate_batch`, and with per-edge traces. The spikes are equal to the default in exact arithmetic, but the sums are rounded differently, so a float32 run parts from the default after 200 to 320 steps on the canonical 1,000-neuron column and a float64 run after 760 to 1,040 steps on the two canonical 1,000-neuron columns (rounding differences of about 1e-16 grow with the network's own dynamics; most smaller networks tried showed none within 3,000 steps); compare rates and statistics over long runs, since single spikes can differ. The edge arrays and emitter parameters must be concrete rather than arguments of `jit`, `vmap` or `grad` (a `jit` that closes over them works, aside from `ablation="disconnected_null"`, which is refused there); a delivery plan given to the kernel is refused for traced edges, another `dt_ms` or another dtype. Run metadata `edge_delivery` records the tiers, the maximum out-degree, the number of sources and of time constants.
- `disc_averaged_potential_v` and `disc_averaged_potential_matrix` in `jaxfne.fields`: the extracellular potential of a source disc averaged over a coaxial receiving disc, reciprocal for unequal radii.
- `density_conservation_scale` in `jaxfne.fields`: the current scale per cell when `n_sim` cells stand for `n_bio`, for a declared conserved quantity (total current, coherent or incoherent power, power at a finite coherence, or current per cell).
- `finite_coherence_ephaptic_calibration` in `jaxfne.fields`: scales `planar_ephaptic_coupling_matrix` for the coherence of the sources, or to a target RMS field.
- `gsdr_mcdp_transform` gains three options, all off by default (default results are unchanged): `a_rule` (`"judged"` or `"authors"`: use the walked mixing weight in the step that draws it), `lambda_schedule="authors"` (step factor `t**2 * (1 - exp(-t / lambda_tau))`, `t` the steps since the last best loss) and `reset_inner_state` (a reset also restores the inner optimizer state). `a_rule="authors"`, `lambda_schedule="authors"` and `reset_inner_state` follow the authors' public code.
- `FractalGenome.instar_rate` and `instar_gate` in `jaxfne.experimental_hpc.fractal_jdna` (experimental, off by default): a plasticity rule with a resting weight. A plastic weight changes at a postsynaptic spike that follows another spike of the same cell closely, and is drawn to a value set by how recently its source fired. Genomes that leave the rule off keep their text and their results.
- Live model widgets in the documentation: an Izhikevich neuron, a Jansen-Rit column and a current dipole in a sphere solve the jaxfne kernel equations in the browser.
- `RuntimeConfig.scan_unroll: int = 1`: validated `lax.scan` unroll factor threaded across noise blocks, emitters, simulation, and pipeline call sites (default `1` preserves compiled graphs and numerics).

### Changed

- Restated the `simulate_adex_seed_batch` contract in `jaxfne/_model_simulate.py`: spikes and random draws match serial runs exactly, `V_m` stays within `1e-4 mV` away from spikes, and the spike upstroke time shift stays below `1e-4 ms`.
- The recurrent kernels draw the unit noise of a large run (at least 100 steps and more than 4 million values, steps times cells, counted per segment in a continued run) in blocks of about 50 steps inside the time scan instead of as one `(steps, neurons)` array before it, which lowers the peak memory of long runs on many cells (at 20,000 cells and 4,000 steps, drawing the array took 1.3 GB of temporary memory). An HDP run that records every n-th H/w step keeps the array when n divides the number of steps. The rows are the same function of their step keys, so spikes, voltages and sources are bit-identical to earlier releases. Reverse-mode gradients can differ in their last bits on such runs, because the nested scan changes the order of the backward accumulation (the loss and the forward values are identical; in the float32 cases measured the relative difference of a gradient was at most 4e-5), so a gradient-based tuning run can drift from an earlier one. A longer or shorter drive schedule than the noise chain is refused, as in the plain scan.
- Continuation segments (`simulate(..., return_state=True)` and `continuation=`) and forced-spike segments reuse one compiled function per setting and model structure instead of compiling again for every segment, and the chunks of `simulate_adex_chunks` of one length compile once. Results are bit-identical. A changed weight, drive or setting still reaches the function as a value or as a new key. The shared cache keeps the 32 most recently used segment functions. A setting under `jax.grad`, `jax.vmap` or `jax.jit` (for example `noise_scale`) takes the uncached route, so those transformations work through continuation as before.
- Building a model with a large connectivity is faster. `make_edge_list_from_dense` selects the edges in NumPy when its input is concrete (first call at 1,000 cells: 0.85 s to 0.05 s), and the duplicate-edge check of explicit connections sorts one packed integer key (2 million edges: 1.15 s to 0.05 s). The edge lists, the errors and the simulation results are unchanged, and the traced route of `make_edge_list_from_dense` is as before.
- `import jaxfne` defers loading `scipy.signal`, `scipy.optimize` and `scipy.fft` until the analysis or field function that needs them first runs (about 0.35 s faster in a fresh process on one CPU host, 1.5 s to 1.15 s). The functions return the same values.
- Three Optax tuning loops (`_tune_source_scale_optax`, `_run_optax_clipped_loop`, `_tune_matrix_agsdr_optax`) now run under `@jax.jit` + `jax.lax.scan` with fallback, and `jaxfne/optim/core.py` is split into `transforms.py` and `optax_loops.py` with full re-exports.

### Fixed

- A compiled function kept for reuse (continuation and forced-spike segments, the shared edge-list and dense simulation functions, and the functions a `Model` keeps for the event-delivery, homeostasis, HDP, registered-rule, forced-spike, `lif` and AdEx routes) snapshots the dicts and NumPy arrays you passed in (`hdp_rule_params`, `noise_scale`, `size_scale_by_cell_type`, plasticity masks, record subsets, homeostasis arrays, an `edge_gain` schedule). It keeps its own copy, so editing one of them in place and later calling with the original values, after JAX has dropped its compiled code (`jax.clear_caches()`) or traces again, keeps the original values.
- A `Model` whose first plain `simulate` call ran inside `jax.jit` keeps later plain calls free of `UnexpectedTracerError`. The model keeps the per-cell silence masks it builds from constants, and under a trace those were tracers; they are now built eagerly, so these masks stay concrete on the plain, dense, `receptor_exponential`, homeostasis, HDP, registered-rule and forced-spike routes. With `RuntimeConfig(jit=True)` the failure remains on the homeostasis, HDP and registered-rule routes with `ablation="disconnected_null"`, and on the HDP and registered-rule routes with a given initial `H0`.
- The Izhikevich kernels give the same spikes whichever outputs are recorded. Under `jit`, XLA fused the synaptic current into the voltage update differently when the source proxy was unrecorded (`record_sources=False`), and the one-ulp difference flipped threshold crossings later in a long run. A direct kernel call with recording off now follows the spikes of the recorded run, so it can differ from earlier releases (a 20,000-cell, 4,000-step run recording spikes alone: spike sum 534744 before, 534748 now). Runs with every output recorded, and the `Model` routes, are unchanged. The step also works on every JAX version the package allows: where `jax.lax.optimization_barrier` is absent or lacks a differentiation rule, it is skipped or treated as the identity under differentiation.
- Gradient tuning to `rate_targets` follows the declared `burn_in_ms`, `window_end_ms` and `weights`. The score read them, but the loss of the three gradient routes (scalar parameters, `tune_handles` with `surrogate="soft_rate"`, and the inner loop of matrix tuning) used the whole run and equal weights. With a burn-in the inner loop of matrix tuning simulates up to 50 ms after it, where it stopped at 50 ms before. An empty window raises `ValueError` in the first two routes; the inner loop of matrix tuning counts it in `fallback_counts`. The gradient loss still divides by the target or 1 Hz, whichever is larger; `epsilon` applies to the score. Results are unchanged when none of the three is declared.

## v0.5.19 (2026-12-24)

### Added

- Reference page `reference/api/readout/field_spectral.md` for the functions of `jaxfne.analysis.field_spectral` and `jaxfne.fields.ephaptic`; `cross_to_self_power_ratio` is exported from `jaxfne.analysis`.
- `jaxfne.experimental_hpc.fractal_jdna` (experimental, imported by its full path): a genome of a few numbers that compiles to a tree of modules of AdEx cells. The wiring is computed from a key when it is needed, a plastic weight can be stored in one byte (`plasticity="byte"`), plasticity is pair-based, and the genome text keeps its length as the network grows.
- `FractalGenome.region_levels` (same module, default 0): the top levels of the tree join equal regions, and a region that grows keeps its internal synapses, weights and delays. Synapses between regions change when regions grow.
- Documentation for `jaxfne.multiscale` (drug concentration and effect, coupled systems, cells from ion channels) and for the choice of a neuron model.

### Changed

- The documentation menu is grouped by topic and its sections fold. The pages for solvers, sharding, plasticity and the Jaxley bridges are listed again.
- The `jnwb` extra asks for `jnwb>=0.3.5` on Python 3.12 and later.
- The homeostasis page is corrected: the built-in controller damps firing at any rate, silent cells are lifted by the Jaxley emitter, and `k_gain = 0` is a null control when `eta = 0`. It gives the trace equation of each route.

### Fixed

- HDP on the Izhikevich edge-list route keeps the sign of every weight. It took excitation and inhibition from the receptor index, which is the position of a mechanism in the declared table: with AMPA and NMDA declared, NMDA weights turned negative at the first plastic step, with GABA_A declared first both classes swapped, and negative weights on the first mechanism (inhibitory cells wired through a single AMPA mechanism, for example) turned positive. This applied to the default rule and to registered rules such as `pkpd_modulation`. The class now follows the sign of the weight. Numbers are unchanged where every positive weight has receptor index 0 and every negative weight index 1.
- `simulate_edge_recurrent_izhikevich_homeostatic` with `eta != 0` (`homeostasis_params={"eta": ...}`) stops each weight at zero. Weights were clipped to `[w_min, w_max]` alone, so with the default bounds `[-10, 10]` excitatory weights that the rule lowered could turn inhibitory. Inhibitory weights turned excitatory where the rule raises weights (`eta < 0` in a fresh run, or `eta > 0` with the rate trace below `r_star`) or where `w_min > 0`. Runs in which a weight reached zero give other numbers. Excitatory weights use the part of `[w_min, w_max]` above zero and inhibitory weights the part below, so `w_min > 0` sets all inhibitory weights to 0 and `w_max < 0` all excitatory ones. `w_min > w_max` raises `ValueError` when neither bound is a JAX tracer; `jit`, `grad` and `vmap` over the bounds work as before. With `eta = 0`, the default, nothing changes.
- `cross_to_self_power_ratio` gives the ratio of a weak layer or band beside a strong one in float32; about 1e-19 of the strongest field and below it returned NaN.
- The docstrings of `simulate_adex_seed_batch` and `simulate_lif_seed_batch` promised bit-identical results. They now say what holds: spikes and random draws are exact, and the membrane potential has a declared contract of 1e-4 mV. On AdEx with jax 0.11.2, 11 of 192 seeds exceed that contract just before a spike, with a largest gap of 2.3e-4 mV.

## v0.5.18 (2026-12-22)

### Added

- `zoh_lif_drive_step(drive_rate_mv_per_ms, dt_ms, tau_m_ms)` and `phi_step_avg(dt_ms, tau_ms)` in `jaxfne.emitters_lif` are step helpers for leaky integrate-and-fire (LIF) cells that stay correct at any time step. The first returns the exact voltage increment of a leaky cell under constant drive over one step, `drive * tau * (1 - exp(-dt / tau))`. The second returns `(tau / dt) * (1 - exp(-dt / tau))`, the factor that averages an exponential decay over one step, and stays accurate when `dt_ms / tau_ms` is near zero. Both run under `jax.jit` and can be differentiated.
- `poisson_bg_conductance_step(key, g_prev, rate_hz, dt_ms, weight, tau_ms, *, exact_variance=False)` in `jaxfne.emitters_lif` advances a Poisson background conductance by one step and returns `(g_next, g_step_avg)`, the conductance at the end of the step and its average over the step. Both have the exact mean at any `dt_ms`. By default the variance of `g_next` falls short of the exact value when `dt_ms` is comparable to `tau_ms` or larger: about 7.6 percent too low at `dt_ms == tau_ms`, and more for larger steps. `exact_variance=True` adds the within-step variance and restores it. Pass a fresh `key` at every step.
- `count_outgoing_synaptic_events(spikes, weights, *, tol=0.0, return_overflow=False)` and `count_outgoing_synaptic_events_edgelist(spikes, edge_pre, n_pre=None, *, return_overflow=False)` in `jaxfne.emitters_lif` count the synaptic deliveries that spikes cause: each spike counts once per target cell. The first reads a dense `(n_post, n_pre)` weight matrix and counts the targets with `abs(weight) > tol`. The second reads one presynaptic index per edge and works from the edge list alone. The count is `int32` by default and `int64` with `jax_enable_x64`. A count above `2**31 - 1` raises `OverflowError` when the call is eager and returns `-1` under `jax.jit`, so an overflow shows as `-1`. With `return_overflow=True` the call returns `(count, overflow)`, and `count` is `-1` when `overflow` is true.
- `delay_ring_push_pop(ring, new_spikes, step_idx)` in `jaxfne.emitters_lif` is a fixed-size ring buffer for axonal delays. `ring` has shape `(D, ...)` with `D >= 1` the delay in steps. The call returns `(delayed_spikes, next_ring)`: the slot `step_idx % D` is read, then overwritten with `new_spikes`. It is pure JAX and works under `jax.jit`.
- `simulate_adex(..., return_state=True)` returns a `state` mapping (membrane voltage, adaptation current, refractory counters, conductances, delay and drive rings, step counter and drive key), and `simulate_adex(..., state=state)` continues the run from it. `state` and `return_state` are refused together with `edge_delivery="event"`, `source_feedback`, `spike_replace_*` and `edge_gain_schedule`; `state` is also refused with `V0_mV`, a per-step drive schedule or window, and a state from a network of another size (the docstring lists them all). `state["step"]` must be an integer >= 0 (a traced value passes) and, with an external drive, `state["ext_key"]` a PRNG key or `uint32` array, or `ValueError` is raised.
- `simulate_adex_chunks(model, sim, *, chunk_steps, record_v=False)` in `jaxfne.emitters_adex` runs an adaptive exponential integrate-and-fire (AdEx) `Model` in blocks of `chunk_steps` steps. It is a generator that yields one dict per block with `spikes`, `step_start`, `step_stop` and, with `record_v=True`, `V_mV`. It never holds the voltage of the whole run, so a long run of many cells fits in memory, and the blocks joined together equal what `Model.simulate` returns for the same `Simulation`. The call checks its arguments before it returns the generator. It refuses a `model` of another family, `chunk_steps < 1`, and the options that would make the blocks differ from one run: `Simulation.silence`, `replace`, `edge_gain` and `source_feedback`, `RuntimeConfig(edge_delivery="event")`, `RuntimeConfig(enable_hdp=True)`, and a `poisson_drive` with `rate_schedule_hz` or `t_start_ms` / `t_stop_ms`.
- `simulate_adex(..., checkpoint_every=K)` lowers the memory that reverse-mode gradients of a long run need, by recomputing the steps in blocks of `K`. `K` must divide the number of steps; source feedback and zero-delay edges are refused with it.
- `adex_step(..., integrator="exp")` updates the linear part of the AdEx equations exactly. `adex_step(..., substep_events=True)` resets a spiking cell at the interpolated time its voltage crosses threshold, and applies the adaptation jump there, instead of at the end of the step. The refractory period stays a whole number of steps, so the next spike comes about one step late, up to one and a half. It refuses `0 < Tref_ms < dt_ms` with `ValueError`, because such a cell would stay clamped for the rest of its step. The check compares every cell and takes `dt_ms` as a scalar or an array; a traced `Tref_ms` or `dt_ms` passes unchecked. `return_crossing_dt=True` also returns the crossing offset in ms (`dt_ms` when the voltage stays below threshold). The default stays explicit Euler on the time grid.
- Exact stochastic steps, off by default: `ou_step(..., exact=True)` in `jaxfne.emitters_hh` uses the exact Ornstein-Uhlenbeck transition, and `simulate_rate_edge(..., integrator="exact_ou")` steps the noisy rate equation free of the Euler variance inflation. The defaults stay Euler-Maruyama and Euler.
- `step_compartment_pk(..., integrator="exp")`, or `pk_integrator="exp"` in the parameters of a pharmacokinetic (PK) node, steps the PK model with a matrix exponential that stays stable at large time steps; the default is `"rk4"`. `simulate_coupled_system(..., coupling_order=2)` couples subsystems with symmetric half steps; the default `coupling_order=1` is unchanged.
- `hill_occupancy(c_e, ec50, hill_n=1.0, e_max=1.0, *, grad_mode="exact", c_eps=0.0)` takes two options that decide its derivative at `c_e == 0`. `grad_mode="exact"` (default) uses the exact derivatives; at `c_e == 0` the derivative with respect to `c_e` is `0` for `hill_n > 1`, `e_max / ec50` for `hill_n == 1` and `inf` for `0 < hill_n < 1`. `"regularized"` needs `c_eps > 0` and evaluates a smooth shifted form with `f(0) == 0` and a finite slope at zero. `"surrogate_zero"` is the exact form with the infinite slope at `c_e == 0`, `0 < hill_n < 1` replaced by `0.0`. `c_eps` must be `0.0` for the other two modes. Forward-mode `jax.jvp` through the infinite slope gives `nan`; use `"regularized"` or `"surrogate_zero"` there. The entries of `pd_targets` for `make_pkpd_node` and the `pkpd_modulation` hidden-state dependent plasticity (HDP) rule accept `grad_mode` and `c_eps` too and pass them on.
- `optax_adamw(learning_rate=1e-3, weight_decay=1e-4, ...)` returns an optimizer spec for AdamW. It is exported from `jaxfne`, `Model.tune` accepts the names `"optax_adamw"` and `"adamw"`, and `Configuration.optimizer` accepts `optimizer_family="optax_adamw"`. Like `optax_adam`, it runs when the spec declares `differentiability_status="differentiable"` or `"declared_surrogate"`; any other status gives a blocked result from `Model.tune` that tunes nothing.
- `Model.tune(optimizer=...)` accepts an Optax `GradientTransformation` as the optimizer. It is wrapped in an `optax_custom` spec with `differentiability_status="not_checked"`, so it is blocked in the same way until you declare a status: build `OptimizerSpec(optimizer="optax_custom", optimizer_class="differentiable", differentiability_status="differentiable", surrogate_status="not_applicable", optax_transform=tx)` and pass that. `OptimizerSpec.optax_transform` holds the transform.
- `agsdr_optax_transform(inner_optimizer=None, *, mode="AGSDR-H", ...)` in `jaxfne.optim` returns an Optax `GradientTransformationExtraArgs` for nested AGSDR (Adaptive Genetic Stochastic Delta Rule); its state is an `AGSDRStatsState`. It mixes the gradient with the update `aux_updates` that you pass in `tx.update(updates, state, params, aux_updates=...)`; when you leave `aux_updates` out, `tx.update` applies the plain update of `inner_optimizer`. `inner_optimizer` defaults to `optax.adam(1e-3)`. `Model.tune` leaves out `aux_updates`, so it accepts this transform in `mode="supervised"` alone and refuses the other modes; call `tx.update` yourself for the other modes. In `"supervised"` mode, pass the transform inside the `OptimizerSpec` above so that `Model.tune` runs it.
- `Model.tune` accepts `common_random_numbers` (score the candidates of a generation on the same simulation seed) and `reevaluate_winner` with `reevaluate_seeds` (score the chosen model again on seeds left out of the search; the report then holds `reevaluated_best_score` and `selection_optimism_gap`). All three are off by default and apply to the black-box and AGSDR searches. The gradient-based paths and `steps=0` raise `ValueError` when one is set, and `reevaluate_seeds` needs `reevaluate_winner` and an integer >= 1.
- `jaxfne.analysis.fisher_design` helps you check which parameters a set of protocols can identify before you run it: `whitened_jacobian` returns the noise-scaled Jacobian of a differentiable observable, `fisher_report` returns a `FisherReport` (Fisher matrix, singular values, rank, unidentifiable directions, condition number), and `protocol_gain` compares one protocol with a protocol set.
- A `PseudoGenome` (`jaxfne.jdna`) declares within-area connections with the same fields as between-area ones: `probability`, `delay_ms`, `w_mech`, `sampling` and `in_degree`, plus a per-layer `drive`. `InterConnection` gains the matching `probability` field, which `augment`'s `ThetaC` scales and tensor files round-trip.
- A `PseudoGenome` can declare its `emitter`, `emitter_params` and `mechanism_reversal_mV`, so a genome can describe a network for the conductance (`adex`) route. `construct` then needs a `RuntimeConfiguration` that names the same emitter. Genomes that leave the new fields unset keep their hashes.
- `examples/10_jdna_growth_ladder.py` grows one circuit through the pseudo-genome tools from a single cell to a three-area hierarchy, checking each step against a kernel call or a control.
- `PseudoGenome.weight_reference_n` declares the network size at which `w_mech` values hold, so adding areas to a genome leaves the synapses it already has at their strength. Undeclared, nothing changes.
- `PseudoGenome.connection_streams = "endpoints"` keys each connection's random draws by its two ends and mechanism instead of its place in the rule list, so links between areas keep their pairs and delays when areas are appended or rules reordered (and their weights, with `weight_reference_n`). It sets the new `stream` field of `InterConnection` and `AreaConnection`, which a rule passed to `compile_connection_rules` (`jaxfne.connectivity`) can also carry as a `stream` key (a non-empty string; two rules with one label are refused); `merge_neuronal_tensors` suffixes a label that an earlier input already used. Undeclared, nothing changes.
- `list_bundled_skills()` and `read_bundled_skill(name)` in `jaxfne.public_surface` list and read the consumer skills that now ship inside the wheel (`jaxfne/_skills/`). In a source checkout they read `artifacts/control/skills/` and list the skills that `pyproject.toml` copies into the wheel. An empty name, or one with a path separator or `..`, raises `ValueError`, and an unknown name `FileNotFoundError`. `jaxfne.agent` now also exports these two functions, `capability_catalog` and `discover_capabilities`.
- **Jansen-Rit `Configuration` route:** `Configuration.emitter(family="jansen_rit", jansen_rit_params=..., jansen_rit_drive=...)` builds `n` independent Jansen-Rit columns through `construct` and `Model.simulate`. `V_m` is the EEG-like readout `y1 - y2` (mV, proxy), `spikes` is an all-False placeholder, and `sources` and `field` are `None`. Column 0 equals `simulate_jansen_rit` for the same drive: bit for bit with `jax_enable_x64` on and `RuntimeConfig(dtype="float64")`, and otherwise up to the rounding of `V_m` to the runtime dtype. Spike metrics on this route report `ReadoutResult.status="no_spikes"` or `None` instead of `0`. `jansen_rit_*` arguments are refused for other families, and `construct(geometry=...)` is refused on this route. `Model.tune`, `Model.manifest`, `with_hdp_initial_state`, `with_recurrent_coupling` and `simulate_condition` refuse this route by name, and every `Configuration`, `Simulation` and `RuntimeConfig` field the route leaves unread is refused by name.
- `cross_to_self_power_ratio(phi_contrib, layer_masks, band_masks)` in `jaxfne.analysis.field_spectral` returns a dict: `M` is the ratio `M_L(b)`, per layer and frequency band, of the interference between populations (`P_cross`) to the summed power that each population produces alone (`P_self`). `M` lies between -1 and the number of populations minus 1, and it is NaN where the self power is 0.

### Changed

- Gradient-based tuning to firing-rate targets now counts upward threshold crossings of the membrane voltage instead of the time spent above threshold: a spike counts about once whatever `dt_ms` is, and a trace at constant voltage counts as zero. Voltage noise near the threshold still adds to the estimate, more so at small `dt_ms`. Tuned values and losses differ from earlier versions.
- `pkpd_modulation` (HDP rule) floors its weight scale at the new parameter `min_w_scale` (default `1e-4`); a value of `0` or below raises `ValueError`. Before, strong inhibition (`gain_w * occupancy <= -1`) gave a scale of zero or below. Now the scale saturates at `min_w_scale` times the base weight, so it stays positive. Runs whose scale stayed above `1e-4` are unchanged.
- `simulate_adex_hdp_registered` returns `state["step"]` as a 0-D `jnp.int32` array instead of a Python `int`, so the call traces under `jax.jit`. It accepts that array, a Python `int` or a NumPy integer as `state["step"]` on input. Code that uses the returned step as a dictionary key needs `int(state["step"])`.
- `export_report(..., figures=...)` stops emitting the `DeprecationWarning` of the deprecated `save_figure` for each figure. It writes the same `figures/<name>.png` files as before; a test or script that expected the warning now sees none.
- The `jnwb` extra requires `jnwb>=0.3.4` (it was `>=0.2.19`) on Python 3.12 and later. An older `jnwb` in the same environment conflicts with `pip install "jaxfne[jnwb]"`.
- The recompilation guard counts compiles per Model on the routes that compile per Model. A key compiled twice by one Model still alerts. A key that another Model already compiled with the same shapes and settings gives a `UserWarning`, also where the guard is set to raise. Shared routes and shape alerts stay process-wide.
- With `optax` absent, `Model.tune` and `tune_handles` name that as the reason, in the warning `optax_not_installed_gradient_loop_not_run`. It replaces `differentiable_loop_not_enabled_for_spiking_reset_without_explicit_surrogate_kernel` in that case.

### Fixed

- `hill_occupancy` had wrong derivatives at `c_e == 0`: the derivative with respect to `c_e` was `0` for `hill_n == 1` (it is `e_max / ec50`) and `nan` for `0 < hill_n < 1`. Gradients through a node made by `make_pkpd_node` or through the `pkpd_modulation` rule at zero concentration now follow `grad_mode` (see Added), so they differ from before. The values of `hill_occupancy` are unchanged.
- `Model.tune` on the Optax gradient path (firing-rate targets, and `source_scale` on a metric linear in it) reported the parameter value after the last update next to a loss measured before it, and never scored the final update. `best_parameters` and `best_score` now belong together, each history row lists the value that produced its loss, and the final update is scored. With `jax_enable_x64`, the gradient of a parameter vector keeps its `float64` precision.
- `register_macro_bridge_rule` (`jaxfne.hdp_rules_multiscale`): with `macro_stride > 1`, the first macro update counted the spikes of one step but divided by the duration of a whole stride, so the first micro rate it passed to the macro model was too low by that factor. It now divides by the time that has elapsed.
- `develop` refuses unknown genome keys (`pseudogenome_from_dict` and `validate_genome` do the checking); top-level `provenance` and `*_provenance` notes are still accepted. A misspelled key, or a `z_range` in a layer's `geometry`, used to be dropped, and the circuit was built with the key ignored. A genome file that loaded with such a key now raises `ValueError` that names it. A `probability`, `delay_ms`, `w_mech`, `sampling` or `in_degree` on a within-area rule, or a layer `drive`, was dropped the same way; they now take effect (see Added), so a genome file that carried one builds a different circuit than it did.
- An `inter_connections` entry of a tensor file that carried a `probability` key was loaded with the key dropped. It is now applied, so such a file builds a sparser network than before.
- The pseudogenome development viewer works again (`collect_pseudogenome_development_data` and `render_pseudogenome_development_viewer` in `jaxfne.vis.pseudogenome_viewer`): it read compact edge storage as raw arrays and raised `IndexError` on the bundled `canonical-v1-column-1000n` genome. It also shows every declared rule field and uses the genome's declared emitter; an `adex` or `adex2comp` genome is refused, since those routes lack the edge list the viewer draws.
- `construct` on the `lif` route refuses a `local_inhibition` connection with `resolution="event_scan"` by name when the tensor has neither `simple` nor `complex` cells. It raised a bare `KeyError: 'rounds'`.
- `simulate(model)` runs a model built with a non-zero seed on the `adex`, `adex2comp` and `hh` routes. It handed the construction seed to the run, and the route then refused it as if you had passed it. On these routes that seed, or a declared `connectivity(edge_seed=)`, sets the edges. A Poisson input on `adex` or `adex2comp` carries its own `seed`; `hh` refuses a Poisson input.
- A check of a fixed input gives inside `jax.jit` the answer it gives eagerly. This covers `CanonicalSource`, `make_pkpd_node`, `validate_pk_params`, `simulate_hh` (`ou_sigma`, `ou_tau`), `simulate_lif_edge` (`feed_current`, `feed_arrivals`), `simulate_adex` (`source_feedback`), the `ephaptic_field` rule, `spectrolaminar_bandpower` (`freqs`), `cable_filter_sources` (`tau_s`), `conserved_dipole_sources`, `population_dipole_from_psp`, `meg_sphere_leadfield`, `eeg_sphere_leadfield`, `line_source_lfp`, the trace-layout check of `jaxfne.bridges`, and the functions of `jaxfne.fields.ephaptic` and `jaxfne.analysis.field_spectral`, where a fixed argument may be a Python scalar, a list, a NumPy array or a JAX array. Such a check used to raise a tracer conversion error there (`TracerBoolConversionError` or `ConcretizationTypeError`), or to pass a NaN source in `CanonicalSource`, a time constant of 0, a degenerate dipole, a zero orientation, a NaN sensor position or a NaN in a NumPy `source_feedback` array. Such an input now raises `ValueError` there, and in the body of `jax.lax.scan`, `cond` and `while_loop`. A check that compares two arguments runs when both are fixed. An array computed inside the compiled function is traced, so build an input that needs the check outside it. `validate_pk_params` also accepts a traced `input_scale` or `k_e0_per_s` under `jax.jit`, where it raised such an error; under `jax.grad` and `jax.jvp` it refuses a negative, NaN or infinite value, as before.
- `ephaptic_operator_diagnostics` used the source matrix the wrong way round (`C @ B` instead of `C @ B.T`), so the spectral radius and contraction margin it reported could err in both directions, and it refused a case with different numbers of cells and planes. It now takes `C[N_cells, n_planes]` and `B[n_sources, n_planes]` and raises when the plane counts differ.
- `kirchhoff_planar_source_matrix` judged conservation after a cast to float32, so it refused correct weights such as `[1, -0.6, -0.4]`. It now tests each row relative to `sum |w|` on the values as given, raises for complex weights and for a `tol` that is NaN, infinite or negative, and returns NaN rows for traced input that fails. With a traced `tol`, fixed weights have their shape, dtype and finiteness checked, and a row that fails the conservation test becomes NaN.
- `planar_ephaptic_coupling_matrix` accepted an out-of-range or non-integer `obs_index`, truncated gains for an integer `field_op`, and took any `alpha` shape. It now refuses such an `obs_index` or `alpha`, a negative `gL_nS` and a non-finite `local_mask`, and computes the gains in floating point for an integer `field_op`. When traced, an index out of range or a negative `gL_nS` gives a NaN row, and a non-finite `local_mask` entry carries through to its own entry of the result. `obs_index` may have any integer dtype.
- `disc_on_axis_potential_v`, `slab_mean_axial_field_mv_per_mm`, `disc_potential_matrix` and `planar_ephaptic_field_operator` compute in at least float32: float16 input gave NaN or 0 and now gives the correct value as float32. The potential keeps its precision far from the disc.
- `decompose_population_pair_cross_spectra` and `endogenous_cross_covariance_metrics` gave coherences and cosines that depended on the units of the sources. Two of the closure errors of `jaxfne.analysis.field_spectral` passed for any input, and the four-component one missed an error in the split into within and cross parts. These are fixed. Integer input is promoted to floating point, `spectral_field_observation` also returns `psd_violation_rel`, `cross_power_frac` is `-inf` when the cells cancel completely (`P_sum = 0` with `P_auto > 0`), and `classify_pair_cancellation` refuses NaN and reports `"transfer_dispersion"` when the pair term is negative and the coherent part is zero or positive.
- The `ephaptic_field` rule refuses a kernel built for another number of positions than the model has neurons, on the `adex`, `adex2comp`, `izhikevich` and `lif` routes; before, it ran to the end, with wrong voltages when its ids stood for other neurons. `ephaptic_kernel` now also returns that number as `n`, and a kernel for a block of a larger model needs `n` set to the neuron count of the model. A traced `n` passes unchecked. A kernel you build by hand may leave `n` out; its ids are then checked against the neuron count. A hash you take over the rule parameters changes with the new key, and so does the `config_hash` a run records when the parameters are declared on the `Configuration`; with parameters passed through `Simulation(runtime=...)` it stays the same.
- `ephaptic_rule_params` refuses ids that are negative or of a non-integer type, arrays of unequal length (one scalar `weight` serves every pair), complex or non-finite weights, and an `alpha` or `v_rest` that is NaN, infinite or of a non-numeric type. In a parameter dict written by hand, `alpha` may be per neuron and `v_rest` per pair, and the rule checks that both, and the weights, are real and finite. A traced value, or a list that holds one, is checked for type and shape alone.
- `simulate_adex(source_feedback=...)` refuses complex `R`, `C` and `q_replay`, whose imaginary part was dropped, and a `lag_steps` other than 1 when `R` is given alone, where the lag changes nothing. The docstring and the emitters page state the equations, units, sign and lag, and when replaying a recorded `q` reproduces the closed-loop run.
- `memory_report` describes models with an Izhikevich emitter. For the other emitters it raises a `ValueError` that names the emitter; it raised `AttributeError`.

## v0.5.17 (2026-12-16)

### Added & Fixed

- **Base-vs-`[viz]` capability discovery & warning hygiene:** Preserved optional `[viz]` dependencies while keeping `capability_catalog()` / `capability_catalog_diagnostics()` stable across `base` (`399/406` available, `7` `[viz]` entries marked `available=False`) and `[viz]` (`406/406` available) installations; added dual-profile isolated-wheel qualification (`tests/verify_wheel_consumer_workflows.py --install-profile {base,viz}`). Preserved scientific warnings in `scripts/export_dashboard_notebook.py` while sanitizing machine-local paths.
- **Mazzoni (2015) LIF ZOH tonic-drive fix & diagnostic example:** Distinguished continuous drive rates (`mV/ms`) from per-step increments in `mazzoni2015_api.py` (`zoh_lif_drive_mV` + hard `t_ref_ms=2.0/1.0` ms), stabilizing held-out firing-rate variation across timesteps (`1.0064x` on seed `20`, down from `5.79x`), and added `examples/09_lif_timestep_drive_diagnostic.py`.
- **Scoped P3 v2 held-out evaluations (`seeds 20–24`, now consumed):**
  - `mejias2016`: `local-two-area PASS` (`5/5` seeds, `VAR(12)` companion spectral radius `< 1.0`, `mean_dai_gamma=+0.3565`, `mean_dai_alpha=-0.4712`, `mean_mdai=+0.4139`); 30-area FLN/SLN remains `BLOCKED`.
  - `mazzoni2015`: `surrogate-cable PASS` (`5/5` seeds, `S-GT1a R^2=0.9822`, `S-GT1b R^2=0.8088`, `M-GT1 R^2=0.9819`, monotonic matched-grid `dt` convergence); Dryad `dryad.j5r51` physical reference remains `BLOCKED`.
  - `lee2025`: `Track1+Track2 PASS` (ReLU KKT/stability/trajectory `disagreements=0` with continuous & delay-unstable negative controls caught; Stage-1 `CoCoPC` Hebbian PC `5/5` on frozen unseen `X_test`, `mean_hebbian=0.02618` vs `null=0.03432` and strict cross-class derangement `shuffled=0.03599`); full MNIST & exact Fig. 7 `173/512` amplitudes remain `DEFERRED`.

## v0.5.16 (2026-12-15)

### Added

- **Field spectral, ephaptic, and replication P6 qualifications:** Integrated `jaxfne.analysis.field_spectral` and `jaxfne.fields.ephaptic`, qualified `liang2015_pknmm`, `soplata2017`, `wacongne2012`, `brunel2000`, `jansenrit1995`, `vogels2011`, `potjans2014`, `destexhe2009`, and `gsdr2026` through the public API (`P6`, preserving all failed/partial scientific criteria), exported 6 per-paper interactive notebooks to the replication dashboard, and drafted `mejias2016/prereg/P3_v2_draft.md`.
- **Capability discovery & observation consistency:** Added runtime `capability_catalog()` / `discover_capabilities()` (`jaxfne.public_surface`) filtering out internal/deprecated helpers, extended `CalibrationTransform` with optional finite `scale`/`offset`/`quantity_units`, and enforced cross-quantity unit/epistemic honesty in `jaxfne.agent.observe()` (`apply_calibration()`).
- **Skills, docs, and zero branch debt:** Enforced recursive doc-code integrity checks, checkout-free consumer skills, frontend–midend–backend separation across `docs/reference/project/scope_and_status.md` and `docs/start/replications.md`, and Wacongne `alt_idx` (`620564a9`) historical supersession notices.

## v0.5.15 (2026-12-14)

### Added

- **Multiscale, pharmacological, and custom-channel composition:** Added unified `ChannelSpec` registry (`jaxfne.emitter_registry`), drug-agnostic PK/PD modulation (`jaxfne.hdp_rules_pkpd`), bidirectional macro-bridge dispatch (`jaxfne.hdp_rules_multiscale`), `jaxfne.multiscale` composition and observation interfaces (with explicit `laminar_potential_units`, `laminar_field_units`, `laminar_csd_source_units`, and `neural_mass_dipole_proxy` provenance), second-order Strang `exponential_midpoint` integration, `hdp_rule_to_subsystem_node`, and the multiscale propofol–macaque flagship (`examples/propofol_multiscale_flagship.py`).
- **Wacongne (2012) `N_TOTAL=1,320` single-configuration audit:** Added full-scale mechanistic reconstruction and preserved literal negative results (`artifacts/etudes/papers/wacongne2012/`).

### Changed

- **1D Poisson mathematical contract (`experimental_poisson_1d`, `build_poisson_admissibility_report`):** Unified uniform and layered (`sigma_face > 0`) execution onto the exact `O(N)` telescopic-flux path across eager and `jax.jit` modes; enforced finite positive `dx` and `conductivity` on eager calls (`ValueError`) and fail-closed `NaN` under tracing; separated normalized numerical backward error (`numerical_backward_error`) from relative Neumann source-compatibility defect (`source_compatibility_error`, `source_compatible`) with explicit zero-denominator handling and HMAC-signed diagnostics; and made `build_poisson_admissibility_report` fail `source_conservation` closed whenever `source_compatible=False` even if explicit integral arguments are omitted.
- **Manuscript & figure reproducibility (`paper/source_to_field/`):** Bundled reproducible figure inputs in `paper/source_to_field/data/`, added `example_6_continuous_source_to_field()` in `worked_examples.py`, unified source-operator accounting (`s_physical`, `s_dipolar`, `s_proxy`), and harmonized figure/listing correspondence.

## v0.5.14 (2026-12-10)

### Added

- **Two-compartment AdEx (`AdEx2Comp`) canonical integration:** Integrated `simulate_adex2comp`, `simulate_adex2comp_hdp_registered`, explicit/matched compartment constructors, KCL-consistent solved/active/reset axial current accounting (`I_ax_solved_pA`, `I_ax_active_pA`, `I_reset_pA`), and cancellation-free stiff-coupling axial-current evaluation (`411x`–`16,104x` float32-vs-float64 error reduction).
- **Poisson manifest diagnostics & Chen (2023) anatomical presets:** Added backward-compatible `relative_residual_norm` and `compatibility_residual` (`|sum s_i| * dx`) to `experimental_poisson_1d` manifests, plus `CHEN2023_PRESET_HIERARCHIES`, `chen2023_population_spec`, `chen2023_macaque_configuration`, and `jnwb >= 0.2.19` metadata/unit propagation.
- **13-target foundational replication suite & closed-loop identifiability benchmark:** Added `scripts/replications/` (`R01`–`R13`, all passing the 6-category noncompensatory rubric) and `scripts/replications/flagship_closed_loop.py` demonstrating coupled temporal AD, Fisher `(s, sigma)` degeneracy resolution via calibrated perturbation (`cond 198,042 -> 11.96`), `<0.2%` parameter recovery from noisy sparse electrodes, and held-out prediction (`NRMSE = 0.0004`).

### Changed

- **O(N) Poisson, O(NC) Hines, and JAX scan/AD optimizations:** Replaced dense `lstsq` in `experimental_poisson_1d` (`sigma > 0`) with finite-volume telescopic-flux integration (`1.66x`–`39.4x` GPU warm speedup), added `O(NC)` Hines branched-tree elimination for `C >= 5`, hoisted `@jax.jit` scans in `emitters_jansen_rit.py` (`17.6x` GPU warm), vectorized `delay_groups` / `bincount` in `emitters_rate.py` (`1.45x` CPU), added `_scan_hw_strided` decimation, and issued `jax.lax.Precision.HIGHEST` on critical contractions.

### Fixed

- **Numerical conditioning, AD parity & GPU verification:** Fixed `_x_over_expm1` piecewise boundary continuity and AD parity in `emitters_hh.py`, `line_source_lfp` on-axis `L=0` gradients via 6-pt Gauss-Legendre quadrature, `TracerArrayConversionError` fallback in `optim/core.py`, and non-vacuous `column_height_mm=1000.0` CPU/GPU CSD parity in `tests/test_gpu_qualification_g1_g3.py`.

## v0.5.13 (2026-12-05)

### Added

- **Four-class AdEx defaults (`VIP`) & `P-056` matched-control resolution (`A02`, `A03`):** Added reference-grounded `"VIP"` passive and threshold parameters (Pronneke et al. 2015, Table 1, doi:10.1093/cercor/bhv202) to `ADEX_CELL_TYPE_DEFAULTS` while preserving `"E"`, `"PV"`, and `"SOM"` bit-identically (Tahvili, Vinck & di Volo 2026); added optional `target_layers` on AdEx `Simulation(poisson_drive=...)` (with `XSource` round-trip); and executed the 5-seed `N=4,000` Billeh/Hagen `P-056` matched-control study (`R_L5 = 5.399 +- 0.521`, `R_L6 = 3.231 +- 0.214`, cellular `VIP->SOM` `p_holm = 0.0418`, `8-25 Hz` prominence below 99th-percentile shuffle null).
- **Large-`N` construction, memory & Herrera circuit enablers (`B01`, `B02`, `C01`, `C02`):** Vectorized `*_arrays` connectivity samplers and `_delay_steps_from_ms_array`, compacted `static["adex"]` (`int32`/`float32` indices/weights with `float64` `delay_ms` and `x64=True` preserved; `-41.67%` edge bytes, `N=66,552` driven CUDA `3.81 s` at `1,204 MiB` VRAM), and verified 19-pop Herrera scaled-column enablers (`N=6,656`, `353` blocks `z_max = 3.1475`, `14.58x` CUDA speedup, `record_v=False` bitwise spike parity) with full-scale sweep handoff to `jomission`.
- **Full `132`-cell `Regime HI` GPU closure & publication prep (`D03`, `E01`, `E02`):** Completed all `132/132` GPU cells in `Regime HI` (`155 VALID`, `0 INVALID`, `max_rate_diff_vs_D_hz = 0.0`, peak VRAM `6,257.61 MiB`), added `CONTRIBUTING.md`, mapped all `34/34` manuscript claim IDs, and drafted `paper/paper.md` + `paper/paper.bib`.

### Deprecated

- **`jaxfne.pynwb_compat` (`D02`):** `write_nwb()` and `read_nwb()` now emit `DeprecationWarning` (`0.5.13`, scheduled for removal in `0.6.0`), preserving 100% `0.5.x` behavior while guiding migration to `jaxfne.jnwb_view`.

## v0.5.12 (2026-12-04)

### Added

- **Unified ephaptic voltage-rate coupling (`A01`-`A07`):** Standardized `ephaptic_field` across LIF (ZOH `-tau_m * expm1(-dt / tau_m) * b` injection with `tau_m_ms > 0` and `dt_ms > 0` guards), Izhikevich (uniform 1-step post-reset `HDPRuleContext`, `b_init == aux_init`, all 4 closures), and AdEx (`drive_bias` via `I = C_pF * b`, `source_feedback` separation, and `Model.simulate()` 10-item refusal matrix), with `O(dt)` continuous convergence and CPU bitwise disabled parity across all three families. Executed `T-94` R20/R21 preregistered controls (LIF `endog` spike correlation `+0.1689` vs controls `<= +0.0304`; LIF R21 `B_near = 0.925`, `p = 1.95e-8`, vs `C_far = 0.375` and `200`-perm label shuffle `mean = 0.514`, `p95 = 0.675`; Izhikevich subthreshold null logged) and `T-R28` laminar fidelity baselines (`geometry="laminar"`, Jaxley HH field, Brian2 `E = 34.0 / I = 42.0 Hz` vs JaxFNE `E = 32.0 / I = 40.0 Hz`).
- **Bounded GPU qualification (`B01`-`B05`):** Resolved all `15` unexpected `R-RESIDUAL_HF` failures on RTX A4000 (`0` unexpected residual failures across `132` GPU cells in `D`, `26` in `HF`, `3` in `HI`), added recursive Higham componentwise bounds (`tests/test_gpu_qualification_g1_g3.py`) and `n = 30` paired TOST/McNemar `O-GPU (4)` qualification (`JAX_PLATFORMS=cuda,cpu`).
- **GDSS telemetry & candidate batching (`C04`, `G04`):** Added `Model.tune(batch_candidates=...)` vectorized candidate batching (`19.3-26x` speedup at `N = 100` and `1.23-2.99x` at `N = 1000` with `R39` gradient parity) and `scripts/gdss_telemetry.py` matched-SHA receipt validator.
- **Configuration, docs, and skills parity (`E02`-`E04`, `F01`-`F05`, `G01`-`G02`):** Added exhaustive `dataclasses.fields` consumption gates for `Configuration` and `NeuronalTensor`, `RuntimeConfig` conflicting legacy alias refusal (`device_type`/`backend`, `dtype_primary`/`dtype`), `simulate()` `runtime=`/`dtype=`/`duration_ms`/`dt_ms`/`seed` inheritance, standardized `field/value/fix` error diagnostics (`2,644` raise sites), complete API/emitter equation tables, and `T-AI-DOC` positioning.

### Changed

- **Probe & VRAM allocation (`C03`):** Eliminated `_finite_flag` `34.11 GiB` VRAM OOM and reduced `record_v=False, record_sources=False` output size by `66.67%` (`6 MB -> 2 MB`) and CUDA execution+transfer time by `14.77%` (`105.4 ms -> 89.8 ms`) with bit-identical spikes.
- **Deduplication & skills compression (`E01`, `E05`, `G03`, `G05`):** Consolidated shared Optax soft-rate, seed-batch, `delay_steps`, and `is_finite_real_scalar` helpers; added `Fix:` pointer to `solve_volume_conductor_experimental` while preserving `jaxfne/pynwb_compat.py`; compressed `17` `SKILL.md` files (`< 670` lines / `< 28,606` bytes); enabled `--dist worksteal` (`-4.69%` suite wall).

### Fixed

- **Issue log dispositions (`D01`-`D03`):** Fixed `P-055` (`run_tuning.py` group-ID bug, 4-mode regression, `16/16` `test7` core parity -> `FIXED`), added permanent `F1-F4` sparse-STDP discriminator tests (`P-053` -> `CLOSED-NOT_REPRODUCED`), and completed held-out multi-seed surrogate evaluation (`P-052` -> `BOUNDED - HORIZON_LIMITED`, `T <= 500` `p = 0.001953`, `Holm-Bonferroni p_adj = 0.0293 < 0.05`; `T = 1000` negative).
- **Compile-cache & metadata (`C02`, `E02`):** Fixed `(1,16,1000,500)` recompilation guard alert (`N_compile <= 1`) and `runtime_report()` `x64_enabled` reporting.

## v0.5.11 (2026-12-03)

### Added

- Added causal source-current recording and feedback (`record_only`, `closed_loop`, `replay`) to `simulate_adex`, `Simulation(source_feedback=...)`, and `Signals.q` (`jaxfne/emitters_adex.py`, `jaxfne/_signals.py`, `jaxfne/_construct_adex.py`, `jaxfne/_model_simulate.py`), preserving bitwise parity when absent or `record_only`, subtracting self-coupling `D = einsum("nm,mnr->nr", C, R)` in `closed_loop`, keeping `C` dynamic under `jax.jit` (single compile across `C_zero`/`C_nonzero`), converging at first order vs a `0.003125` ms zero-delay reference (`L_inf = 0.056922 -> 0.028928 -> 0.014591` mV at `dt = 0.1 -> 0.05 -> 0.025` ms, ratios `1.9677`, `1.9825`), and refusing non-AdEx families, HDP AdEx, and batch routes.
- Added `to_configuration(..., emitter="adex")` (`adex_decay`, `adex_step_order`, `sampling`) and per-statement rule options (`weight`, `tau_ms`, `reversal_mV`) in `jaxfne/tfne.py`, emitting `Configuration` objects inside `ADEX_CONSUMED`, validating `sampling` (`"bernoulli"`, `"capped_bernoulli"`, `"density"`), checking canonical `reversal_mV` values in `resolve_mechanism`, and blocking rule-level custom kinetics from leaking onto differing per-statement `mech` entries, with bit-exact `destexhe2009` and `caminos` AdEx parity in `tests/test_tfne_replication_lanes.py` (`task-repl-tfne`).

### Changed

- Clarified v0.5.10 HDP compile-cache scope: the nested-seed cache key exclusion covers the LIF HDP closures while Izhikevich HDP closures key through `_homeostasis_params_cache_fingerprint`, ensemble `Simulation.seed` keys compiled closures per member via `_member_base_seed`, and `_call_cache_suffix` omits host flags (`record_sources`, `record_fields`, `recompilation_guard`, `jit`) (`jaxfne/_model_simulate.py`).
- Skipped the per-step `n_net` `segment_sum` inside `simulate_lif_edge` (`jaxfne/emitters_lif.py`) when `not use_cascade`, `eta_rp_mV == 0`, `delta_sra_mV == 0`, and initial `A == 0` (tracer-safe fallback `True`), preserving bit-identical `spikes`/`V_m` across M1 `N = 1000` (`10k` steps) and `N = 10,000` (`1k` steps) while cutting compiled `simulate_lif_edge` kernel runtime on CPU (`float32`) by `25.7%` (`4.199 s -> 3.119 s`) at `N = 1000` and `24.6%` (`17.492 s -> 13.181 s`) at `N = 10,000`.
- Compatibility deprecation text for `Net`, `Config`, `construct_neuronal_tensor`, and `load_neuronal_tensor` (`jaxfne/public_surface.py`, `jaxfne/__init__.py`, `jaxfne/neuronal_tensor.py`, and `public_surface_contract_v0413.json`) now states retained compatibility aliases with unscheduled removal in place of stale `0.4.14` wording.
- Compiled `_make_poisson_drive` (`jaxfne/_signals.py`) via `jax.jit(..., static_argnames=("n_steps", "n_neurons", "counts", "prob"))` (`_poisson_drive_jit` / `_poisson_drive_masked_jit`), allowing XLA to constant-fold JAX's inline `_binomial` inversion-vs-BTRS branch selection and fuse float32 cast, amplitude scaling, and optional column masking; preserves bit-identical output on CPU (`counts=1` and `counts=1000`, masked and unmasked, plus M1 `N = 1000` `seed = 1` `spikes_sha256=ffa977a53d831fb7e5b39c98428960d0d1ec4c507a7d3c00573a37fdaa701ef0`, `vm_sha256=4ea7f48beebbd5a2e6b10e99e8a678abeb1f71194ab78b10c6cc97eaf07cf197`) while cutting `_make_poisson_drive` (`10000 x 1000`, CPU `float32`) by `74.05%` (`3.1949 s -> 0.8291 s`, `counts=1000` unmasked) / `77.63%` (`3.5943 s -> 0.8039 s`, `counts=1000` masked) / `27.71%` (`0.1104 s -> 0.0798 s`, `counts=1` unmasked) / `33.08%` (`0.1139 s -> 0.0762 s`, `counts=1` masked) and M1 `N = 1000` end-to-end median runtime by `46.12%` (`5.5014 s -> 2.9640 s`, `1.86x`); static `(n_steps, n_neurons, counts, prob)` reuses compilation across `seed`/`amplitude` sweeps and specializes (recompiles) when `rate_hz`, `dt_ms`, `counts`, or shape change.
- `.connections()` selectors refuse unrecognized keys on both rule compilers: a `source` or `target` key absent from the population schema (an unknown or misspelled key) raises at `construct`, naming the rule, the side and the valid keys, and so does a key declared in both its singular and its plural form (`layer` with `layers`, `cell_type` with `cell_types`). Before, the sign compiler ignored an unknown key, so the rule reached every cell, and let the plural form win unannounced; the mechanism compiler matched zero cells for an unknown key and compiled zero edges. A `model` key outside a `connect` ensemble is refused on both compilers.
- Both rule compilers now read three selector forms identically: a list under a singular key (`{"cell_type": ["E", "PV"]}` selects what `cell_types` selects; before, the mechanism compiler matched zero cells), an `ids` list of neuron ids, alone or combined with other keys (before, the sign compiler ignored it and reached every cell), and a key set to `None`, which counts as absent (before, the sign compiler dropped `layer` when `layers=None` was also given). Selectors that both compilers already read identically compile the same edges as before.
- Both `.connections()` rule compilers, inter-column `layer_to_layer_map` routing (`_interarea_W`), and `connect()` ensembles now share one area-local layer-resolution contract (O-LAYERS `1a, 2a, 3a`): after applying the other selector keys, each area (or `(model_idx, area)` in an ensemble) resolves requested layer names against the labels present there; a present label selects itself alone, an absent superficial name (`L2`, `L3`, `L2/3`, `L23`) falls back to the superficial labels present in that area, and any other absent name selects nothing.

### Fixed

- A reused `Model` with `jit=True` now keys a registered rule's `hdp_rule_params` whole: two calls differing in a rule parameter named `seed` produce distinct compiled entries. Before, the second call replayed the first call's compiled LIF closure, so its result matched the first parameter. This closes the known gap of the v0.5.10 cache entry.
- A reused `Model` run first with default drive (`drive=None`) and then with a paradigm avoids tripping the recompilation guard: the drive argument is part of the compile-cache key on the dense, edge-list, homeostatic and HDP Izhikevich routes. Before, `recompilation_guard="exception"` raised "compiled 2 times" on the second call and `"warning"` warned; the results were correct.
- A reused `Model` on a `dtype="float64"` run with a `poisson_drive` now keys the drive argument by its shape and dtype: a run with a paradigm (float64 drive) and a run with default drive (float32) are two cache entries. Before, they shared one key, and `recompilation_guard="exception"` raised "compiled 2 times" on the second call.
- Scalar values in the compile-cache keys now carry their type: `1`, `True` and `1.0` are different keys, where before they were equal. A NaN value now equals itself when a cache key is rebuilt, where before a rebuilt key with a NaN never matched.
- Refused positive `t_ref_ms` under `local_inhibition_resolution='event_order'` (`jaxfne/emitters_lif.py`) and refused unconsumed `silence`, `replace`, `edge_gain`, and `ablation` inputs in `simulate_adex_seed_batch` (`jaxfne/_model_simulate.py`), with pinned `key=None` -> `PRNGKey(0)` LIF determinism coverage (`task-reviewfu`).
- Refused unconsumed `RuntimeConfig` fields (`recurrent_backend`, `enable_homeostasis`, `homeostasis_params`, `synaptic_kernel`, `vmap`, `jit=False`, and `hdp_params` when `enable_hdp` is `False`), conflicting `Configuration` `dt_ms`/`duration_ms` metadata (`simulate_adex_seed_batch`), and `Simulation` interventions (`silence`, `replace`, `edge_gain`, `ablation` on `simulate_lif_seed_batch`) via `_refuse_seed_batch_runtime` and `refuse_lif_simulation` in `jaxfne/_model_simulate.py` (`task-adexbatchallow`), preserving `RuntimeConfig(dtype="bfloat16")` and existing `Simulation.seed`/`enable_hdp` error contracts.
- Refused non-integer, boolean, and string `.connections()` selector `ids` across both rule compilers (`jaxfne/connectivity.py`, `jaxfne/_construct_connectivity.py`), preserved 3-element `(lo, hi, "log")` scale tags in optimizer/tuning exports (`jaxfne/optim/core.py`, `jaxfne/optim/handles.py`, `jaxfne/_model_tune.py`), and aligned `sampling="multinomial"` refusal hints across `jaxfne/_config.py` and `jaxfne/neuronal_tensor.py` (`P-079`, `task-reviewfu`).

## v0.5.10 (2026-11-30)

### Added

- Added per-parameter log-scale AGSDR bounds: a bound may be `(lo, hi, "log")` to sweep in `ln(theta)`, with linear `(lo, hi)` unchanged.
- Added `isi_ratio` to `jaxfne.analysis`: last ISI over first ISI of one spike-step sequence (None below 2 ISIs), moved from the Izhikevich 2003 lane, which imports it in place of its copy.
- `jaxfne.billeh2020`: the Billeh et al. (2020) mouse V1 recurrent connectivity of 17 populations (literature probabilities, Gaussian widths, orientation ratios, synapses per connection), transcribed by script from the release's `v1_conn_props.json` (SHA-256 recorded), and `connection_probability(pre, post, r_um)` for the lateral distance rule.
- Registered HDP rule `ephaptic_field` (`jaxfne.hdp_rules_ephaptic`): endogenous ephaptic coupling \(\Phi_i=\alpha\sum_j M_{ij}(v_j-v_{\mathrm{rest}})\) on the Izhikevich and LIF routes, entering the membrane through `drive_bias` at the next step (from post-step voltages on LIF, pre-step voltages on Izhikevich). `ephaptic_kernel` builds a sparse Gaussian kernel \(M\) from positions (cutoff, optional row normalization; coincident positions give zero pairs, and a row whose weights all underflow stays 0); cost scales with kernel pairs instead of \(N^2\). \(\alpha=0\) reproduces the uncoupled run on the same backend (through `simulate()`, the rule-free run with `recurrent_backend="edge_list"`; an engaged rule always runs the edge-list kernel, ISSUE_LOG P-062). Runs that leave the rule off are unchanged.
- `fields.kernel_lfp`: hybrid kernel LFP (Hagen et al. 2016). Vertical passive cable cells (`cable_cell`, and `profile_cell` from depth profiles of membrane area and axial-equivalent diameter, with a per-compartment `area_factor`), area-weighted synapse placement by depth, exact passive cable response and transmembrane currents, line-source potentials averaged over lateral cell distances, per-synapse laminar kernels in mV, and their convolution with network spike counts. Every biophysical value is a required argument; values that fail validation are refused.
- `fields.hagen2016_cells`: the Hagen et al. (2016) hybrid-LFP morphologies reduced to 10 µm depth profiles (SHA-256 of each source file recorded), and `hagen2016_cell(population, target_bounds_um)` placing a population's cell in a column with given layer boundaries.
- The dashboard has a Notebooks tab: each paper replication as one notebook that remakes the paper's figures
  (CAMINOS Cell Reports and PLoS Comput Biol 2026 first), exported by `scripts/export_dashboard_notebook.py`
  with the code shown. Each CAMINOS notebook opens with its network built and run live in jaxfne
  (`Configuration`, `construct`, `Model.simulate`); PLoS Fig 1E reads the P6 jaxfne runs.
- `BackgroundNoise` (Poisson event current: `rate_hz`, `amplitude`, required `seed`, `target`) and the
  `NeuronalTensor` fields `baseline_drive` and `background_noise`, realized on the Izhikevich route and
  recorded as `realized_drive` and `realized_noise` in the metadata and manifest. A caller's
  `Simulation(background_noise=)` or `poisson_drive` replaces the preset's noise; both together,
  continuation, `SpikeTrainInput` and every other emitter family refuse it. New preset
  `canonical-v1-column-1000n-balanced` meets the P-BALANCED bounds on seeds 0-4 (E rate 8.9-9.1 Hz,
  CV_ISI 0.74-0.76, |r_sc| <= 0.08, inhibition x2 shift 0.24-0.26).

### Changed

- Re-recorded the heterogeneous-emitters etude digest (`metrics_post_p048.json`) under the stable-mode `x` bounds of ±10: the HEI `P_Q` centroid moves from 35.467 to 35.702 Hz, `x` stays below 2.2 in magnitude, and rates, F–I and gates are unchanged.
- `experimental_poisson_1d` float32 solves take one iterative-refinement step on the same `lstsq` (P-073). Float32
  outputs change at float32 scale; the residual gate passes at more grids, including uniform-conductivity N=241 (layered
  forward error stays level or falls for N<=201; uniform GPU N=41 forward error rises 6%). Float64 and the layered rank cut above
  N~240 are unchanged. `score.json` Poisson receipt values move accordingly.
- `RuntimeConfig.recurrent_backend` (and `jtfne.runtime()`, `suite2_simulation()`, `default_cortical_column_config()`) now defaults to `"auto"`, which selects the backend the run needs: edge_list under homeostasis, an engaged HDP rule (any `enable_hdp` in `simulate_batch()`), a model whose edges all live in `params["edge_list"]`, the receptor kernel, `connections()` rule edges, finite edge delays and full-state continuation, and on the lif, rate and adex routes; dense otherwise. Any value other than `"auto"`, `"dense"` or `"edge_list"` is rejected by `RuntimeConfig` and wherever a `Configuration` is built (`Configuration(metadata=...)`, `runtime()`, `update_metadata()`, `dataclasses.replace`); a direct in-place write to `cfg.metadata` goes unchecked. Default runs that succeeded before give the same spikes, voltages and state. Runs that refused the old default now run. An explicit `RuntimeConfig(recurrent_backend="dense")` under homeostasis, HDP or a model whose edges all live in `params["edge_list"]`, which used to switch to edge_list unreported, is now refused; an explicit `RuntimeConfig(recurrent_backend="edge_list")` now runs where a model-level `runtime(recurrent_backend="dense")` used to refuse it. The lif, rate and adex routes now record `recurrent_backend: "edge_list"` in their run metadata. The runtime report records the requested `"auto"`, so receipt IDs of default runs change (ISSUE_LOG P-062).
- `build_poisson_admissibility_report` requires `boundary_condition`, `solver_manifest` (the manifest
  `experimental_poisson_1d` returns) and `converged`; the `"dirichlet"` default is gone (P-077). A boundary
  condition other than `"mean_zero_neumann"`, or a boundary condition, gauge or `converged` that disagrees with
  the manifest, raises `ValueError`. `experimental_poisson_1d` manifests carry a receipt signed with a key local
  to the process, binding the producer, configuration and input and output hashes. New gates:
  `solver_convergence` fails a failed solve; `solver_provenance` passes for a manifest signed in the same
  process whose receipt binds `phi_e`; for any other manifest provenance is `UNKNOWN` and the report reads `incomplete`. The
  receipt binds integrity within one process; cross-process authenticity is outside its scope.

### Removed

- `population_rates` takes `counts` as its one positional argument; `dt_ms`, `sizes`, `pops` and `discard_ms` are keywords. The seconds forms `dt` and `discard_s`, deprecated in 0.5.9, are removed and raise TypeError naming `dt_ms`: a positional `0.1` meant as ms used to read as 0.1 s and gave rates 1000x low.

### Fixed

- Fixed `construct()` on the homeostatic_ei route dropping the `x` soft-bound range, so `bound_mode="stable"` clamped `x` at the dataclass default of ±1e6; the canonical range is now from -10 to 10 (the `make_minimal_ei_params` values), settable by `set_emitter(x_min=, x_max=)`, and refused under `bound_mode="minimal"`, where `x` is unbounded. "minimal" output is unchanged.
- Fixed the `in_degree` refusal of the connectivity rules (`jaxfne.connectivity`) to name `sampling="multinomial"` for a non-integer mean in-degree (the `Configuration` and `NeuronalTensor` checks state the integer requirement alone), and the changelog dry run to write UTF-8.
- Fixed `simulate` with `record_fields=True` on the Izhikevich and homeostatic E/I routes, the routes that project the laminar field, to refuse a `NeuronalTensor` area posed `Pose3D(plane="xz")` or `"yz"` with a `ValueError` naming the area; the proxy reads depth from global z, so the field of such an area was computed from its in-plane spread before. `record_fields=False` runs as before; field-free routes (AdEx, HH, LIF, rate) and `"xy"` poses are unchanged.
- Fixed `simulate_adex_seed_batch` and the homeostatic E/I `simulate` route to refuse `enable_hdp=True` with a `ValueError`; before, both ignored the flag unreported.
- Fixed the Izhikevich `simulate` (plain, homeostasis and continuation) and `simulate_batch` routes to refuse `hdp_params` given while `enable_hdp` is False with a `ValueError` naming the keys; before, they ignored them unreported. The unchanged `RuntimeConfig` default parameters are still accepted, as is `noise_scale` on the plain, continuation and batch routes, which consume it with the flag off; the homeostasis routes take `noise_scale` from `homeostasis_params` and refuse it in `hdp_params`.
- Fixed `experimental_poisson_1d` accepting any `boundary` and `gauge` and recording them, inert, in the
  manifest: it always assembles the Neumann system and takes the min-norm (mean-zero) solution, so
  `boundary="dirichlet"` returned the Neumann solution labelled Dirichlet. A `boundary` other than
  `"mean_zero_neumann"` or a `gauge` other than `"mean_zero"` now raises `ValueError` (P-070).
- Fixed two checks weaker than advertised (P-071). `build_poisson_admissibility_report` read `admissible` on a
  conductivity alone, because its validators passed on absent evidence; a gate with absent evidence now reads
  `passed: None`, `evaluated: False`, verdict `NOT_EVALUATED`, and the report reads `incomplete` (a failed gate
  wins: `not_admissible`). The E4 linearity gate G6 tested homogeneity alone; it now requires additivity on Q
  and a seeded independent source and homogeneity at the negative scale -0.75, each within the float32 rounding
  bound, so a positively homogeneous nonlinearity fails it. G6 records `additivity_excess` and
  `homogeneity_excess`.
- Fixed `meg_proxy_probe` accepting and discarding `orientation_convention`: any value other than
  `"declared"` now raises `ValueError` (P-072). Known label, unchanged: `run_observation_suite` records as
  `meg_relative` the EEG leadfield with random sign flips.
- Fixed `sdr_transform`, `gsdr_transform`, `agsdr_transform` and `gsdr_mcdp_transform` drawing one noise sample for every parameter leaf: each leaf now draws from its own split key, as in the GSDR source, so equal-shape leaves get independent noise. Fixed-seed outputs change for multi-leaf parameter trees; a single-array parameter draws as before (tested in float32).
- Fixed `simulate()` and `simulate_batch()` recording `recurrent_backend: "dense"` in the run metadata and manifest when the edge-list kernel ran (homeostasis, HDP, or a model whose edges all live in `params["edge_list"]`); the metadata now records the backend that ran, and the runtime report keeps the requested value. An explicit model-level `recurrent_backend="dense"` is now refused instead of replaced under homeostasis, under an engaged HDP rule in `simulate()`, and under any `enable_hdp=True` in `simulate_batch()` (which always runs the HDP edge kernel). Spikes, voltages and HDP and homeostasis state are unchanged (ISSUE_LOG P-062).
- Fixed `simulate_batch()` running a model with nonzero edge `delay_steps` on the dense backend and dropping the delays; an explicit `recurrent_backend="dense"` is now refused there, as in `simulate()`, and `"auto"` runs edge_list. Batch outputs of such models change (ISSUE_LOG P-063).
- Fixed `simulate_batch()` ignoring `hdp_rule_params` for a registered HDP rule (it ran the rule at its zero-gain defaults, and `ephaptic_field` was refused); the parameters now reach the kernel as in `simulate()`, and so does `plasticity_mask`, which the same call also dropped. Batch outputs of registered rules with parameters or a mask change (ISSUE_LOG P-064).
- Fixed `simulate()` and `simulate_batch()` with `enable_homeostasis=True` running a model whose edges carry nonzero `delay_steps` and dropping the delays; the homeostasis kernel lacks a delay path, so these runs now raise "enable_homeostasis has no finite-delay path". Runs with zero delays are unchanged (ISSUE_LOG P-065).
- Fixed a reused `jit=True` Model replaying its first compiled closure when a later call changed `dt_ms`, the HDP or homeostasis parameters, or (for ensembles) the member base seed: `simulate()`, `simulate_batch()`, and `simulate_lif_seed_batch()` and `simulate_adex_seed_batch()` (in `jaxfne._model_simulate`) now key their compile cache on the `Simulation` and `RuntimeConfig` values with their seeds left out, so for these values the second call equals the same call on a fresh Model. Calls that differ in seed alone, including `poisson_drive["seed"]`, compile once. Known gap, for 0.5.11: a `seed` entry inside a user-registered HDP rule's `hdp_rule_params` is left out of the key as well, so two calls that differ in it alone share one compiled closure; the built-in rules read none.
- Fixed millisecond-to-step conversion dropping a step when `ms / dt_ms` fell just below an integer (float32 `dt_ms=0.1`, or `0.7 / 0.1` in float64): `compute_readout` time windows, `evaluate` burn-in and window end, objective bins, streaming chunks, the `simulate_multi_area_izhikevich` step count from metadata `duration_ms`, the plasticity plot's rate bins and the sanity checks now take an on-grid time's own step and the next step for an off-grid time, so `time_window_ms=(100, 200)` on a float32 0.1 ms grid reads steps 1000-1999 instead of 999-1998.

## v0.5.9 (2026-11-03)

### Added

- The adex route realizes per-type AdEx cell parameters through `cell_params`: one scalar per cell type for the kernel fields (`C_pF`, `gL_nS`, `EL_mV`, `VT_mV`, `Delta_mV`, `Vreset_mV`, `tauw_ms`, `a_nS`, `b_pA`, `Tref_ms`, `Vpeak_mV`). Izhikevich keys stay on the Izhikevich route. Values outside the kernel's physical range (`C_pF`, `gL_nS`, `tauw_ms` above 0; `Tref_ms`, `Delta_mV` at or above 0) are refused; an `EL_mV` above `VT_mV` is a valid tonically firing regime and is realized.
- `Simulation(poisson_drive=[...])` runs on the adex route: one mapping per entry over pairwise disjoint cell-type targets, each entry carrying its mechanism, rate and seed. A list of one matches the mapping bit for bit at nonzero rate (and records the mapping form). Each entry draws under its own seed stream, so one entry's seed leaves every other entry's spikes unchanged. A zero-rate entry in a list draws no counts and silences its targets; the mapping form still refuses `rate_hz <= 0`.
- `Simulation(edge_gain={"pre", "post", "schedule"})` on the adex route scales the `|w|` of every edge from one cell type to another by a per-step schedule at its arrival step (delay-0 edges included); every other emitter family refuses it by name.
- `simulate_adex_hdp_registered` resumes a run from its returned full state (`state=` / `return_state=True`), chaining segments bit-for-bit; the Vogels 2011 plastic leg runs in `--plastic-segment-s` segments and records the per-second E rate course plus the last-1 s raster.
- A `poisson_drive` entry on the adex route takes `rate_schedule_hz`, a per-step rate array in place of `rate_hz` realized through the kernel's schedule path; a constant schedule reproduces the scalar-rate run bit for bit.
- `Simulation(replace=...)` on the adex route swaps the emitted spikes of a `round(fraction * N_type)` per-type subset for independent per-step Poisson draws at each type's `rate_hz` while each cell's state keeps evolving; every other emitter family refuses it by name.
- `Simulation(silence=...)` on the adex route masks the emitted spikes of a `round(fraction * N_type)` per-type subset from an onset step while each cell's state keeps evolving; every other emitter family refuses it by name.
- `AugmentationRecord` gains `k_v`, the spec's seed as plain data, and `jitters`, one `(name, jitter)` pair per jittered field of each realized transform. Provenance now reads the seed and the jitter values from the record itself.
- `tfne.parse` reads a boundary type in the algebra's key form, `x[type=current] : A : y[type=voltage]`, as the same boundary as `x[current] : A : y[voltage]`; `normalize` writes the bare form. Any other key on a boundary (`x[model=hh]`) is refused.
- `cell_params` declares the Izhikevich initial state, `v0` and `u0`, per matched neuron. A declared `v0` is refused while `random_v0` is on, since the random draw would overwrite it.
- Localized connectivity sampling accepts an opt-in `spatial_radius` (mm, finite, `> 0`): with `max_in_degree`, candidate pairs are limited to that Euclidean distance of the post neuron, so a rigid rotation of the population keeps the realized edge set under one seed. Absent the option, the sampler follows the previous path.
- `connections(weight_range=(lo, hi))` draws each edge's magnitude `U[lo, hi)` from the rule's own stream, replacing a scalar weight. It excludes `weight_std` and is refused on the fallback path that infers receptors from weight signs.
- Dashboard data gains a schema (`dashboard/replications.schema.json`); each receipt a paper names carries the sha256 of the bytes git holds at the paper's lane SHA, so a changed lane blob fails `--check`.
- The `event_scan` replay can run a chain of files through an explicit state: `simulate_lif_edge(event_scan_return_state=True)` returns the persisted scan state and `event_scan_state` with an `event_scan_boundary` (an `EventScanBoundary` of `jaxfne.pcl_topology`, the PCL map `pcl_event_scan_boundary()` keeps the weights and resets potentials, thresholds, rates, counters and the STDP and inhibition buffers) starts the next file from it; a spike at a file's rebased time 0 keeps its refractory term.
- The `event_scan` replay takes an optional periodic rate and threshold update (`EventScanDrive(h_update=...)`, `simulate_lif_edge(event_scan_h_update=...)`), so the PCL tuning core engine replays past the measurement interval instead of refusing the file.
- The `event_scan` replay records every spike's time and cell in emission order (`scan_spike_times_us`, `scan_spike_cells` in the metadata).
- The `event_scan` replay takes an optional simple-cell buffer plasticity (`EventScanDrive(w_update=...)`, `simulate_lif_edge(event_scan_w_update=...)`): the PCL reference's simple excitatory update moves the shared simple weights and local-inhibition rows at each simple spike, and the scan returns them in `weights_final`.
- The `event_scan` buffer plasticity covers complex cells: the PCL reference's complex excitatory update (spike-pair STDP over the cell's last two spikes, with its interval-counter reset) moves the shared complex weights and local-inhibition rows, returned in `weights_final`.
- The `event_scan` buffer plasticity covers the simple cells' inhibitory update: with simple mode `"inhibitory"` or `"all"`, the PCL reference's lateral and top-down STDP moves the lateral and top-down weight rows (returned in `weights_final` as `lat_w` and `td_w`); the declaration names `ptiLTP`, `ptiLTD`, `pliLTP`, `pliLTD`, `topdown_norm_factor` and `lateral_norm_factor`.
- `jaxfne.hdp_rule` now exposes `bind_theta_to_plant` (D31) and `apply_registered_rule_update` (D32) as public names; `jaxfne._hdp_adaptive.bind_theta_to_plant` and `jaxfne._hdp_family_kernel.apply_registered_rule_update` stay as aliases bound to the same objects.
- The lif edge-list route runs long grids as bounded-memory segments: `Model.simulate(..., return_state=True)` returns `(Signals, LIFContinuationState)` and `Model.simulate(..., continuation=state)` starts the next segment from it, with global step times and the rule-noise stream continued so a split run reproduces the whole run bit-exactly; each continued Poisson chunk derives its seed from `poisson_chunk_seed(seed, chunk_index)`.
- `in_degree=k` with `sampling="multinomial"` draws `round(k*n_post)` synapses per rule, drawn with replacement, so `k` is the mean in-degree: a finite number > 0, non-integer allowed, on `Configuration.connections`, `AreaConnection` and `InterConnection`. `in_degree` together with `probability` is refused. The compiled connection row records the declared `in_degree` and the realized count `realized_k`. Probability-form multinomial rules draw the same edges as before.
- `pairwise_phase_consistency(phase_groups)` in `jaxfne.analysis` returns the per-neuron pairwise phase consistency (Vinck et al. 2012) and the population mean; a neuron with fewer than two spikes reads NaN and stays out of the mean.
- `Simulation(poisson_drive=[...])` takes a list of drive mappings on the `lif` route, one entry per population over pairwise disjoint `(area, layer, cell_type)` targets; a list of one equals the mapping bit for bit. Every other route refuses the list by name.
- `scripts/perf/precision_profile.py` measures the Izhikevich E/PV circuit per dtype, size, steps and mode in its own process; `scripts/perf/recurrent_grad_check.py` checks the autodiff Jacobian across neurons against finite differences.
- Added public `jaxfne.hdp_rule.QuantityKind` (D28): `B`, `R`, `E`, `T` vocabulary for the relative-quantity grammar.
- `jaxfne.emitters` exposes `rbd_recurrent_gain` (D34) as a public name: the typed coupling map `G_H(H; beta_H) = 1 + beta_H (H - 1)` on the recurrent current, with the neutral family and gain returning 1. The private name stays as an alias bound to the same object, with behavior unchanged.
- The dashboard and the replications page score each paper: a paper may carry a `replica` block listing its result panels (pass 1, partial 0.5, fail 0; panels never run score 0) with the excluded schematics and reasons; the builder validates the block and derives the score, and a paper lacking an inventory shows a dash.
- `Simulation(gaussian_drive={"std_by_cell_type": {...}})` sets each cell's stochastic-current coefficient on the Izhikevich routes (the kernels' `noise_scale` at the 0.5 ms reference step, scaled by `sqrt(0.5/dt)`); the mapping names the model's cell types, and other emitter families refuse the declaration by name, as do runs that also set `noise_scale` in `hdp_params` or `homeostasis_params`.
- `scripts/publication_figures/supplement.py` regenerates Supplements S1, S2 and S5 in one command and returns 1 when an S2 row fails; S2 applies the public calibration transform (`jaxfne.fields.apply_calibration`) at the probe and field boundaries.
- `RuntimeConfig(surrogate=SurrogateConfig(method="sigmoid_beta", beta=...))` carries the gradient across neurons on the dense Izhikevich default-order route: the spike is emitted through `jaxfne.emitters.spike_sigmoid_beta` (hard spike forward, derivative `beta s (1 - s)` with `beta` in 1/mV), so the backward pass runs `Wᵀ`; forward outputs are bit-identical, the reset stays detached, and the surrogate is refused by name on every other route, for every method besides `sigmoid_beta`, and for a `beta` at or below 0 (P-052). Not validated for training: the cross-neuron gradient disagrees in direction with a finite difference (correlation -0.2 to -0.4) and its norm grows with the run length.
- `Model.simulate_batch` realizes `RuntimeConfig(surrogate=SurrogateConfig(method="sigmoid_beta", beta=...))` on the dense Izhikevich default-order route, as `simulate` does: the gradient carries across neurons and the forward spikes stay hard. The HDP, homeostasis and edge_list routes still refuse the surrogate by name.
- `visualize_network_3d(coordinate_unit="relative", display_unit="relative")` shows relative coordinates unscaled, with `relative` axis labels. The two unit arguments must both be `relative` or both physical units.

### Changed

- The `dev` extra installs PyYAML, which the documentation orphan check in the test gate imports.
- The `viz` extra installs Markdown, which the reportlab manuscript build imports.
- `bfloat16` is reserved for storage. Every route integrates its dynamics in float32 and casts its recorded arrays (voltages, sources, field readouts, seed-batch outputs) to bfloat16 once at the end; the time axis is float32. Before, the homeostatic EI and AdEx seed-batch routes integrated in bfloat16, the edge-list Izhikevich route drew its noise in bfloat16, and the LIF route rounded its drive to bfloat16. `RuntimeConfig` gains `compute_dtype` and `jnp_compute_dtype`; `actual_dtype` still reports `bfloat16`.
- `jaxfne.vis.core.binned_population_rate_hz` accepts a `bin_ms` on the positive-multiple-of-`dt_ms` grid (the `jaxfne.analysis.metrics` rule) instead of rounding; off-grid widths are refused. The check accepts the float32 time grid's dt at 1e-6 relative tolerance, so default plots at `dt_ms=0.1` keep working.
- Connection compilation, delay snapping, the multinomial sampler, the sign pass and velocity delays run as NumPy array operations; edges, delays, tables and the random draw sequence are byte-identical (Potjans fingerprint, 4 cases).
- `make_ei_cloud_network` and `coop_omission_oddball_paradigm` default to `seed=0` (was `seed=42`); a call that relied on the default draws a different network or omission pattern.
- Docs stills come in a light and a dark twin: each docs page shows the one matching the reader's colour scheme, and every figure-site panel publishes both `<panel>.png` and `<panel>.dark.png`.
- Re-recorded the `hdp_controllability_reachability`, `multiscale_observation` and `heterogeneous_emitters` etude checkpoints beside the frozen files (`mcc3_10s_post_p048_digest.json`, `metrics_post_p048.json`) after P-048 moved default-route spikes; `scripts/rerun_etude_figures.py` checks the new digests with exact equality.
- `jaxfne.vis.evidence_manifest.evidence_checklist_path` returns `artifacts/programme/paper/publication/evidence_checklist.json`; the publication drafts moved there from `docs/theory/publication/`.
- `jaxfne.vis.evidence_manifest.ensure_evidence_dirs` and `manifest_path_for` write under `artifacts/_temp/` (`figures/evidence` and `outputs/evidence`), and the evidence figure scripts and the evidence checklist follow them, so the generated evidence folders stay out of the repository root.
- The standalone figure-site panels follow the light or dark scheme of the docs page that frames them, instead of a fixed dark template; a panel opened on its own follows the OS scheme. Trace data is unchanged.
- The HDP probe rules `synthetic_presyn_gain` and `eligibility_trace_gain` now apply their spike terms as per-event jumps: `H` gains `k_h` once per presynaptic arrival, and the eligibility and edge-weight spike terms are jumps too. The Izhikevich, LIF and AdEx registered kernels integrate a jump once, with the `dt_ms` factor removed. Their outputs change at every `dt_ms` other than 1; at `dt_ms=1` they agree with the earlier values up to rounding.
- `HDPRuleUpdate` gains optional jump fields `jH`, `j_aux` and `j_theta` (default `None`). A rule leaving the jumps at their `None` default integrates as before. Superposed rules carry jumps through.
- `istdp_vogels2011` accepts `eta = 0`, the neutral setting: every weight update is zero, and the rule then reproduces the HDP-free kernel exactly.
- The `VIP` and `I` Izhikevich presets integrate Izhikevich 2004's class-1 v equation, `0.04 v^2 + 4.1 v + 108 - u + I`, which their `a`/`b`/`c`/`d` (figure1.m panel G) belong to; they previously ran in the standard `5 v + 140` equation. Rheobase falls from 22.56 to 2.25, so an uncoupled `VIP` or `I` cell fires at its default drive 3.0. Every realization with a `VIP` or `I` cell changes; all-standard populations are unchanged. `IzhikevichParams` gains `v_lin` and `v_const` (per cell; `None` is the standard 5 and 140), carried through `connect()` and checkpoints. A checkpoint written before this change restores with the standard equation it was run with.
- The Izhikevich default initial recovery state is `u0 = b * v0` per cell, from the realized `b` (after `cell_params`) and `v0` (after `random_v0`). A declared `u0` still wins. Default-route realizations move, because `random_v0` is on by default.
- Localized connectivity sampling (`max_in_degree` with `spatial_sigma`) anchors its spatial buckets at the pre population's minimum corner and orders candidates by neuron id, so a rigid translation of the population keeps the realized edge set under one seed. Edge sets drawn under a given seed differ from 0.5.8.
- Re-recorded the retune=True MCC-3 condition-B fields beside the post-P-048 digest (`mcc3_10s_post_seedfix_digest.json`, written by `scripts/write_mcc3_seedfix_digest.py`) after 9ade2f8f changed the multi-parameter tune candidate seeds. The retune values held on this clone (same optimum, same condition-B rates and spike count). `scripts/rerun_etude_figures.py` checks the new digest with exact equality; the retune=False figure-site path still reads the post-P-048 frozen-theta section.
- Changed `Model.tune` multi-parameter candidate simulations to use per-candidate seeds from SeedSequence over the optimizer seed and (generation, row), matching the scalar scan and optimizer scheme.
- `population_rates` takes `dt_ms` and `discard_ms` in milliseconds. The seconds forms `dt` and `discard_s` still work for one release and emit a DeprecationWarning; passing both forms of one quantity raises ValueError. Results are unchanged up to float rounding.
- The V1-V4-PFC showcase network is a docs figure built from its quoted code: Still / Interactive tabs on the figure site, and the static `v1_v4_pfc_network3d.html` leaves the tree. Figure-site pages and stills set the title, legend and axis text in the scheme's ink, and `visualize_network_3d` draws VIP cells in violet, which reads on a light and a dark scene.
- `spectrolaminar_psd_jax` `window="hann"` applies the periodic Hann (scipy `hann` with `fftbins=True`, the `welch_*` convention); `window="hann"` results change slightly.
- `run_stdp_stream` consumes `inh_mask`: the outgoing weights of every presynaptic neuron in `inh_mask` stay fixed, also where `exc_mask` flags the same neuron; complementary masks (`make_ei_cloud_network`) give unchanged results.
- Changed `Model.tune` scalar black-box candidate simulation seeds to SeedSequence over (seed, 0, candidate index), matching the optimizer's `_candidate_sim_seed` scheme.

### Fixed

- `fano_factor`, `fleiss_kappa_binary`, `pairwise_cc_binned_disjoint`, `mean_pairwise_spike_correlation` and `burst_index` refuse a bin width off the `dt_ms` step grid, as `wang_buzsaki_kappa` already did. The ValueError names the bin argument and the nearest valid width. They used to round the bin.
- `develop` refuses a layer whose declared cell type with positive fraction realizes zero cells, naming the type; its band lower bound floored to 0 and passed before.
- `develop` refuses a negative `fraction_jitter_sigma` and any development parameter other than `fraction_jitter_sigma` (a misspelled key was recorded as applied); a layer lacking a `fraction_tolerance` band, which takes the exact split, records its counts as derived rather than JDNA-sampled.
- `connectivity_mode="explicit"` on the configuration route starts from an empty graph instead of keeping the default dense coupling beside the declared rules, and the receipt records the realized default count.
- `fleiss_kappa_binary` is the textbook Fleiss (1971) kappa for two categories, with bins as subjects and neurons as raters. Independent neurons give kappa near 0 (the old value on 20 independent Bernoulli trains at p 0.2 was -1.0); identical trains still give 1. NaN now means the whole raster is all active or all silent. Kappa values change.
- `granger_spectral` raises `ValueError` when a series has zero variance (a constant series) or zero residual variance under the VAR fit, instead of returning zero spectra for it.
- `simulate_hh` and `simulate_hh_batch` refuse a string `dt_ms` (such as `"0.1"`) with a `TypeError` that names `dt_ms`. The single-cell entry used to fail later inside JAX with an unnamed error, and the batch entry accepted the string.
- `simulate_hh` runs with `jax_enable_x64` on: its held-update counters stay int32 in the scan carry, as in the multicompartment kernel, where the sum had promoted them to int64 and the scan refused the carry.
- Fixes P-051: `instantaneous` is a named receptor on the Izhikevich `edge_list` route, the tau -> 0 limit. Declare it with `tau_ms=0.0`; it compiles with `weight_range`, and a presynaptic spike acts for a single step.
- JDNA completion refuses what it would otherwise drop: a misspelled geometry key (`zrange`, `distribtion`) defaulted its axis unannounced, and a declared geometry for a leaf lacking realized neurons was ignored. Both now raise `ValueError` naming the key or leaf; valid geometry is unchanged.
- JDNA refuses a realized cell type whose fraction is `None` instead of counting it as absent under a band with a lower bound of 0.
- An explicit `None` geometry bound is treated as absent, so its axis is labelled `JDNA-default` rather than `TFNE-declared`.
- Matrix parameter masks follow the `W[post, pre]` convention: `E_to_I` selects inhibitory targets of excitatory sources, `excitatory_to_all` selects every column whose source is excitatory, and the new `I_to_E` selects excitatory targets of inhibitory sources. `E_to_I` and `excitatory_to_all` read the matrix transposed, so `excitatory_to_all` could select inhibitory weights. Tuned matrices and Suite No. 4 outputs change; the suite tunes `gGABA_w` with `I_to_E`.
- The matrix tune's inner optimizer keeps each masked entry of `W` within its declared scale bounds times its base value, keeping its sign, and leaves unmasked entries at the candidate's value. It clipped every entry to the absolute bounds of `gAMPA_w` (or +-1000), which flipped inhibitory signs. Declared matrix parameters whose scale bounds are disjoint on an entry are refused.
- A declared Izhikevich `noise_scale` is realized wherever it was dropped (P-045): `hdp_params["noise_scale"]` on the dense default update order, on `synaptic_kernel="receptor_exponential"` and in `simulate_batch` (edge, dense, registered HDP); `homeostasis_params["noise_scale"]` in `simulate_batch`; `control_params["noise_scale"]` in `simulate_multi_area_izhikevich` (its docstring claimed a 1.0 default the kernel never read). `Simulation.gaussian_drive` is realized on `receptor_exponential`. A reused `Model` under jit recompiles when `noise_scale` changes; before, the plain routes replayed the kernel compiled for the first value. `simulate_batch` refuses `izhikevich_update_order="net_m"`, which it never ran. An undeclared `noise_scale` keeps the 0.5 default bit for bit.
- Matrix AGSDR tuning derives each inner-step fallback key by nested `fold_in` and each candidate's simulation seed from `SeedSequence([seed, gen, row])`; index packing collided once the population exceeded 10 or inner steps exceeded 100, and run seeds differing by a multiple of the population size shared simulation seeds.
- Optimizer code refuses unconsumed parameters: `sdr_transform` `alpha_min`/`alpha_max`, and `checkpoint_n_steps` on `gsdr_transform`/`agsdr_transform`, at non-default values; unknown `hyperparams` keys in the four `step_*_transform` kernels (`eta` is the parameter read); and `learning_rate` of 0 or less in the Optax tune paths, where a 0 arrived as 0.01.
- The matrix tune with an inner optimizer refuses a placeholder `emitter.W` on the edge-list backend by name, since its refined matrix was reported as `[]`.
- The scalar soft-rate tune starts at 1.0 clipped to its declared bounds, so a run lacking an improving step returns a value within its bounds.
- The `sdr_transform`, `gsdr_transform` and `agsdr_transform` step counter advances on every update, so the noise sequence advances per update, including loss-free updates.
- The gradient tune loops (source scale, scalar soft rate and the handle soft-rate loop) accept a `seed` of 0 or the seed of the simulation they run on, and record that simulation's seed in the summary. A `seed` that differs from the simulation's, as with `simulation=` given, is refused, because the loops take their seed from the simulation.
- `tune_handles` reports REVISE for `ValueError` refusals from the AGSDR loop; any other error propagates.
- `population_rates` raises ValueError for a negative `discard_s` or `discard_ms`; before, it kept the tail of the run.
- Protocol D's drive window refuses a negative or non-finite `onset_ms` and a non-positive `duration_ms`, in the D1 schedule and the D2b drive-off index; a negative onset had indexed the schedule from its end. The frozen D1 window is unchanged.
- Protocol E gate `G3` reports `support_only_on_O_H` as true exactly when every cell whose H deviates from 1 is an owner; the flag was always true and now follows the non-owner check.
- The recompilation guard counts compiles per compile-cache key, so a reused Model that runs at one shape with a different dtype, backend or homeostasis parameter reports one compile for each key; one key traced twice still reports "compiled 2 times". `traced_signatures` keeps counting traces per shape; the per-key counts are in `traced_cache_keys`.
- Simulation receipts report the jit decision the kernel used (`runtime.jit`). Under the default `auto` policy a small run reports `false` and a run above the threshold reports `true`; `jaxfne.runtime_report()` made outside a run reports `None` under `auto`. The requested policy is in the new `jit_policy` key, and a policy given as the string `"false"` reports `false` (it read `true`).
- `spectrolaminar_psd_jax` forms each DFT phase as `(f * n mod fs) / fs` from exact float32 remainders, so long recordings keep float32 precision under `jit`. The phase `(f / fs) * n` lost about log2(n) bits: on broadband noise the PSD missed a float64 DFT at the same frequencies by 2e-4 of its peak at 10 s and 2e-2 at 1000 s (fs 1 kHz); it now stays near 1e-6. Every PSD changes at rounding level.
- `run_stdp_stream` refuses a step above `tau_plus` or `tau_minus`, where the trace decay factor goes negative; it already refused above the synaptic tau. `compile_step_fn(record_dH_components=True)` with a registered HDP rule refuses at compile, naming the rule; it compiled and failed at the first step on an absent `dH_income_trace`.
- `subset_drive_kwargs` rounds the kept target count half up: an exact half (e.g. 2.5 of 10 targets at fraction 0.25) keeps 3 targets, was 2.
- A TFNE rule's `allow_self = false` is read as false (it read as true); `true` and `false` are the accepted values. A relation's origin reports the compiling value from its per-statement `[delay=...]`.
- The TFNE specializer `Base[key=value]` is refused at parse time with a `TFNEError` naming the form and its key; `Base[NAME]` is the supported form, and every key is refused alike.
- `visualize_network_3d(show_edges=True)` raises `ValueError` for an edgeless input (a Model, rows, a table), where it drew nothing; `jaxfne.vis.plotly.plot_network_3d(model, show_edges=True)` draws a model's edges.
- `visualize_network_3d` raises `ValueError` for a `coordinate_unit` or `display_unit` outside `m`, `mm`, `um`, `nm`, where it scaled by 1.0.
- `welch_numpy`, the scipy-free fallback of `welch_spectrum`, now equals its scipy branch: the periodic Hann window that `scipy.signal.welch(window="hann")` uses, with per-segment demeaning off (`detrend=False`). Fallback PSD values change by up to about 0.5 % pointwise on white noise at nperseg 256, and at DC and the first bin for signals with a mean; the scipy path is unchanged.

## v0.5.8 (2026-10-26)

### Added

- Six core-method rows on the dashboard Validation tab, each scored by a script under `scripts/score_*_checks.py` into `artifacts/etudes/core_checks/`: emitter closed forms (LIF, AdEx LIF limit, HH gate update, graded synapse, rate OU variance and transfer functions), field invariants (operator superposition, CSD of flat and quadratic potentials, the cable filter's exact discrete response, Poisson flux), plasticity hand values (iSTDP updates, HDP barrier fixed points, the D2a relaxation), Objective and Optimizer references (null transforms, synchrony limits, box projection, SDR, GSDR, AGSDR and GSGD on a quadratic), numerics (Euler decay, autodiff against finite differences) and port parity (AdEx oracle, multi-compartment HH against jaxley, GSDR MCDP oracle).
- `SpikeTrainInput` clamps listed neurons to given spike times on the dt grid (bin `floor(t/dt)`) in the registered-HDP Izhikevich edge-list kernel; plain `simulate` passes `plasticity_mask` to registered HDP rules; `superpose_hdp_rules` builds one HDP rule from independent H components (concatenated H, summed weight drive, per-component params), with `trace_ltp`, `trace_ltd` and their superposition `trace_stdp` (pair change A exp(-|dt|/tau) at any dt).
- `SpikeTrainInput` repeated trials share one compilation (the raster rides a traced kernel argument; its shape and presence alone sit in the static cache key) and composes with `return_state`/continuation on the registered-HDP kernel with segment-relative spike times; the delayed registered kernel builds its step indices by shifting a concrete range so a traced continuation offset compiles under jit.
- `Configuration.cell_params(selector, params)` accepts, for each of `a`, `b`, `c`, `d` and `drive`, a list with one value per matched neuron (neuron-index order) as well as a scalar; a list of the wrong length is refused by name. Heterogeneous per-cell Izhikevich parameters now reach the emitter through `construct()`.
- The `hh` emitter family builds through `construct()` and simulates one compartment per cell, equal bit for bit to `construct_hh_model`; HDP and a nonzero `Simulation.seed` on this route are refused by name (its run key derives from the edge seed).
- Izhikevich emitters take `izhikevich_update_order="net_m"`, the update order of the authors' `net.m` (Izhikevich 2003). It reproduces the signed transcription's spikes and test-cell voltage bit for bit; dt and noise settings outside its domain are refused by name, and the default order is unchanged.
- Connection rules take `sampling="multinomial"`: exactly `round(p*n_post)` synapses per rule (half-up), drawn with replacement; it is refused together with `in_degree` or `max_in_degree` and on the fallback path that infers receptors from weight signs.
- Per-rule weight and delay spreads: `PlasticParams.w_std` and `delay_std_ms` (on `AreaConnection` and `Configuration.connections`) draw sign-preserving folded-normal weights and delays, with delays snapped half-up to the dt grid; undeclared spreads leave the realized network unchanged.
- LIF emitters take `tau_syn_ms`, a first-order exponential filter of the synaptic current. The default 0 keeps the delta synapse bit-identical; the event-scan replay refuses a nonzero value.
- On the LIF route, `poisson_drive["target"]` accepts an `(area, layer, cell_type)` triple, so one population receives the drive; the all-target default is bit-identical.
- The AdEx drive takes a list `rate_hz`, one rate per channel group: `n_sources` splits evenly into contiguous target groups, each with its own random stream, and an uneven split is refused. A scalar rate is bit-identical.
- `jaxfne.analysis` gains the lane estimators `cv_isi`, `pairwise_cc_binned_disjoint`, `mean_rate_hz`, `population_rates`, `xcorr_peak_lag`, `welch_numpy`, `welch_spectrum`, `aperiodic_log10`, `fit_aperiodic`, `rate_welch_psd`, `aperiodic_spectral_peak`, `oscillation_call`, `ref42_lfp` and `ref42_phase_delay`; the Destexhe and CAMINOS lanes import them in place of their copies.
- Replication-checklist rule S2 in `scripts/check_replications.py`: a transcription of the authors' model (a stage artifact labelled oracle, transcription or reference arm, or a `*_ref*.py` / `*reference*.py` file) is imported by `test_*`, `gate_*` or `tests/` files alone. Static, relative, function-scope, `importlib.import_module` and `spec_from_file_location` loads count. Checklist rule E1 in the same script: a paper at stage P4 or later (other than class `core method`) scores a run that builds and simulates through jaxfne — its P4 stage artifacts (oracle, `test_*` and reference names excluded) hold a `construct` call and a `.simulate` call. Checklist rule P4 (manifest): a paper at stage P4 or later (other than class `core method`) passes when one manifest writer in its scored P4 modules covers one key from each class, code SHA, backend, dtype, seeds and regime. At this release `scripts/replication_known_violations.json` lists four S2 imports (PCL and CAMINOS) and one E1 finding (Izhikevich 2003); P4 reports none. Their closure moves to 0.5.9.

### Changed

- Seed batches on the AdEx and LIF routes (`simulate_adex_seed_batch`, `simulate_lif_seed_batch` in `jaxfne._model_simulate`) follow a declared numerical contract against serial runs: spikes and random draws exact, membrane potential within 1e-4 mV (absolute). The bitwise tests stay as platform diagnostics. `Model.tune` keeps candidate evaluations serial (`CANDIDATE_BATCH_STATUS` gives the reason).
- The LIF `local_inhibition` resolutions form a declared set: `event_order` is a per-step approximation, and `event_scan` is exact within the PCL Stage C evidence. Numerics are unchanged.
- The documentation offers a light and a dark scheme with a toggle (dark follows the reader's system setting); the logo is transparent, and flowcharts re-render in the active scheme.
- Documentation figures show a Still tab (PNG) and an Interactive tab; the interactive Plotly pages are published once per build at `hnxj.github.io/jaxfne/figures/` and framed from there.
- `SanityDeltaConfig` refuses, by name, a `hierarchy` other than the canonical four edges and a `stimulus_frequency_hz` other than 100.0 (the runtime wires those values alone; the stored values had changed nothing); an inter-area spec with `p_feedforward` or `p_feedback` set to `None` takes the default 0.3 / 0.2 instead of 0.0.
- The docs Replications page takes its library and methods verdict columns from the dashboard data, so it shows the verdicts the dashboard shows; the CAMINOS PV→SOM lag reads as a finding that needs X (`CALIBRATION.md` §10) in the ledger, result, dashboard and page, and the Potjans, Vogels and Mejias lanes read stage P2.

### Fixed

- The JIT cache fingerprint recurses into nested `hdp_rule_params`; a registered HDP rule with nested coefficients crashed as unhashable on the jit path.
- `istdp_vogels2011` keeps its traces per synapse (`aux_layout="per_edge"`), as in the authors' code. The traces were per neuron and the presynaptic one summed arrivals over the cell's outgoing edges, so one spike raised it by the out-degree and pairing potentiation scaled with it (an inhibitory cell with 100 targets potentiated 100 times too much). `aux_final` now has one `(A_pre, A_post)` row per edge.

## v0.5.7 (2026-10-20)

### Added

- `activity_regime` returns `spectral_peak_hz` with its classification.
- `jaxfne.adex_destexhe`: Destexhe 2009 aeIF cell values (RS, RSweak, FS, LTS, TC, RE over shared geometry) for the AdEx route. `destexhe_overrides` builds the overrides mapping that `make_adex_params` accepts, and `apply_destexhe_params` returns a copy of an AdEx `Model` carrying the Destexhe emitter values; edges, receptors, delays, drive and the kernel are untouched. `subset_drive_kwargs` keeps a seeded fraction (0 < fraction <= 1) of the external drive's targets, drawn on the drive's own seed.
- `simulate_adex_hdp_registered` gains a `seed` keyword.
- `adex_step` in `jaxfne/emitters_adex.py` gains the exact LIF limit: `Delta_mV=0.0` takes the leak update through `jnp.where`, so the exponential term vanishes instead of dividing by zero, and every `Delta_mV>0` cell runs the unchanged AdEx formula bit-identically.
- Connection rules gain `sampling="fixed_indegree"` with `in_degree=K`: every post cell draws exactly `K` distinct presynaptic partners uniformly at random. Declared on `Configuration.connections()`, `InterConnection`/`AreaConnection` (forwarded by JDNA `develop()`); refused with `probability`, `max_in_degree`, `footprint` and the other samplings, on the conductance (adex) route, and on the fallback path that carries signs alone. A post cell with fewer than `K` available partners raises instead of filling short.
- Spectral Granger causality and directionality in `jaxfne.analysis`: `granger_spectral` (Geweke 1982 bivariate VAR decomposition, `gc_xy`/`gc_yx` over `freqs_hz`) and `directionality_index` (DAI Eq. 1, `0/0` reads 0.0). Pure NumPy, so lane scorers can call them on binned spike trains or rate traces outside the simulator.
- `jaxfne.optim.gsdr` gains module-local `mcdp_factors` (JAX port of the Fig. 6 MCDP factors: squared Pearson pre/post correlation at a declared shift, optional Gaussian edge smoothing, z-scored with `1.0` where undefined) and `gsdr_mcdp_transform` (Optax-compatible GSDR update with MCDP-gated stochastic delta, dynamic mixing weight, C-threshold and stagnation resets to best; `lambda_d` is a constant multiplier).
- GSDR fit manifests record `mcdp_applied: False` and `deselect_factor_consumed: False` with the authors' optimizer settings kept under `authors_optimizer_settings_not_used`; earlier manifests read `"mcdp": True` while the fits ran with MCDP off (P-039). The optimizer name reads `"lane delta-rule center update (gradient-free)"`.
- Column tiling and spherical-head forward models in `jaxfne.fields`: `column_dipole` (first moment of a column's sources along its axis), `folded_sphere_surface`, `tile_column_dipoles` (realizations copied with circular shifts and an optional in-phase patch), `meg_sphere_leadfield` (Sarvas 1987), `eeg_sphere_leadfield` (homogeneous sphere, Frank 1952, average reference), `sphere_sensor_cap` and `SphereForward`. The EEG leadfield matches the Neumann series and MNE's homogeneous sphere; the MEG radial component matches the primary-current field.
- `jaxfne.fields.line_source_lfp(source, positions, contact_depths, dendrite_length, *, min_distance, electrode_xy=None, conductivity=1.0, axis=2)`: laminar LFP `[T, C]` of two-compartment neurons (soma point source, return current along a straight line-source dendrite) in an infinite homogeneous medium. Matches numerical quadrature and the far-field dipole; refuses non-positive conductivity or `min_distance` and non-finite or mis-shaped lengths.
- Batched HH runs: `simulate_hh_batch` in `jaxfne/emitters_hh.py` runs trials sharing topology under `jax.jit(jax.vmap(...))`; spikes identical to the serial calls; V within float32 tolerance (multi-compartment differences up to about 0.012 mV) (CPU: B=24, N=50, morph, n_steps=2000 serial 28.00 s vs batched 1.89 s).
- Multi-compartment HH route: `construct_hh_model` with `morphology="single" | "reference"`, run through `simulate_hh` on the `emitters_hh` kernel, with axial coupling, per-edge and per-input compartment sites and explicit gate initialization. The single-compartment path reproduces the reference transcription bit-identically; held non-finite steps are counted in the returned `held_steps`.
- `Configuration.connections()` gains `intra_step_rounds=R` on the AdEx route: a declared positive-int round cap admitting a `delay_ms` that rounds to 0 steps on that connection alone. Within one step, round 0 is the existing step, then rounds propagate the delay-0 conductance of newly spiked cells to their targets and re-step every cell that has yet to spike from the pre-step state, until every newly spiked cell lacks a delay-0 out-edge; spikes are kept once fired. A step that reaches the cap with undelivered events refuses the run, naming the step. `simulate_adex` returns `fixed_point_rounds` and `fixed_point_unresolved` per step; the run manifest records `intra_step_fixed_point` (`rounds` cap, `max_rounds_used`, `n_unresolved_spikes`, `n_delay0_edges`, `rule`) when delay-0 edges exist; runs lacking them take the unchanged scan body. Refused: a non-positive-int R, R on a connection whose delay reaches 1 step or more, R on other routes, and a 0-step delay with R undeclared.
- New ADVANCED module `jaxfne.istdp_vogels2011`: the Vogels et al. 2011 inhibitory STDP rule (`eta=1e-2`, `tau_stdp=20 ms`, `alpha` always derived as `2*rho0*tau`, clip `(0, 100)`), registered as `istdp_vogels2011` for `simulate_adex_hdp_registered`, plus `istdp_plasticity_mask` declaring the I-to-E edges plastic while E-to-all and I-to-I edges freeze bit-identically. `istdp_alpha` computes `alpha`, and `resolve_istdp_params` resolves a partial parameter mapping to paper defaults, refusing non-finite values and a non-positive `eta` or `tau_stdp_ms` by name.
- The LIF kernel gains the optional parameter `t_ref_ms` (default `0.0`): a hard-refractory window in milliseconds after each spike during which the cell's voltage is held at reset and spiking is blocked. `0.0` keeps the historical step bit for bit; a non-LIF family declaring it is refused as an unconsumed key; non-real, non-finite or negative values are refused.
- Run manifests carry `activity_regimes` per cell type, classified over the whole recorded trace with the signals' own grid and the recorded thresholds; all-silent runs read `silent`, and classifier refusals are recorded with their reason.
- `jaxfne.optim.gsdr.mcdp_hdp_step(weights, mcdp, key, eta, w_max=None)`: one GSDR generation update as an outer-loop HDP step with MCDP on, in its simple form `W' = clip(W + eta * xi * W * m, 0, w_max)` with `xi ~ N(0, 1)` per edge; selection stays with the caller. Refuses a negative or non-finite `eta`, a non-positive or non-finite `w_max` and an `mcdp` shape that differs from `weights`.
- Guide `docs/guides/readout/meg_eeg_from_one_column.md`: one column copied 1500 times on a folded cortex and forwarded to MEG and EEG with `jaxfne.fields.head`, seven figures generated by `scripts/generate_meg_eeg_figures.py`.
- PCL on the LIF tensor route: `NeuronalTensor` with `emitter="lif"` builds through `construct_neuronal_tensor` (the current-based bridge refuses it by name), with event input as `x`. `Configuration.connections()` gains `footprint` (`{"size": (sx, sy), "offset": (ox, oy)}`, deterministic pairs from posed positions; refused with `probability`, `max_in_degree` and non-default `sampling`) and `weight_sharing` (`None` per-edge, `"patch"` one shared row per receiving-depth slot; needs `footprint`). `jaxfne.connectivity.with_rule_local_inhibition` declares same-step local inhibition on one rule with `resolution` `"whole_step"` (default, byte-identical), `"event_order"` or `"event_scan"` (one `jax.lax.scan` replay of the time-sorted event stream). Helpers live in the new module `jaxfne.pcl_topology`.
- `pcl_stdp` (N'dri et al. 2025, Eqs. 4-11) is a registered core HDP rule in `jaxfne.hdp_rules_pcl`, copied exactly from the oracle transcription, with per-edge aux coordinates and L1 normalization per (post neuron, connection type) group.
- The current-route Poisson drive gains the optional key `counts=C` (default `1`): each step per cell sums `C` independent trains, drawn as one `binomial(C, p)` per step per cell. `counts=1` keeps the historical Bernoulli drive bit for bit; non-positive-int values are refused. Declared on `Simulation(poisson_drive=...)` and carried on the `XSource` current-route schedule (recorded when declared).
- `Simulation(poisson_drive=...)` on the AdEx route gains the optional key `"same_step": True`, admitting a drive `delay_ms` that rounds to 0 steps so each drawn count acts in the step it is drawn. A sub-step drive delay with the flag unset is refused, as before; `"same_step": True` with a delay reaching 1 step or more, or with `step_order="brian2"`, is refused. The run metadata records `"same_step": True` when the flag is set.
- Wilson-Cowan-type rate-population emitter (`emitter="rate"` on `NeuronalTensor`): one nonlinear firing-rate unit per neuron (`threshold_linear` | `sigmoid` | `x_over_one_minus_exp`, all normalized to `phi(0) = 1`), Euler-Maruyama noise (`sigma`), per-triple `emitter_params` (`tau_ms`, `transfer`, `gain`, `sigma`, `r0`), population/edges/delays inherited bit-exactly from the current-based bridge. `simulate()` runs the sparse signed edge kernel with ring-buffer delays (zero-step edges floor to 1 with a metadata receipt); rate traces ride `V_m`, spikes are all-False, and sources and field stay unrecorded. The route refuses, by name, every input it leaves unconsumed (paradigm, ablation, homeostasis, HDP, dense/vmap backends, LIF-specific declarations, trained W0).
- `jaxfne.fields.signals_dipole(signals, model, axis=2)`: column dipole `[T]` of a simulation, from its recorded sources at the model's positions, ready for `SphereForward` (MEG/EEG from the same run that gives the LFP). Refuses signals lacking sources and models lacking `params["positions"]`.
- Trained networks as tensors: `NeuronalTensor` gains `W0Provenance` and `with_trained_weights` (ADVANCED). `with_trained_weights(A, run)` binds one run's final weights as the tensor's `W0` with provenance (`origin "trained"`, the parent identity digest, lineage through further generations); it refuses shape, dtype, edge identity and order, non-finite values, sign flips (a weight clamped to 0 is allowed), a wrong construct seed, other emitter families and bare signals. `construct` on the trained tensor realizes the trained vector exactly on the Izhikevich route and refuses a cast that would change a value; the configuration conversions and merges refuse a trained tensor. Untrained tensors keep their identity digests; a trained tensor's digest differs from its parent's.
- Declared input sources: `XSource` in `jaxfne.inputs` (ADVANCED), a frozen record of one configured external input of kind `"constant"` (a per-neuron value with units) or `"poisson"` (a rate with seed and schedule). `Model.x_sources` is an immutable view derived at access from the realized drive, grouped by final area, layer and cell type with neuron counts, so it tracks parameter edits, tuning and composition. Run and model manifests emit one `x_sources` vocabulary plus the run Poisson rows.

### Changed

- `evidence_checklist_path()` returns one path, `docs/theory/publication/evidence_checklist.json`; the `docs/evidence` fallback is removed.
- `Configuration.population(neurons=...)` refuses a key outside the names in `layers=` and a layer lacking a share, by name. Such keys were dropped unreported, so the counts fell back to layer thickness or the omitted layers got zero cells. The in-repo callers that passed cell-type keys now pass layer shares equal to their thicknesses, so their per-layer counts and neuron tables are unchanged.
- `population_rate`, `cable_filter_sources` and `project_laminar_sources` take `dtype=None` by default and follow the input dtype (`project_laminar_sources` defaulted to `"float32"`); an explicit `bfloat16` is refused.
- TFNE rule names refuse `x`, `y`, `h` and `s` at parse time, in definitions (`O[s] := ...`) and references (`A O[s] B`): `x` and `y` name boundaries and `h` and `s` state symbols. Boundary names are unchanged.

### Fixed

- `simulate()` and `construct()` refuse a `gpu`/`tpu` backend absent from the JAX devices (`RuntimeError` naming the backend and the available platforms) instead of downgrading unannounced. `runtime_report()` still reports the honest downgrade and returns; `auto`/`cpu` are unchanged.
- The AdEx Poisson drive refuses unknown keys and non-integer seeds by name (a float seed was truncated unreported). `cell_types` refuses columns that sum to 0. `connect()` merge records `recurrent_backend_override` and lets other errors propagate; manifests record an unresolvable executed delay as `{"unknown": ...}`, and paradigms flag `static_events_repr_fallback` when the static-events representation falls back.
- `default_cortical_column_config` and `default_complete_configuration` honour `seed=0`; it was replaced by 42.
- `simulate_laminar_trials` refuses inhibitory cell types outside PV, SST and VIP by name.
- `ensemble_edge_ownership` catches `AttributeError` and `TypeError` alone; other errors propagate.
- `.connections()` rules with a mechanism now honor the documented plural selector keys `layers` and `cell_types` (a name or a list). The mechanism-aware compiler matched them as exact row fields, so such a rule selected zero neurons and compiled zero edges unreported. Declaring both `layer` and `layers` (or `cell_type` and `cell_types`) in one selector is refused.
- One presynaptic sign table: `CELL_TYPE_SIGN` in `jaxfne.emitters`, which the Izhikevich default signs and `LIF_LABEL_SIGN` derive from. `lif_sign_of` refuses a LIF label outside the table, where it signed +1 unreported; in-repo callers used none.
- `Simulation(plasticity=)` admits `0.0` alone: a non-zero gain label is refused at construction with a `ValueError` naming the HDP API (`jaxfne.hdp_network.enable_plasticity`, `jaxfne.plasticity.STDPPlasticityConfig`). The label was never wired into any kernel, so the refusal replaces a label that had zero effect; the `metadata["plasticity_gain"]` key stays.
- `canonical_compact_summary` reports `unknown` with the reason where it returned invented values: the H locality reads `"unknown"` in place of `"node"`, static contact counts and the H size read `None` in place of assumed counts, and a field member reads `None` in place of `False`. Unexpected errors propagate instead of falling back.
- A `NeuronalTensor` whose serialization fails raises `ValueError` naming the tensor in place of sharing one empty identity digest.
- `Model.tune` reports `acceptance_decision: "REVISE"` on the optax path when zero gradient loops are eligible (zero parameters tuned); it reported `ACCEPT_CANDIDATE` there before. On the multi-parameter path an explicit `generations` or `population_size` below 1 raises `ValueError` naming the argument; an explicit 0 was replaced by the default before.

## v0.5.6 (2026-10-15)

### Added
- `Configuration.connections()` gains `sampling="density" | "bernoulli"` (default
  `"density"`). `"density"` keeps each compiler's existing draw (with mechanisms, the
  exact count `round(p*n_pre*n_post)`; without, per-pair Bernoulli up to 4M candidate
  pairs). `"bernoulli"` includes each (pre, post) pair independently with probability
  `p` at any size on both compiler paths. Anything else raises `ValueError`, and
  `"bernoulli"` with `max_in_degree` is refused. A compiled `"bernoulli"` rule's
  `connection_table` row records `"sampling": "bernoulli"`; density rows are unchanged.
- `jaxfne.emitters` gains the AdEx conductance kernel (ADVANCED): `simulate_adex`,
  `adex_step`, `AdExParams`, `make_adex_params`, `ADEX_CELL_TYPE_DEFAULTS` (E/PV/SOM, Tahvili,
  Vinck and di Volo 2026, Table 1), in mV/ms/pF/nS/pA. Conductance synapses
  (`I = sum_r g_r (E_r - V)`; `decay="exp"` or `"euler"`, required) and a per-edge delay ring
  (delays >= 1 step). The cell step and the recurrent synaptic step match a float64
  transcription of the CAMINOS reference within rtol 1e-6; `step_order="brian2"` adds one delay
  step and removes one refractory step.
  `Configuration.emitter(family="adex")` builds these cells over `network(n=, cell_types=)`
  (E/PV/SOM), wires them with `mechanisms()` receptors and `connections()` rules, and
  `simulate` runs the kernel on the compiled edges. The route refuses, by name, every
  `Configuration`, `RuntimeConfig` and `Simulation` field outside its allowlist (see the AdEx
  family section of the emitters API doc). `Model` methods that need the Izhikevich emitter, the
  edge list or an HDP or coupling state raise `NotImplementedError` naming the method.
- `Simulation(poisson_drive=...)` drives `emitter(family="adex")` models with the CAMINOS
  external drive: each cell of the listed types draws Poisson counts with mean
  `n_sources * rate_hz * dt / 1000` per step; each count adds `weight_nS` to the named
  mechanism's conductance after `delay_ms`. `simulate_adex` gains the matching `ext_targets`,
  `ext_lambda`, `ext_weight_nS`, `ext_receptor`, `ext_delay_steps` and `key` keyword arguments
  (all given or all None; the kernel draws in the reference's split order and matches a
  transcription of it spike for spike).
- `NeuronalTensor` gains an emitter registry with an AdEx route: posed positions,
  distance-derived delays, per-triple drives, `spatial_sigma`, `allow_self`, and
  family routing that refuses unknown fields by name.
- `Vpeak_mV` spike-detection threshold on the AdEx route, `ext_lambda` drive
  schedules with a drive window, and `capped_bernoulli` connection sampling;
  zero-delay requests are refused with the compile-time wording.
- Named parameter handles for any core model, fit by `agsdr` and `optax_adam`.
- Registered HDP rules on AdEx cells, with an identity test over three cells, five
  edges, two receptors and noisy drive; fields read positions from the model.
- Activity-regime classifier on executed runs: `wang_buzsaki_kappa`,
  `activity_regime`, `activity_regimes`.
- CAMINOS calibration record (`artifacts/etudes/caminos/CALIBRATION.md` §10): ref. 42
  LFP and phase-delay scorers, the P6 v2 run on the core through the public API
  (mixed verdict, Hamm 2026-10-14), and the 0.1 ms delay sensitivity run.
- GSDR P1 source record (`artifacts/etudes/gsdr2026/SOURCE_P1.md`) for the 50-cell HH
  circuit and the paper's Eqs. 2–4 update, plus the P2 jaxfne-coverage plan.
- Izhikevich amendment v8.2 scores and the P3b `net.m`-order arm with its equivalence
  gate and FAIL receipt.
- PCL diagnostics across phase subsets and columns, the `no-local-simple` inhibition
  arm, and per-mode run directories that refuse other modes.
- Calibrated reproduction protocol: exact / within-5% / off bands, residual gain
  absorbed into declared degrees of freedom, held-out seeds.
- Changelog tooling: `assemble_changelog.py` and `release_body.py` with tests; an
  undated section fails `--check`.

### Changed
- The docs have a top-level Archive section for pages whose results predate 0.5.0: the
  earlier tutorials, the suites, four études and the 0.4.16–0.4.17 experiment pages. Their
  files stay in place; the current sections list 0.5.x material.
- Current pages regenerated at 0.5.5: the three-area atlas (same config hash, now built by
  `generate_doc_page_atlases.py --slug three_area`), the Colab page (installs 0.5.5; two cells
  read manifest keys that no longer exist and now read `claim_level` and
  `physical_amplitude_calibrated`), the HDP preset table in tutorial 07 (re-measured by
  `scripts/measure_hdp_presets.py`; `DEFAULT_HDP_DESYNC` realizes H = 1.016 ± 0.017), the
  public-surface counts (205 symbols), the run-receipt example, and the version stamps on the
  install, citation, JDNA and probe-operator pages.
- A Replications page in the docs, generated from `dashboard/sources.json`
  (`scripts/generate_replications_page.py`, checked in the Dashboard workflow), links each
  paper's dashboard page. The dashboard gains the class "in progress" (on the pipeline at a stage,
  before a signed preregistration and a verdict); Izhikevich 2003, Figs. 2 and 3 moves to it at P3.
- `scripts/v1_pfc_continuous_aaab_smoke_test.py` declares its AMPA time constant (0.1 ms,
  the value used before P-023 made it required), so the V1-PFC atlas regenerates again with
  the same configuration hash.
- `scripts/build_docs_assets.py` regenerates the 25 docs atlases in one pass (about 3 min on
  CPU) and checks each against `docs/_static/atlas_registry.json` (configuration hash, sizes,
  seed, timing and panel status), then restores the registry's validated state and rewrites
  the gallery. The `hdp_1000` and `homeostasis_1000` atlases are regenerated: the 0.5.5
  H1 (e) commit (9958a72) changed their declared configuration hash; neuron and edge counts
  are unchanged.
- Docs iframes resolve on the built site: 34 of the 47 were raw HTML written one directory
  too shallow (or deep) for mkdocs directory URLs and pointed at nonexistent paths. The gallery
  generator and eight pages now use the page-URL depth. `build_docs_assets.py --check`
  resolves every relative `.html` link in the docs (atlas links against the registry, the
  rest on disk), and Read the Docs regenerates the atlases before mkdocs runs.
- The 200 atlas HTML files (9.7 MB) leave the repository as build products; the 25
  manifests and `atlas_registry.json` stay tracked. The tracked-tree budget drops from
  102665681 to 91226112 bytes. A checkout before the HTML build gets a stand-in page for
  each registry panel (`scripts/mkdocs_atlas_stubs.py`), so `mkdocs build --strict` passes there.
- `tests/test_docs_version_currency.py` keeps the current docs current: a published page
  outside the Archive section that calls an older minor version current, live or its status
  fails the dev gate.
- The replication dashboard links each finished stage of a paper to its files at the lane
  commit (port spec, preregistration, model and tests, result, ledger, scores).
- The references page lists, per source, the result jaxfne implements and the functions that
  implement it; those functions cite the same DOI, and `tests/test_references_page.py` holds the
  two together. Replicated papers and background work have their own tables.
- `vis.visualize_network_3d(output_html=...)` loads plotly.js from the Plotly CDN, as the other
  `jaxfne.vis` HTML writers do; the file no longer embeds the 4.8 MB bundle and needs a network
  connection to render. Five tracked Plotly pages now reference plotly.js 3.5.0 on the CDN with an
  SRI hash (their bundle was byte-identical to the CDN file), which cuts the tracked tree by 24 MB.
- Python 3.15 groundwork. JAX/jaxlib ceiling raised from `<0.11` to `<0.12`, because jaxlib's first
  Python 3.15 wheels are 0.11.1. The homeostatic-EI `cubic_penalty` NaN behind the old pin
  is gone on JAX 0.11.2: its 30 tests (slow included) pass there. JAX 0.11 rounds 2 of the
  48 laminar projection kernel entries 1 ulp differently (max relative 8.8e-8); the oracle pins
  both hashes. On Python 3.15 the `dev`/`viz` extras take scipy 1.18.1 and matplotlib 3.11, which
  have 3.15 wheels, and the frozen-figure equivalence gate tests skip there. CI does not yet run
  3.15, and pyyaml and h5py (the `io` and `jnwb` extras) have yet to publish 3.15 wheels.
- Etude HTML under `docs/_static/etudes/experiment_a/` and
  `docs/_static/etudes/hdp_controllability_reachability/` is a build product, like the atlas HTML.
  `scripts/build_docs_assets.py --build` runs each etude generator and checks the files listed
  in the registry's `etudes` section. The 12 HTML files leave git; their `manifest.json` files
  stay tracked.
- `NeuronalTensor.to_dict` writes the new optional fields when set, leaving identity
  and phenotype hashes of existing tensors unchanged.
- Public surface at 208 symbols (195 CANONICAL) after the regime-classifier exports.
- The references page cites Nejat, Sherfey and Bastos 2026 (GSDR) and Wang and Buzsaki
  1996, each bound to the functions that implement the result.
- The `jnwb` remaining-sites tests skip when `jnwb` is absent, so the release-test
  environment collects cleanly.

### Fixed
- `fields.filtered_spike_source` (and `combined_multi_area_source`) signs each cell type from
  the emitter tables: `I`, `Inl`, `Ing` and the AdEx `SOM` were signed +1 (excitatory) because
  any type outside E, PV, SST, VIP defaulted to +1; they are now -1. A cell type absent from the
  table raises `ValueError` naming it; pass `cell_signs=` to sign it. The package, its scripts
  and frozen results call neither function.
- `Simulation(poisson_drive={"target": ...})` raises `ValueError` for any target other than
  `"all"`. The target was never read: `{"target": "E"}` drove every neuron while the run
  metadata recorded `"E"`. `"all"` and an omitted target draw as before.
- `jaxfne.presets.CELL_TYPE_PRESETS` sources cite Izhikevich (2003) Fig. 2 for RS, FS and LTS;
  the paper has no table. `VIP_IS` is marked as absent from the paper.
- `wang_buzsaki_kappa` binarizes spikes per step before binning, so a non-positive
  value stays inside its own bin.

## v0.5.5 (2026-10-10)

### Added

- Controlled model augmentation (`jaxfne.augment`, `clone_tensor`,
  `AugmentationSpec`, `AugmentationRecord`, `ProvenanceEntry`, `ScaleN`,
  `GeometryTransform`, `PoseEdit`, `RangeEdit`, `ThetaC`, `ThetaX`, `W0`,
  `H0`): typed pre-`construct` transforms of a `NeuronalTensor` in fixed
  canonical order `N -> G -> Theta_C -> Theta_X -> W_0 -> H_0`, with
  per-axis `K_V` seeding and per-value provenance. See `docs/reference/api/core/augment.md`.
- Optional per-neuron membrane floor `v_floor` on the registrable HDP
  Izhikevich kernel (default `None`, outputs unchanged). A floor below rest
  stops strong inhibition from driving the membrane past the quadratic
  turning point, where the neuron would fire.
- Études: homeostatic balance learning and Predictive Coding Light
  (`docs/etudes/hdp_balance.md`, `docs/etudes/pcl.md`).

### Changed

- Synaptic time constants are required (P-023, owner
  ruling 2026-09-30): `StaticParams.dT_ms` of `None` is refused at wiring
  time, as are 0, negative, NaN, inf, bools and strings. JDNA genomes
  declare per-mechanism kinetics in `mechanism_tau_ms`; `develop` copies
  each connection's mechanism tau into `StaticParams.dT_ms` and refuses a
  mechanism with no table entry. Mechanism names set the sign
  (`{AMPA, NMDA}` need an E source, `{GABA_A, GABA_B}` a non-E source);
  unknown names are refused except `monotonic_cable_synapse`, and
  TFNE-minted tensors keep their own polarity sign.
  `make_minimal_ei_tensor` now emits `GABA_A` instead of `GABA`, and the
  demo config's E->PV pair is `AMPA`.
- Seeded stochastic `simulate()` runs (baseline and registered-rule paths)
  draw membrane and rule noise from the per-step continuation key chain, so
  a run split into chunks equals the unsplit run bit for bit. Seeded
  stochastic outputs differ from earlier releases; noise-free runs are
  unchanged.
- A declared `noise_scale` is honored on the baseline and registered-rule
  paths; earlier releases ignored it there.
- Stored-but-unconsumed per-cell-type drives are refused (P-014, owner
  ruling 2026-09-26): `Configuration.cell_type_drives(...)` stored per-type
  drives that construction never read, so suite2 presets, `experiment_a`,
  `protocol_e`, tests, scripts and tutorials ran at the emitter default
  drive. The call now raises `TypeError` naming
  `drive(baseline_drive_by_cell_type=...)`, and every caller uses that path
  with its declared values, so those runs change; the HDP etude regression
  model drops its drive because its frozen metrics were made at the default.
  The same ruling logs P-015 for the unconsumed `drive()` layer/area fields.
- AT-10-N20 follow-up from adversarial review: the assay spec carries its
  criteria (kicks, `H_0`, ratio, threshold, late windows, replicate seeds) so
  the result digest tracks them, and the runner docstring states the
  selection status (gain, HDP gains and kicks were chosen on the same
  regime; results are descriptive; no confirmatory claim is made). Assay records
  `w_unchanged`; disabled arms keep W bit-identical in all 9 runs (tested).
  `w_mech` validation is unified on both paths (bool, string, NaN and inf
  refused; finite and positive required; absolute default and `H_0`
  sensitivity asserted in tests), and `drive()` rejects non-mapping
  layer/area/oddball fields with `ValueError`.

### Deprecated

- `jaxfne.analysis` misnamed metrics `fano_factor`, `burst_index`, and
  `mean_pairwise_spike_correlation` (P-026, owner ruling 2026-10-01): each
  keeps its current values for one release, emits a `DeprecationWarning`
  naming the `jnwb` replacement (`fano_factor`, `network_burst_index`,
  `spike_count_correlation`, reached via `jaxfne.jnwb_view.to_jnwb` /
  `to_jnwb_trials`), and carries a corrected docstring stating what it
  computes.

### Removed

- Dead speculative `jaxfne.units` module and its tests (owner ruling 2026-10-02): unused across `jaxfne/`, `docs/`, `scripts/`, and `tutorials/`.

## v0.5.0 (2026-09-23)

Measured 0.5.x baseline plus integration/harness foundation and one verified
reporting-path optimization; simulation semantics preserved.

### Measurement

- Frozen v0.4.25 performance baseline (construct/compile/warm/record phases
  across 1n, HDP-10n, sparse-100n, column-1000n regimes) with phase profile,
  memory deltas, test/gate runtime profile, and agent-workflow benchmark.

### Integration

- Canonical question→TFNE→JDNA→simulation→verification agent workflow skill
  routing the existing lifecycle skills; TFNE→JDNA→Model route audit;
  non-vacuous harness skill-sync check.
- Visualization semantic-integrity improvements: backend-independent numerical
  contracts for population rate and band power with parity tests, honest
  time-axis labels, synthetic-geometry provenance, per-point activity
  encoding in 3D views, and declared field/proxy route separation.

### Performance

- Conservation-proxy diagnostics computed on host arrays (verified
  reporting-path optimization): cold manifest on new shapes falls from
  hundreds of milliseconds to milliseconds with per-shape XLA recompilation
  eliminated; trajectories and diagnostics values preserved within the
  adjudicated cross-implementation tolerance.

## v0.4.25 (2026-09-20)

Terminal `0.4.x` release: TFNE-algebra + visualization sweep on unchanged
scientific numerics (bit-exact legacy trajectories; Batch F kernel work
proven bitwise-identical by stash-compared trajectory hashes).

### Visualization

- H-SPICE schematic built directly in Plotly (`network_hspice_plotly`, same
  `describe()` data contract as the matplotlib twin) + model-inspection
  guide.
- Seven-panel dark atlas (`schema`, `network_3d`, `raster`, `lfp`,
  `h_dynamics`, `hdp`, `oscillatory`) with per-panel data contracts:
  unmeetable contracts render explicit omission cards.
- Per-page atlases for every doc simulation + frozen-étude HTML panels
  (post-hoc or deterministic reruns with hash/claims verification).
- Provenance manifests (`tfne_digest`, `K_D`, sim identity, per-panel
  lineage, figure states GENERATED/VALIDATED).

### Documentation

- TFNE→JDNA→Model teaching lifecycle; pinned stable TFNE doc subset.
- Verbosity/format passes across tutorials, guides, API, doctrine;
  reorganized left menu; semantic-negative docs gate + vocabulary audits.
- Fixed stale snippets (evoked paradigm path, `model_inspection` kwargs,
  Colab API with live keys and measured outputs).

### Publication

- Tag `v0.4.25`; GitHub release and PyPI from retained CI artifacts; RTD
  stable @ tag.
- Published predecessor v0.4.24 (tag `v0.4.24`, PyPI) preserved.

## v0.4.24 (2026-09-14)

Minimization programme plus general finite-state HDP expressivity, with no
change to published scientific numerics (bit-exact legacy trajectories;
per-observable equivalence bounds unchanged).

### Programme
- Installed-package boundary: research protocols leave the wheel
  (159 → 111 modules) while the repository/sdist stay complete.
- Public surface classified: 190 names = 187 concepts, zero removals.
- Drive-schedule scan paths unified; `Simulation.plasticity` classified
  provenance metadata; HomeostaticEI rejects unconsumed drive paths loudly.
- Registrable HDP: vector-H coordinates, scalar/multi-coordinate aux,
  `drive_bias` target, per-step rule keys, strict malformed rejection.

### Publication
- Tag `v0.4.24` @ `7f89eff`; GitHub release and PyPI from retained CI
  artifacts (wheel 604850 B, sdist 38138137 B); RTD stable @ `7f89eff`.
- Published predecessor v0.4.23 (tag `v0.4.23`, PyPI) preserved.

## v0.4.22 (2026-09-10)

Truth and measurement floor for the v0.4.22–v0.4.24 programme: classification,
instrumentation, and public-surface truth without representation reduction or
performance claims. Scientific numerics remain bit-exact against the published
v0.4.21 baseline.

### Programme
- Dense-site and handler classification closure (zero `UNKNOWN` in W3/W7 audits).
- Public install/docs surfaces aligned to published PyPI identity after release.
- Canonical visualization atlas and gallery regenerated at 0.4.22.
- Full RC + release CI + JUnit parity chain PASS on sealed candidate `d849e6d`.

### Publication
- Tag `v0.4.22` @ `d849e6d`; GitHub release and PyPI from retained CI artifacts.
- RTD production docs: `https://jaxfne.readthedocs.io/en/stable/` @ `d849e6d`.

## v0.4.21 (2026-09-07)

Release-candidate promotion of the post-v0.4.20 tree (v0.4.20 tag `e3b7d0a`
unchanged). No scientific/runtime numerical change relative to v0.4.20:
no `jaxfne` kernel, emitter, field, probe, or optimizer mathematics was
modified (Δscience=0); the runtime diff is an import-hygiene rename
(`sys` → `_sys` in `jaxfne/__init__.py`) plus one additive vis-subpackage
export.

### Harness/reliability
- Observed-execution RC attestation: the release gate records per-family
  command evidence and authorizes publication exclusively from re-derived
  observations (`scripts/run_test_gate.py`,
  `scripts/release/reconcile_release_target.py`).
- Exact RC/release test-set reconciliation: the three RC marker sweeps are
  proven exhaustive, and release CI selects the identical node set
  (verified per-node via JUnit comparison; aggregate counts were not used).
- JUnit per-node evidence: blocking CI uploads `--junitxml` artifacts and
  the RC gate writes gitignored sweep JUnit; `scripts/compare_pytest_junit.py`
  compares node-by-node with explicit platform/environment classification.
- Environment parity: release CI installs `.[dev,viz,jaxley]` plus the docs
  toolchain, matching the RC gate (reportlab/markdown/mkdocs capabilities
  no longer skip or fail asymmetrically).
- CI context uniqueness and branch protection: unique job names across
  workflows; required contexts verified equal to emitted contexts.
- Release artifact provenance: `release_ci` builds the wheel and sdist exactly
  once and retains them as a CI artifact alongside a generated release
  manifest; publishing downloads those retained bytes and requires SHA256
  equality with the manifest before upload. Nothing is rebuilt at publish
  time, so the published bytes are the bytes every gate validated.
- Restored multi-area test coverage: the two formerly excluded modules run
  in every blocking gate (`BROAD_PYTEST_IGNORE` empty).

### Visualization/docs
- Canonical six-panel visualization atlas (`network_3d`, `connectivity`,
  `raster`, `traces`, `spectral`, `state_summary`) with OBSERVED-vs-DERIVED
  separation, deterministic degradation (N=1, zero edges, silent runs,
  field/no-field, multi-area), README/docs single-source generation, and a
  pinned published configuration.
- `state_summary` terminology and H/RBD/HDP grammar corrections across
  landing docs; field/source truth corrections (proxy vs calibrated).

### API/contract
- Additive vis-subpackage exports (`build_atlas`, `PANELS`); no root public
  API removal (root contract 190 symbols after tier reclassification).
- Public-surface contract regenerated from the live module with guards;
  docs counts corrected to match (191 → 190).

### Support
- Python 3.11-3.14. Blocking CI validates the supported range at its 3.11
  and 3.14 endpoints; 3.12 and 3.13 are supported but not independently
  exercised by the full CI matrix. The published artifacts are built on 3.11 by
  `release_ci` and are pure-Python (`py3-none-any`).

## v0.4.20 (2026-09-03)

Release candidate v0.4.20. Correctness fixes, canonical public continuation export, reproducible release gallery, and semantic precision alignment across documentation and downstream consumers. Δscience=0 across scientific and numerical kernels.

### Added
- Public API: `jaxfne.run_continuation` canonical export from root package namespace (`jaxfne/__init__.py`), providing unified public access for simulation continuation across multi-chunk workloads without private imports.
- Public API: `Model.edge_table` property exporting canonical tabular network edge representation with presynaptic/postsynaptic indices, weights, delays, receptor types, and target compartments.
- Documentation & Artifacts: Canonical 8-panel reproducible release gallery generated via `scripts/generate_release_gallery.py` with accompanying machine-readable `gallery_manifest.json` recording figure hashes, seed configurations, and explicit calibration statuses.

### Changed
- Downstream compatibility: `jomission` workflow updated to use canonical public exports (`run_continuation`, `ContinuationState`, `DynamicState`), eliminating all private imports from `jaxfne._model`.
- Semantic precision: Documentation updated to explicitly distinguish uncalibrated relative source proxies $Q$ from executed synaptic currents $I_{\text{syn}}$, replacing unverified "current density" claims with rigorous trans-membrane source proxy definitions.
- Continuation documentation: Clarified Markov continuation semantics under nonzero edge delays ($\mathcal{B}_t$ ring buffer carry requirements and population-local RBS invariants).

### Fixed
- Emitters correctness: Resolved F823 variable hoisting / uninitialized local variable reference in `jaxfne/emitters.py` under conditional execution paths.
- Version consistency: Synchronized release identity across all authoritative metadata surfaces (`pyproject.toml`, `_model.py`, `mkdocs.yml`, `CITATION.cff`, generated documentation, and release gallery manifest).

### Unchanged
- Numerical kernels: `_pipeline.py`, `_model_simulate.py`, `fields.py`, `dynamics.py`, and underlying simulation equations bit-identical with prior baseline.
- Frozen publication evidence: All 28 publication artifact hashes in `artifacts/publication/frozen_manifest.json` preserved identically.
- Deferred non-blocking gaps: Online $O(T \times N)$ executed E/I synaptic current aggregation recorded as `CONFIRMED_GAP | DEFERRED | NON-BLOCKING` (offline trace extraction available). GPU performance and multi-device scaling classified as `UNKNOWN` (CPU-validated baseline).


## v0.4.18 (2026-08-28)

Structure/docs/CI/manuscript-tooling release — no scientific kernel change (Δscience=0). Hygiene guards only; 0.4.17 frozen evidence and public API contract unchanged.

### Added
- Manuscript: deterministic build pipeline `scripts/build_manuscript.py` (`M_submission` → `PDF_submission`) with DejaVu font, equation split, deterministic ID, and pagination; manuscript sources under `docs/publication/manuscript/`.
- CI: split curated dev gate (~90 s) vs broad main gate; viz capability boundary and `reportlab` guard for build tests.
- Docs inventory: `_generated/operator_inventory.md` regeneration; `artifacts/publication/final/` figure finalization (E2 ping/SSA combined figures).

### Changed
- Docs/nav: PseudoGenome (JDNA) labeling, subtractive compaction (C→R→E words-before-symbols, PseudoGenome G→D(K_D)→N), link consolidation, and `_generated` densification.
- Structure: tutorials/figures/skills/`AGENTS.md` consolidated under `artifacts/` with frozen manifest relocation; `.opencode` authorities migrated to neutral harness owners (`opencode.json`).
- JDNA docs: retitled PseudoGenome with compact `K_D` grammar and illustrative examples.
- Doctrine/metadata: `pyproject.toml` authors and citation tag alignment; `README`/`CITATION.cff`/`bibliography` sync (TRUE_DEFECT D1–D3).

### Fixed
- Build: `--out X.pdf` always produces PDF with deterministic backend and scientific captions (P1); `reportlab`-dependent build tests skip cleanly when viz extra absent.
- Hygiene guards (no trajectory change): `Model.checkpoint`/`restore_state` UTF-8 read consistency; `EdgeList.to_dict`/`from_dict` full-payload roundtrip with dtype preservation and backend version check; edge `delay_steps >= 0` validation and dense-backend nonzero-delay rejection; `json_safe` declared `NaN/Inf → None` with `UserWarning`; `spectrolaminar_psd_jax` `window="rectangular" | "hann"` taper (default rectangular, bit-identical).
- Path hygiene: stale `artifacts/` references corrected after relocation; JAX-native/package-native prose allowlist for vocab gate.

### Unchanged
- Public root contract: 189 symbols (176 CANONICAL + 13 COMPATIBILITY) from 0.4.17 — SurrogateConfig/surrogate_config reclassified to EXPERIMENTAL_INTERNAL (W4 scoping), otherwise frozen; frozen publication evidence, receipts, and TFNE computational scaffold semantics unchanged.
- Scientific kernels (`emitters`, `fields`, `_pipeline`, `_model_simulate` numerics): no trajectory or claim change beyond declared hygiene guards.

## v0.4.17 (2026-08-18)

JDNA reconciliation release: multi-model audit reconciliation (H1–H14),
bounded-simplex JDNA development with strict validation, serialization
schema/roundtrip guarantees, AGSDR surface reclassification, verified
scholarly references, and harness evidence discipline.

### Added
- JDNA: box-constrained simplex projection for cell-type fraction allocation
  (deterministic, bounds-respecting, sum-to-one); `validate_genome` strict
  checks — fraction domain, tolerance bands, joint feasibility, and
  inter-/area-connection reference integrity.
- JDNA serialization: `pseudogenome_from_dict` (exported) rejects unknown
  schemas; `save_pseudogenome` preserves schema version; tuple
  geometry/pose canonicalization restores exact roundtrip equality.
- PRNG separation: behavioral tests for \(K_D\) (development), \(K_S\)
  (runtime seed), \(K_A\) (optimizer seed) independence.
- Harness: H1–H14 review/evidence discipline rules in AGENTS.md.

### Changed
- AGSDR surface classification: `propose_blackbox_candidates` →
  COMPATIBILITY, `_tune_matrix_agsdr_optax` → HYBRID (documented in
  `jaxfne.optim.AGSDR_SURFACE_CLASSIFICATION` and objectives API).
- RBS inventory: node HDP kernel includes \(K_{\mathrm{ctrl}}(1-H)\) and
  \(H C^\top\) coupling terms.
- References: verified primary sources (Palm/Najarro/Risi 2021, Zador
  2019); removed unverifiable memo number.

### Fixed
- Fresh-clone test isolation: visual review self-generates into a
  temporary directory (H11).
- Dead imports (`asdict`, `_jdna_genome_module`, `REPO_ROOT`) removed.

### Unchanged
- Public root contract: 190 symbols (177 CANONICAL + 13 COMPATIBILITY) from
  0.4.13; frozen publication evidence untouched.

## v0.4.16 (2026-08-13)

RBS/RBD/HDP containment release: finite edge-delay recurrent kernel (Protocol D),
frozen Protocol H ladder through H4 falsification receipt, frozen Protocol W ladder
through W3b unresolved interpretation receipt, and doctrine alignment for TFNE
containment architecture.

### Added
- Protocol D0/D1: finite edge-delay recurrent kernel with grid-aligned delay
  quantization (`edge_delay_steps_from_ms`, `edge_list_with_delay_ms`).
- Protocol H: RBD state-memory ladder (H1–H4) with frozen prospective receipts;
  H4 falsification receipt (topology/delay extension).
- Protocol W: HDP parameter-memory ladder (W0–W3b) with frozen receipts;
  W3b interpretation frozen as **unresolved classification** (`N_S=0`, `N_X=1944`).
- Doctrine: TFNE containment architecture, unified RBS/RBD/HDP grammar,
  Protocol W HDP parameter-memory specification.

### Changed
- Emitters: Protocol D delay-step validation on recurrent edge lists.
- Scientific development boundary for Protocol W closed at W3b interpretation
  for 0.4.16; W3c remains parallel science off the release critical path.

### Fixed
- Test isolation: remove import-time `jax_enable_x64` side effects from Protocol W
  analysis modules; reset x64 in session `conftest.py`.
- Optional `kaleido` dependency: skip plotly PNG export vis smoke when absent.
- Pin JAX/jaxlib to `<0.11` pending homeostatic-EI cubic_penalty compatibility audit.

### Unchanged
- Public root export count and stable API contract from 0.4.15.
- Fused observation-operator execution and observation provenance semantics.

## v0.4.15 (2026-08-12)

Observation-composability release: explicit fused-operator provenance,
observation-authority tests, Multiscale and Heterogeneous Emitter Études.

### Added
- O1 observation provenance on eager diagnostics/reports (`execution_form`,
  `operator_chain`, orthogonal amplitude/validation/physical-claim axes).
- O3 observation authority regression (frozen \(Q\), distinct \(O\),
  identical-\(W\) control, linear superposition, `O(0)=0`).
- Études: [multiscale observation](../etudes/multiscale_observation.md);
  [heterogeneous emitters](../etudes/heterogeneous_emitters.md).

### Changed
- MEG-proxy receipts: `relative_linear_map_proxy`, `orientation_claim: none`.
- API/docs: HEI `drive_schedule` path; observation vocabulary in fields API.

### Unchanged
- 186 root exports; fused \(F/P\) execution; `Signals`/`FieldOutput` layouts;
  compatibility parameter names.

## v0.4.14 (2026-08-12)

Stable TFNE core release: frozen public API contract (186 root exports), compact
release-facing documentation, H-state/HDP evidence semantics (`param_groups`),
MCC-1/2/3 and HDP controllability/reachability Etude regression. Package
semantics match the 0.4.13 freeze at `4a0e887`.

### Added
- Structural API documentation map and Études top-level documentation group.
- Public surface contract (`artifacts/public_surface_contract_v0413.json`) and
  `jaxfne.public_surface` tier authority.
- HDP metadata `param_groups` (H-state | H-dynamics | adaptive parameter dynamics).

### Changed
- Root public exports: 173 CANONICAL + 13 COMPATIBILITY (186 total).
- Population-H public semantics via `h_state_locality="population"`; user-facing
  docs and metadata use locality labels.
- Agent context (`AGENTS.md`) and four router skills under `skills/jaxfne-*`.

### Fixed
- Release-facing documentation and tutorial index normalized by mathematical
  purpose; mechanical test alignment for Pass 2 doc contraction.

### Changed (0.4.13 development, included in 0.4.14)
- Generalized HDP execution documents `H_i(t) ∈ R^d_H` as a finite-dimensional
  hidden biophysical state. The scalar homeostatic-like HDP realization is the
  `d_H=1` case; vector coordinates, optional coupling, and adaptation-specific
  readouts are supported.
- Canonical HDP simulation paths use one explicit per-step PRNG sequence across
  ordinary, continuation, and batch execution.

## v0.4.8 (2026-07-22)

First release of the 0.4.8-0.4.48 long-term roadmap (`full_scorecard >= 80/100`
by 0.4.48). Ships Phases 1-3 (Baseline measurement, Defragmentation wave 1,
Computational efficiency wave 1). `full_scorecard` total: 58.5/80 as of this
version (Novelty 78.6, Computational efficiency 74, TFNE goals 30,
Generalization 50, Code defragmentation 60).

### Added
- Committed, repeatable scaling étude at N=100/1,000/10,000/100,000
  (`benchmarks/scaling_benchmark.py`) -- the N=100,000 case exercises the
  sparse-connectivity lever (`p_connect<1`) via `Configuration.uniform3d()`,
  since a dense (N,N) matrix at this N is infeasible (~40GB).

### Fixed
- `_apply_connectivity`'s dense-memory warning now covers
  `tcm_v1_6pop`/`suite2_interarea`/`inter_column_connectivity` configs; the
  warning used to skip these whenever `p_connect<1`.
- `_construct_build_network`'s dense fallback (reached when a `Configuration`
  doesn't set `columns`/`layer_cell_types`/`uniform_3d` metadata) now warns at
  scale -- previously, a plausible-looking `.network(kind=..., layers=[...])`
  recipe made any `connectivity(p_connect=...)` call inert, building
  a dense (N,N) matrix regardless (confirmed: ~50GB/194s at N=100,000 before
  the fix, ~1.1GB/11s after, at the identical N/p_connect).
- `eeg_proxy_transform`/`meg_proxy_transform` (`jaxfne/fields/probes.py`)
  merged into one internal `_leadfield_proxy_transform` implementation --
  both were byte-identical bodies, differing purely in a parameter name. Both
  public names kept as thin, signature-preserving wrappers.

### Changed
- `_model.py` (2,901 LOC) and `_construct.py` (2,946 LOC) split into cohesive
  submodules (`_model_simulate.py`, `_model_readout.py`, `_model_evaluate.py`,
  `_model_tune.py`, `_model_manifest.py`, `_construct_population.py`,
  `_construct_connectivity.py`, `_construct_presets.py`, `_construct_core.py`,
  `_construct_extras.py`) -- both files are now thin re-export aggregators,
  matching `core.py`'s existing pattern. Zero public API surface change
  (`jaxfne.__all__` count unchanged at 256 throughout).
- `_suite2_apply_connectivity`/`_suite2_neuron_population_from_config`/
  `_suite2_default_layer_cell_types` renamed to their general names
  (`_apply_connectivity`/`_neuron_population_from_config`/
  `_default_layer_cell_types`) -- all three were the sole implementation,
  called broadly, with behavior identical across every suite2 flag value (jaxfne-harden rule 10).

## v0.4.7 (2026-07-20)

Internal engineering scorecard: 100/100 (all 10 factors,
`artifacts/developer/release_0_4_7_scorecard.md`). First release published to
GitHub Release / TestPyPI / PyPI since v0.4.5.

### Added
- `homeostatic_ei` emitter: N-generalized cubic-penalty and cross-population
  coupling homeostasis, soft bounds, `bound_mode`, pairwise synaptic HDP,
  wired through `Configuration.set_emitter()`/`Model.simulate()`.
- `experimental_poisson_1d` bridged to `Model.neuron_table()`/`Signals.sources`;
  extended to piecewise (layered) conductivity with an analytic validation target.
- `jax-fem` optional bridge (schema-first, mirrors `JaxleyBridge`).
- `record_weight_trace` opt-out on the HDP kernel and `_pipeline.py`'s
  `compile_step_fn`/`scan_network` path (closes an 80GB-scale OOM at large
  N/step counts; additive, default unchanged).
- First real cross-tool benchmark (jaxfne vs Brian2, matched Izhikevich task),
  independently re-verified.
- Formal HDP barrier-potential equilibrium stability proof; significance
  testing added to the ED9 HDP evidence bundle.

### Fixed
- Dense-connectivity `construct()` OOM at N=100,000 (skips a wasted dense
  (N,N) allocation the suite2 path discards anyway); N=100,000 HDP
  long-duration étude executed end-to-end post-fix (H settles near
  equilibrium, memory stays bounded).
- `step_sdr_transform`/`step_gsdr_transform`/`step_agsdr_transform` docstrings
  corrected — `Model.tune()` never calls these functions.
- Version-alignment: `pyproject.toml`, `jaxfne.__version__`, `mkdocs.yml`, and
  `docs/_generated/version.md` now kept in lockstep (a stale-source gap was
  caught by the release CI's own regression suite this cycle).

### Changed
- `ruff` lint is now a hard CI gate (509 → 0 errors as of 2026-07-14, with
  every per-file suppression individually verified rather than blanket-applied).
- Pre-0.4.7 four-chapter polish (P–S): human docs de-parrot agent jargon; `clamp_truth_gate_metadata` blocks claim escalation on update_metadata/manifest/migrate_schema; dual-ask re-score leak 92 / overall 93.
- Root declutter: contributing guide under `docs/` + `.github/CONTRIBUTING.md`; changelog lives under `docs/reference/changelog.md`.
- API docs export note links [Scope & status](project/scope_and_status.md) instead of repeating gate jargon.
- README: drop "Built for AI agents too" manifesto; quiet Documentation-table link to for_ai_agents (`docs/reference/project/for_ai_agents.md` — repository-internal reference, excluded from the built site); states the Jaxley/jaxfne population-vs-compartment relationship.

### Removed
- Root `SECURITY.md` and `CODE_OF_CONDUCT.md`.

## v0.4.6 (2026-07-12)

**Internal git tag** for the release-readiness polish wave (README/docs community files, citation metadata, scope page, CI coverage, root cleanup). Distribution to GitHub Release / TestPyPI / PyPI stays deferred until Hamm confirms **0.4.7**.

### Added
- `CITATION.cff`; contributing under `docs/reference/contributing.md` + `.github/CONTRIBUTING.md`; changelog under `docs/reference/changelog.md`
- `docs/reference/project/scope_and_status.md`, `docs/reference/project/for_ai_agents.md`, Zenodo wiring guide
- `jaxfne/py.typed`; pytest-cov coverage artifacts in CI

### Changed
- README landing page shortened; Jaxley comparison lives in docs
- Lean `AGENTS.md`; `.legacy/` under `artifacts/legacy/`

### Removed
- Root `CODE_OF_CONDUCT.md`

## v0.4.5 (2026-07-03)

**HDP v2, NeuronalTensor as a first-class circuit representation, full-repo visualization isolation, and a large test/doc alignment pass.** The homeostasis-dependent-plasticity (HDP) kernel gained a real, stability-validated second generation (linear equilibrium controller + safety barrier, per-cell-type drive tuning, wired into `RuntimeConfig`), `NeuronalTensor` became a genuine second build path (Areas × Layers × NeuronTypes × AreaConnections, JSON round-trip, multi-area placement, a bridge into `Configuration`), and every `matplotlib`/`plotly` call in the installable package was consolidated under `jaxfne.vis` (verified zero leakage elsewhere). Alongside the features: all 89 public docs got a real content review against current source (average score 81→91/100, several docs that documented fabricated APIs were rewritten to match reality), the test suite was consolidated toward étude/suite-notebook execution as the primary coverage mechanism, and CI was fixed for real (a pre-existing failure and several stale exclusions were traced and genuinely resolved).

### Added
- **HDP v2** — passive resource income, H-taxed synaptic drain, `hdp_rule` families (`signed_linear`/`signed_quadratic`), a linear equilibrium controller (`K_ctrl`) restoring `H_i` toward 1.0, and an asymmetric safety barrier near `H_min`/`H_max`. Wired into `core.py`'s `RuntimeConfig`/dispatch and exposed via `Configuration.hdp()`. `K_ctrl=5.0` validated as the genuine stability-critical term after root-causing a prior instability (F-017).
- **`NeuronalTensor`** — the canonical `[Areas, AreaConnections]` circuit representation (`Area = [Layers × NeuronTypes, InterConnections]`), with `Pose3D` multi-area 3D placement, `merge_neuronal_tensors`, JSON save/load, and `neuronal_tensor_to_configuration()` bridging it into the existing `construct()`/`simulate()` pipeline. `construct()` now dispatches on input type (`Configuration` or `NeuronalTensor`) transparently. Canonical JSON configs (including `default_macaque_V1`) promoted into `jaxfne/configs/`.
- **`Configuration` declarative verbs** — `.plasticity()`, `.homeostasis()`, `.connectivity()`, `.drive()`, `.optimizer()` record structured intent into metadata for `manifest()`/inspection (none of these affect `simulate()` directly — each is honestly self-documented as declarative-only).
- `jtfne.connect(...)` — model-to-model ensemble operator; `Configuration.connections()` compiles declarative selector rules into real edges at `construct()` time via a mechanism-aware connection compiler.
- `general_sequential_oddball_paradigm` — a backbone for arbitrary sequential-task paradigms (local/global oddball, omission, DMS-style event lists), replacing several one-off paradigm builders.
- 4 new étude notebooks (5, 6, 7, 8), closing the last remaining placeholder (étude 8 — continuous HDP adaptation).
- `cable_filter_tensor` and `csd_tensor` — named, standard pipeline stages for LFP/EEG/MEG and CSD, replacing ad hoc inline math.
- `Synaptic Tensor` — an additive mechanism-correct tau lookup (AMPA/NMDA/GABA-A/GABA-B) usable independent of the recurrent-network path.

### Fixed
- **Visualization isolation completed** — every real `matplotlib`/`plotly` call in `jaxfne/` now lives under `jaxfne/vis/*`; the two remaining references outside it (`export.py`/`tutorial_utils.py`) are lazy imports inside deprecated shims that delegate to `jaxfne.vis.export_figure`, both already carrying `DeprecationWarning`.
- 4 dead-stub `jaxfne.vis` plotting functions (built a figure, plotted nothing, returned `None`) implemented for real.
- HDP JIT cache key now fingerprints all `homeostasis_params` (was silently reusing a stale compiled kernel on some parameter changes); homeostasis diagnostics now correctly forward `w_trace`/`w_final`.
- A real N=2 cell-type edge case, a silent bad-dtype fallthrough (now rejects loudly, with `bfloat16` support added), and several NeuronalTensor↔Configuration bridge fidelity gaps (per-area/per-layer cell-type fractions, `AreaConnection`/`InterConnection` wiring, `PlasticParams.H`/reversal potentials).
- `NeuronalTensor`/`Area` now validate element types at construction (`__post_init__`) — passing the wrong type (e.g. a `Configuration` where an `Area` belongs) raises `TypeError` immediately instead of silently corrupting state.
- CI: removed a stale `--ignore` exclusion for 2 test files that had been broken in May and were later fixed but never re-included; added the `kaleido` dependency (a pre-existing gap, present in every CI run checked back through history); fixed several doc-hygiene lint failures introduced by the doc-alignment pass itself.
- `project_laminar_sources` now defaults to `density_preserving` (was a silent behavior mismatch with its own documentation).

### Changed
- **Test suite consolidated** toward étude/suite-notebook execution as the primary coverage mechanism: of 210 test files reviewed, 2 deleted and 41 slimmed to keep only tests a notebook run can't replace (pure-function invariants, error paths, schema/contract checks); the rest were confirmed to already carry unique value and left untouched.
- **Full documentation review**: all 89 `docs/*.md` files given a real content review against current source (not just a scan) — average score 81→91/100, 88/89 fully resolved. Several `docs/api/*.md` files that documented entirely fabricated dataclass fields/function signatures (up to 65 points below their post-fix score) were rewritten to match reality.
- `pyproject.toml` gained `[project.urls]` (Homepage/Repository/Documentation/Issues/Changelog).

## v0.4.4 (2026-06-21)

**Multi-area études + a real fix to inter-area connectivity.** Études 6 and 7 are implemented (previously placeholders), built on the built-in Izhikevich emitter and the canonical E:I profile. Implementing them surfaced and fixed genuine bugs in the multi-area connectivity path.

### Fixed
- `inter_column_connectivity` now **accumulates** specs instead of overwriting — multiple calls (one per directed projection) all materialize. Previously every call replaced the single metadata key, so `build_multi_area_columns` wired only the last adjacent pair.
- `build_multi_area_columns` wires each adjacent pair in **both directions**: feedforward lo→hi (L2/3 → L4) and genuine top-down feedback hi→lo (L6 → L1/L5). Its `p_feedback` now produces real top-down edges.
- `_interarea_W` layer matching tolerates the merged 5-layer scheme (`"L2/3"`) as well as split `"L2"`/`"L3"` columns, so feedforward from superficial layers wires under the default `DEFAULT_LAYERS`.

### Added
- **Étude 6 — Multi-Area Network**: V1→V2→V4→PFC hierarchy with feedforward + feedback, inter-areal connectivity census, interactive 3D layout, per-area depth rasters, and an async-irregular (κ) gate.
- **Étude 7 — Multi-Trial Spectrolaminar Motif**: multi-trial depth × frequency relative power on a 1k canonical column, with the synchrony (κ) trust gate and the regime-based crossover caveat (oscillatory layers + low κ; N by itself falls short).

## v0.4.3 (2026-06-21)

**Jaxley emitters reach the field stage, plus the flagship Configuration Grammar guide.** A Jaxley Hodgkin–Huxley network can now drive a laminar LFP/CSD readout from a physically meaningful generator — its reconstructed transmembrane ionic current — closing `Emitter → Source → Field → Probe` for the Jaxley bridge. jaxfne is the mathematical backend; the biophysical fidelity of the readout follows the model you provide.

### Added
- `JaxleyBridge.simulate_laminar_field(...)` — run a Jaxley HH model and return `Signals` with a laminar `FieldOutput` (`lfp_proxy`/`csd_proxy`/...). The source is the reconstructed HH ionic current `I_Na + I_K + I_Leak` (from recorded `HH_m/HH_h/HH_n` gating states + channel params), projected via `project_laminar_sources`. `signals.get("lfp_proxy")` and `jaxfne.vis.lfp`/`csd` work directly on the result. Izhikevich/Fire are non-capacitive (zero current) and raise a clear error.
- `normalize_depth` option (default on) min-max rescales the depth axis to `[0, 1]` so arbitrary-scale (µm) Jaxley geometry maps onto the projection's contact span instead of collapsing onto one contact; the raw range is preserved in metadata.
- **Configuration Grammar guide** — the flagship documentation: `Configuration` framed as the compiler whose declarative specification compiles into the Emitter→Source→Field→Probe→Objective→Optimizer→Manifest chain, with each of the eleven sections mapped to its real fluent method and described as a biophysical-specificity dial.
- **Homeostasis guide** — the homeostatic excitability controller (one parameter `k_gain`, `k_gain=0` null), covering both the built-in per-step kernel (`runtime(enable_homeostasis=True, homeostasis_params=...)`, diagnostics via `model.last_homeostasis_diagnostics()`) and the Jaxley outer-loop windowed controller.
- **Bridges API reference** (`api/bridges.md`) — `require_jaxley`/clip shim, `jaxley_to_signals`, and all three `JaxleyBridge` run modes.

## v0.4.2 (2026-06-20)

**Homeostatic numerical stability — hard-bounded, float32-safe emitters.** Enabling the homeostatic mode (one knob, gain `k≈1.0`) keeps each emitter in a stable operating regime AND hard-bounds its state, so a single neuron or simple component can never overflow or underflow in float32. The same mode eliminates hyperactivity and hypoactivity and provides short-term adaptation. Proxy/scaffold gates unchanged.

### Added
- Hard state bounds in the built-in Izhikevich homeostatic kernel (`v_floor`/`v_ceiling`/`u_abs_max`/`syn_abs_max`, tunable via `homeostasis_params`) — set far outside normal dynamics, so they never alter behaviour, only catch overflow/underflow. State stays finite in float32 under any finite (or even `±inf`) input current.
- `JaxleyBridge.simulate_homeostatic(..., current_clip_nA=, strict_finite=)` — the injected current is hard-bounded to keep the implicit solver away from overflow; output finiteness is verified (raises in strict mode rather than silently masking). Metadata records `state_hard_bounded` and `all_finite`.

### Notes
- The bounds are a safety net: in the normal regime the clamps stay inactive.

## v0.4.1 (2026-06-20)

**Jaxley emitters become a first-class path, with tfne homeostasis on top.** Proxy/scaffold gates unchanged.

### Added
- `jaxley_to_signals(module, recordings, dt_ms=...)` — convert a `jaxley.integrate` recordings array `(n_rec, n_time)` to a jaxfne `Signals`, pulling recorded-compartment xyz from `module.nodes` into metadata for downstream projection (exported at the root).
- `JaxleyBridge.simulate(...)` — run a Jaxley model end-to-end (stable `bwd_euler`) and return proxy `Signals` (previously a placeholder).
- `JaxleyBridge.simulate_homeostatic(...)` — outer-loop windowed homeostatic excitability controller around a Jaxley emitter, applying tfne's restoring-bias law `g = clip(k_gain·(target_rate_hz − r), g_min, g_max)` as a per-cell current via grad-safe `data_stimulate`, stitched with continuous state resume. Computational control proxy only (`biological_learning_claim=False`, `mechanism_claim_status="not_claimed"`).
- `hh_jaxley_reference_trace(...)` — real single-compartment Hodgkin–Huxley reference trace (previously a placeholder).
- ED10 release-archive receipt (`scripts/ed10_release_archive_receipt.py`) — binds release identity + truth gates to content hashes of the upstream evidence bundle (ED9), then self-hashes.

### Fixed
- `require_jaxley()` lazily installs a backward-compatible `jnp.clip(a_min=/a_max=)` shim so Jaxley (≤0.13) channel emitters integrate on current JAX (the shim self-disables when Jaxley adopts `min=/max=`). Metadata records `jax_clip_compat_installed`.

### Changed
- `jaxley` optional-dependency extra floored to `>=0.13.0` (tested version).
- CI now installs the `jaxley` extra so the Jaxley integration is exercised (drift-tested) on every push.

## v0.4.0 (2026-06-18)

**Fluent Configuration grammar + proxy-only probe vocabulary.**

### Added
- `Configuration.geometry(layer_thickness=...)` — declare laminar geometry from per-layer thickness (normalized to cumulative z-intervals).
- `Configuration.population(N, neurons={...})` — per-layer neuron budget decoupled from thickness (largest-remainder allocation; one `N` per area).
- Real inter-area edge wiring in `Configuration.inter_column_connectivity(...)`: materializes cross-area synapses with anatomical routing (feedforward L2/3→L4, feedback L6→L1/L5) and an explicit `layer_to_layer_map` override.

### Changed (breaking)
- The `*_like` probe vocabulary (`lfp_like`/`csd_like`/`eeg_like`/`meg_like`) is **fully retired with no aliases**. Use `*_proxy` names only; signal access and probe declarations reject `*_like` with a clear pointer to the `*_proxy` name.

### Fixed
- CI workflow `scope:`→`strategy:` (matrix jobs now run); retired-term doc guard; mkdocs strict-build links.
- Updated all tutorial notebooks to execute against the current API.

### Scope
- Outputs remain proxy readouts (`field_solver_status=linear_solver`, `physical_amplitude_calibrated=false`). No scientific-claim escalation.

## Earlier releases (v0.3.42 -- v0.2.0, 2026-04 -- 2026-06)

Condensed history: public context hardening (v0.3.42), JAX kernel ports including spectral/STDP/connectivity helpers (v0.3.41), device-flexibility and hardening (v0.3.40), stable packaging consolidation v0.3.37--v0.3.39, multi-area laminar workshop and cylindric scaffold/spectrolaminar features (v0.3.26--v0.3.24), Etude 1 completion (v0.3.21), field-proxy boundary and sharding/dtype improvements (v0.3.19--v0.3.17), and initial stable proxy operators/docs infrastructure (v0.2.3--v0.2.0). Full per-release notes preserved in git history; no API or scientific claim changes beyond those summarized.

Reference: see git log and GitHub Releases for verbatim per-version notes.
