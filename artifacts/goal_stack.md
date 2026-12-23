# goal stack

Top = current focus. Goals here are what Hamm said; agents propose edits in `p-jaxfne`. The
0.5.x programme goals stay in `todo_stack.md` ("Goals in plain words").

- G-0 be able to submit the jaxfne paper to arXiv: 8 main and 16 supplementary figures, checklist C1-C12 at 100/100 (Hamm 2026-10-25, ref cap lifted 2026-10-28). Held by: `artifacts/programme/design/plans/arxiv_paper_plan.md`; every paper task names its figure or checklist item.
- G-1 be able to read every jaxfne release as tables generated from changelog fragments, claim-checked (Hamm 2026-10-12). Held by: `python scripts/release_body.py --tag <next> --check` PASS (`tests/test_release_body_script.py`).
- G-2 be able to run CAMINOS Fig. 1 through the jaxfne API within the port's tolerance (Hamm 2026-10-12: build the features, then P6). Held by: P6 v2 PASS (`artifacts/etudes/papers/caminos/RESULT_P6.md`).
- G-3 be able to hand `jnwb` a jaxfne simulation with known lag and spectrum as a test fixture (Hamm 2026-10-12, `204dfdaa`; fixture work moved to `jnwb` `T-11`, `2026-11-25`). Held by: the recovery test in `jnwb` `tests/`.
- G-4 be able to see every scored replication at https://hnxj.github.io/jaxfne/dashboard/, published on `main` push (Hamm 2026-11-28). Held by: `python scripts/build_dashboard_data.py --check`, `python scripts/generate_replications_page.py --check`, and `.github/workflows/dashboard.yml`.
- G-5 be able to reuse one `jit` `Model` across supported configurations and routes and match a fresh `Model` under declared numerical equivalence (0.5.11, Hamm 2026-12-03). Held by: parameter-walk & compile-cache tests over `Simulation` and `RuntimeConfig` (`tests/test_jit_cache_call_values.py`, `tests/test_consumption_gate_055.py`).
- G-6 be able to add a release's records without a file-budget emergency (0.5.11, Hamm 2026-12-03). Held by: `git ls-files` at most `budget_files - 160` (`2828`) ahead of `task-b2gpu` (`132` GPU receipts).
- G-7 keep jaxfne documentation scoped strictly to `0.5.10+` work and relocate pre-`0.5.10` / historical archive material to `jaxfne-research`, keeping `jaxfne` clean while preserving frozen evidence and reproducibility (`0.5.18+`, Hamm 2026-12-17). Held by: `docs/` & `mkdocs.yml` free of pre-`0.5.10` archive pages (`docs/archive/`, `docs/reference/releases/v0.2.*`–`v0.3.*`), relocated archives indexed in `jaxfne-research`, `mkdocs build --strict` PASS, `check_record_integrity.py --check` PASS, and `git ls-files` well below `G-6` budget.
