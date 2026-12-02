# Workspace Hygiene Verification Receipt — 2026-12-02

Verified consolidation of local clones across writable `/mnt/` drives (`/mnt/d`, `/mnt/e`, `/mnt/f`, `/mnt/h`), `jarness` workspace registry reconciliation, path-dependency checks, and preservation of repository state.

## 1. Git Worktree Integrity

| Path | Role / Type | Verification Result |
|---|---|---|
| `/mnt/e/repos/jaxfne` | Active JaxFNE clone | `dev@ad2521e5`, clean (`dirty=0`), remote branch debt `0` (`dev`, `gh-pages`, `main` only). |
| `/mnt/e/repos/_wt/jaxfne/_temp_gpures` | Active linked worktree | `git rev-parse --git-common-dir` -> `/mnt/e/repos/jaxfne/.git`, detached `06a1b807`, `dirty=0`. |
| `/mnt/d/repos/_jynx_from_c_k72` .. `k77` | 5 relocated `jynx` full `.git/` clones | `--git-common-dir` -> `.git`; pre-existing Windows alternate path `E:/repos/jynx/.../.git/objects` in `.git/objects/info/alternates` fails bare `git status` on Linux without `GIT_ALTERNATE_OBJECT_DIRECTORIES=/mnt/d/repos/jynx/.git/objects`. Checked with that env var: all 5 dirty/staged files are preserved intact (`k72`: 8 (`6 M, 2 A`); `k73`: 7 (`6 M, 1 A`); `k74`: 5 (`4 M, 1 A`); `k75`: 2 (`1 M, 1 ??`); `k77`: 3 (`2 M, 1 A`)). |
| `/mnt/d/repos/_jaxfne_bd37s`, `_jaxfne_temp_onum`, `_jaxfne_temp_rc0510`, `_pytest_wt`, `_pytest_wt_2`, `/mnt/e/repos/_ocma_temp_t37red` | 6 renamed linked worktrees (from `_unknown/`) | All 6 already carried pre-existing Windows-path `gitdir:` pointers (`E:/repos/...`, `D:/tmp/...`, `D:\tmp\...`) failing Linux resolution before the rename (`state.md` previously noted `_temp_jaxfne_bd37s` prunable). Not rewritten to Linux `/mnt/` paths and never pruned (`git worktree prune` not run). |
| `/mnt/e/repos/_jnwb_temp_dev`, `/mnt/e/repos/_wt/_jaxfne_059_src`, `/mnt/e/repos/_wt/_jaxfne_059_site` | 3 non-git directories | No `.git` metadata; intact after rename. |

## 2. Workspace Registry Reconciliation (`jarness`)

- Updated `/home/hamm/workspace/dev/jarness/info/workspaces.toml` (`Goal: G-7`, committed & pushed on `jarness@dev` at `c090512af6d8a9265cf66aad591931a1da09dfc2`):
  - `jomission`: `D:/jomission` -> `D:/repos/jomission` (`/mnt/d/repos/jomission` verified at `228936e`).
  - `jomission-cowork`: `D:/cowork/jomission` -> `D:/repos/_jomission_clone_2` (`/mnt/d/repos/_jomission_clone_2` verified at `fd92238`).
  - `wavemaps-jnwb`: `D:/cowork/wavemaps-jnwb` -> `D:/repos/_wavemaps-jnwb_clone` (`/mnt/d/repos/_wavemaps-jnwb_clone` verified at `ed423cf`).
  - `jaxfne`: kept owner home `path = "D:/repos/jaxfne"` (`e0160dfc`), updated `note` to reflect active `dev` work and `~/.venvs/jaxfne` on `E:/repos/jaxfne` with `_temp_gpures` remaining (`_temp_gpund` gone).
- Gates on `jarness@c090512`: `harness/lint.py` exit `0` (`0` findings across all 9 gates), `harness/ws.py check` exit `0` (`0` errors on `vlix`), `artifacts_check.py .` `VERDICT: ACCEPT`, pytest `942 passed, 4 skipped, 856 subtests passed in 117.97s`, non-writer `research` review `VERDICT: ACCEPT`. `info/hosts/vlix.md` matches (`/mnt/<letter>/repos/<repo>`).

## 3. Path Dependencies & Live Runtime Check

- **Editable installs (`/home/hamm/.venvs/*`):**
  - `/home/hamm/.venvs/jaxfne` -> `/mnt/e/repos/jaxfne` (exists)
  - `/home/hamm/.venvs/jnwb` -> `/mnt/e/repos/jnwb` (exists)
  - `/home/hamm/.venvs/jomission058` -> `/mnt/d/repos/_jomission_clone_2` (exists)
- **Agent config & state files:** `grep` over `~/.claude/rules/`, `~/.claude/CLAUDE.md`, `~/.gemini/GEMINI.md`, and `jarness/info/` found 0 references to removed/renamed paths. Only historical receipt/worktree lines remain in `jaxfne/artifacts/state.md` and `todo_stack.md`.
- **Running processes:** `ps aux` found 0 processes referencing old paths.

## 4. Repository Preservation Inventory (14 Moved/Renamed, 4 Empty Removed, 0 Deleted)

| New Path | Old Path | HEAD / Branch / State |
|---|---|---|
| `/mnt/d/repos/_jynx_from_c_k72` | `/mnt/d/from_c_2026-11-11/workspace/k72` | `7ee39ff` (detached), `dev`, `6 M, 2 A` (via `GIT_ALTERNATE_OBJECT_DIRECTORIES`) |
| `/mnt/d/repos/_jynx_from_c_k73` | `/mnt/d/from_c_2026-11-11/workspace/k73` | `7ee39ff` (detached), `dev`, `6 M, 1 A` (via `GIT_ALTERNATE_OBJECT_DIRECTORIES`) |
| `/mnt/d/repos/_jynx_from_c_k74` | `/mnt/d/from_c_2026-11-11/workspace/k74` | `04b5d2b` (detached), `dev`, `4 M, 1 A` (via `GIT_ALTERNATE_OBJECT_DIRECTORIES`) |
| `/mnt/d/repos/_jynx_from_c_k75` | `/mnt/d/from_c_2026-11-11/workspace/k75` | `04b5d2b` (detached), `dev`, `1 M, 1 ??` (via `GIT_ALTERNATE_OBJECT_DIRECTORIES`) |
| `/mnt/d/repos/_jynx_from_c_k77` | `/mnt/d/from_c_2026-11-11/workspace/k77` | `465e240` (`_temp_k77-dispatch`), `dev`, `2 M, 1 A` (via `GIT_ALTERNATE_OBJECT_DIRECTORIES`) |
| `/mnt/d/repos/_jaxfne_bd37s` | `/mnt/d/repos/_unknown/_temp_jaxfne_bd37s` | `jaxfne` tree intact (Windows-path worktree pointer) |
| `/mnt/d/repos/_jaxfne_temp_onum` | `/mnt/d/repos/_unknown/_temp_onum` | `jaxfne` tree intact (Windows-path worktree pointer) |
| `/mnt/d/repos/_jaxfne_temp_rc0510` | `/mnt/d/repos/_unknown/_temp_rc0510` | `jaxfne` tree intact (Windows-path worktree pointer) |
| `/mnt/d/repos/_pytest_wt` | `/mnt/d/repos/_unknown/wt` | pytest fixture worktree (Windows-path pointer) |
| `/mnt/d/repos/_pytest_wt_2` | `/mnt/d/repos/_unknown/wt_2` | pytest fixture worktree (Windows-path pointer) |
| `/mnt/e/repos/_jnwb_temp_dev` | `/mnt/e/repos/_temp_jnwb-dev` | `jnwb` source copy (no `.git`, 16 non-hidden top entries intact) |
| `/mnt/e/repos/_ocma_temp_t37red` | `/mnt/e/repos/_unknown/_temp_ocma_t37red` | `ocma` worktree intact (`f532dc6f` detached in `ocma` admin) |
| `/mnt/e/repos/_wt/_jaxfne_059_src` | `/mnt/e/repos/_wt/_temp_jaxfne059_src` | `jaxfne` source copy (no `.git`, 14 non-hidden top entries intact) |
| `/mnt/e/repos/_wt/_jaxfne_059_site` | `/mnt/e/repos/_wt/jaxfne-0.5.9-site` | `jaxfne/` site export folder (no `.git`) |

Verified-empty directories removed via `rmdir`: `/mnt/d/repos/_unknown`, `/mnt/e/repos/_unknown`, `/mnt/e/repos/_tmp_c8`, `/mnt/f/repos/_unknown`. Non-hidden counts (`ls -1`) in `/mnt/*/repos/`: `D:` 330, `E:` 71, `F:` 8, `H:` 0.

## 5. Inventory Scan Scope & Boundaries

- **Scanned writable mounts:** `/mnt/d`, `/mnt/e`, `/mnt/f`, `/mnt/h` via unbounded-depth pruned `find` for `.git`.
- **Result outside `repos/`:** **0** live/non-archive `.git` entries remain outside `/mnt/<drive>/repos/`.
- **Explicit exclusions:**
  - Read-only NTFS mounts: `/mnt/c` (OS), `/mnt/i` (spare2), `/mnt/k` (analysis2).
  - System/runtime/venv/pytest/repo trees: `$RECYCLE.BIN`, `System Volume Information`, `nwb-omission`, `nwb`, `pytest_temp`, `venvs`, `venv_*`, `.venv`, `node_modules`, `warehouse`, `vm`, `wsl`, `ubuntu-usb`, `backup_C_2026-11-20`, `repos`.
  - Cold backup/salvage snapshots verified read-only archives on `D:`/`F:`: `from_c_2026-11-11/Users/...` (opencode pytest fixtures & old `workspace/k72..k77` copies moved out), `/mnt/f/migrate/`, `/mnt/f/repo_salvage_2026-11-10/`, `/mnt/f/omission_salvage_2026-11-10/`, `/mnt/f/archive/`, `/mnt/f/omission-archive/`.
