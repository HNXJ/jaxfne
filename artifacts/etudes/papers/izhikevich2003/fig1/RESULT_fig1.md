# Izhikevich 2003 Fig. 1 (model traces only): result

Criteria: `PREREG_fig1.md` (**draft, not owner-signed; pinned and committed at `779cc3de0463f15a83dbd0d68d8297f09dc7ecbd` before the run**).
Script: `run_fig1.py` · Receipt: `scores/fig1_score.json` · Backend: CPU (`float32`, `dt_ms = 0.1`, `I = 10.0`, `3200` steps). `run_fig1.py` differs in two ways from the version at `779cc3de`, the commit named in the receipt: one loading helper is written out inline (since `e461675f`, which added the receipt), and the repository root is put on the import path at the top of the file (added after the run). The constants and criteria are unchanged.
Option A ruling (`artifacts/etudes/meta/VERDICT_SCALE.md`, HN `2026-12-25`): all three rows (`1 RS`, `1 IB`, `1 FS`) remain in the inventory and **only the model trace is scored**; the rat motor-cortex recordings are unpublished and not compared.

**Known outcomes.** The three primary runs use the kernel, parameters, step and rules of the signed Fig. 2 runs `C1`, `C2` and `C4` and give the same numbers, so their outcomes were known when these criteria were written. They place the Fig. 1 panels on the scale; they are no new evidence.

## Primary outcomes (`I = 10.0`)

| Panel | Criterion | Verdict | n_spikes | rate (Hz) | isi_ratio | Other | Panel status |
|---|---|---|---|---|---|---|---|
| `1 RS` | `F1-RS` (`eval_c1`) | **pass** | 8 | 26.67 | 2.534 | `isi_cv = 0.232` | **`partial`** |
| `1 IB` | `F1-IB` (`eval_c2`) | **pass** | 11 | 36.67 | 13.167 | `initial_burst = true`, `tail_n_spikes = 8` | **`partial`** |
| `1 FS` | `F1-FS` (`eval_c4`) | **fail** | 40 | 133.33 | 1.857 | `isi_cv = 0.084` (`isi_ratio > 1.2`) | **`fail`**; shown as `recovery open`, because article and code are public (`VERDICT_SCALE.md`) |

`1 RS` and `1 IB` are capped at **`partial`** (never `pass`) as pre-declared in `PREREG_fig1.md`: the rat motor-cortex recording is unpublished/uncompared, the Fig. 1 step amplitude is unstated in the article (`I = 10.0` is taken from Fig. 2), and the criteria are unsigned.

## Negative controls (all failed as required)

| Control | Target | Perturbation | Verdict | n_spikes | Key metric |
|---|---|---|---|---|---|
| `K1-RS` | `F1-RS` | `I = 0.0` | fail | 0 | — |
| `K1-IB` | `F1-IB` | `I = 0.0` | fail | 0 | `initial_burst = false` |
| `K1-FS` | `F1-FS` | `I = 0.0` | fail | 0 | — |
| `K2-RS` | `F1-RS` | `a = 0.0, d = 0.0` at `I = 10.0` | fail | 96 | `isi_ratio = 1.0`, `isi_cv = 0.0` |
| `K2-IB` | `F1-IB` | `c = -65.0, d = 8.0` at `I = 10.0` | fail | 8 | `initial_burst = false`, `tail_n_spikes = 0` |
| `K2-FS` | `F1-FS` | `I = 1.0` | fail | 0 | — |

`K2-FS` gives no spikes, so it tests the same thing as `K1-FS`.

## Unscored diagnostics

### Post-transient FS diagnostic (`I = 10.0`)

First four ISIs: `[4.2, 5.8, 7.2, 7.6] ms`. Dropping the first 3 ISIs (36 tail ISIs remaining) yields `tail_isi_ratio = 1.026 <= 1.2`. The strict `F1-FS` failure comes from the onset transient, matching `DIAGNOSTIC_P3.md` for `2 FS`.

### Step-current sensitivity sweep (`I in [5.0, 7.5, 10.0, 14.0, 20.0]`)

| `I` | `RS` (`eval_c1`) | `IB` (`eval_c2`) | `FS` (`eval_c4`) |
|---|---|---|---|
| `5.0` | fail (`n=4`, `ratio=1.123`) | pass (`n=5`, `tail=3`) | fail (`n=14`, `rate=46.67 < 50`, `ratio=1.131`) |
| `7.5` | fail (`n=6`, `ratio=1.448`) | pass (`n=8`, `tail=6`) | fail (`n=26`, `rate=86.67`, `ratio=1.725`) |
| `10.0` | pass (`n=8`, `ratio=2.534`) | pass (`n=11`, `tail=8`) | fail (`n=40`, `rate=133.33`, `ratio=1.857`) |
| `14.0` | pass (`n=11`, `ratio=6.936`) | fail (`n=20`, `tail=16`) | fail (`n=62`, `rate=206.67`, `ratio=1.690`) |
| `20.0` | pass (`n=15`, `ratio=8.556`) | fail (`n=28`, `tail=22`) | fail (`n=92`, `rate=306.67`, `ratio=1.571`) |

### `float64` verification (`jax_enable_x64 = True`, `I = 10.0`)

| Criterion | `float32` verdict | `float64` verdict | `n_spikes` (f32 / f64) | `isi_ratio` (f32 / f64) |
|---|---|---|---|---|
| `F1-RS` | pass | pass | 8 / 8 | 2.5337 / 2.5337 |
| `F1-IB` | pass | pass | 11 / 11 | 13.1667 / 13.1667 |
| `F1-FS` | fail | fail | 40 / 40 | 1.8571 / 1.8095 |
