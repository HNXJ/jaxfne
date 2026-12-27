# Izhikevich 2003 Fig. 1 (model traces only): criteria

**DRAFT, NOT OWNER-SIGNED; criteria written before any Fig. 1 run** per HN's `2026-12-25` Option A ruling (`artifacts/etudes/meta/VERDICT_SCALE.md`, recorded from `panel_3v1/OWNER_QUESTION_fig1.md`).

## Scope

Fig. 1 of Izhikevich (2003, *IEEE Trans Neural Netw* 14(6):1569–1572, p. 1569) has three rows (`1 RS`, `1 IB`, `1 FS`), each showing a rat motor-cortex recording on the left (unpublished, not compared) and a model trace on the right with the Fig. 2 parameters:

| Panel | Type | a | b | c | d |
|---|---|---|---|---|---|
| `1 RS` | RS | 0.02 | 0.2 | -65 | 8 |
| `1 IB` | IB | 0.02 | 0.2 | -55 | 4 |
| `1 FS` | FS | 0.1 | 0.2 | -65 | 2 |

Under Option A, all three rows stay in the inventory and **only the model trace is scored**.

## Simulation settings

- Kernel: `jaxfne.emitters.simulate_eig_izhikevich` (through `run_izh.py` `run_single_cell`).
- Grid: `dt_ms = 0.1`, `dtype = "float32"`, CPU, `noise_scale = 0.0`, `W = 0`.
- Initial state: resting fixed point `v*(b)`, `u0 = b * v*(b)` at `I = 0`.
- Schedule: `10 ms` at `I = 0.0`, then `310 ms` at DC step `I` (`3200` steps total; `event_row = 100`).
- Primary step amplitude: `I = 10.0` (the Fig. 2 step, because Fig. 1 draws a DC step without stating a numerical value).

## Primary criteria (exact signed v7 rules from `run_izh.py`)

| Criterion | Panel | Rule | Source |
|---|---|---|---|
| `F1-RS` | `1 RS` | `eval_c1`: `n_spikes >= 4` and `isi_ratio >= 1.5` | `PREREG_P3.md` signed v7 (`C1`) |
| `F1-IB` | `1 IB` | `eval_c2`: `c2_burst_then_tail` (initial burst followed by tonic tail spikes) | `PREREG_P3.md` signed v7 (`C2`) |
| `F1-FS` | `1 FS` | `eval_c4`: `rate_hz >= 50.0` and `isi_ratio <= 1.2` over all post-onset spikes | `PREREG_P3.md` signed v7 (`C4`) |

## Panel status mapping (fixed before the run)

- If a panel's primary criterion passes at `I = 10.0` **and** its negative controls fail as required, the panel status is **`partial`** (capped below `pass` because the rat motor-cortex recording is unpublished/uncompared, the Fig. 1 step current is unstated in the article, and these criteria are unsigned — matching panel `3 v1(t)`).
- If the primary criterion fails at `I = 10.0`, the panel status is **`fail`**.

## Negative controls (each must fail its target criterion)

| Control | Perturbation | Target |
|---|---|---|
| `K1-RS`, `K1-IB`, `K1-FS` | Zero step (`I = 0.0` throughout) | `F1-RS`, `F1-IB`, `F1-FS` |
| `K2-RS` | Ablate adaptation (`a = 0.0, d = 0.0`) on RS at `I = 10.0` | `F1-RS` |
| `K2-IB` | Replace IB reset with RS reset (`c = -65.0, d = 8.0`) at `I = 10.0` | `F1-IB` |
| `K2-FS` | Low step (`I = 1.0`) on FS | `F1-FS` |

## Unscored diagnostics (reported beside the strict verdict, never changing it)

- Sensitivity sweep over `I in [5.0, 7.5, 10.0, 14.0, 20.0]` for RS, IB, and FS.
- `float64` verification (`jax_enable_x64 = True`) at `I = 10.0` for RS, IB, and FS.
- Post-transient FS steady-state `isi_ratio` (dropping the first 3 ISIs, mirroring `DIAGNOSTIC_P3.md`).
