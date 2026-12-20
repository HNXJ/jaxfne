# Jansen-Rit on the Configuration route — design proposal (UNAPPROVED, no code)

Status: proposal for Hamm, 2026-12-20. Closes `JR-P6-API-CONFIG` (`artifacts/etudes/papers/jansenrit1995/p6/RESULT_P6.md`) under `task-0518-reps` (`O-0518-REPS`). Nothing below is implemented.

## Gap

`jaxfne.Configuration().emitter(family="jansen_rit")` is refused (`_SUPPORTED_EMITTER_FAMILIES = {izhikevich, homeostatic_ei, adex, adex2comp, hh}`, `jaxfne/_construct_core.py:532`). The kernel `jaxfne/emitters_jansen_rit.py` is function-level only (`simulate_jansen_rit(A,B,a,b,C1..C4,e0,v0,r,dt,n_steps,drive) -> {"y": (n,6), "eeg": (n,)}`; RK4, zero initial state, no random state).

## Why neither precedent fits as is

- `rate` (and `lif`/`adex`) run on a bridge population of neurons and a signed edge list. A JR column is three populations whose six states are per-synapse second-order PSPs (`y0` pyramidal→interneuron PSP, `y1` EPSP and `y2` IPSP at the pyramidal cell), not per-population rates; the `rate` kernel is first-order per unit, so reuse would change the mathematics.
- `hh` (`_construct_hh.py`, 370 lines) is the footprint reference: a Configuration-route family with its own construct module, its own `_simulate_*` path and refusals. JR is the same shape of work.

## Options

| | What | Cost | Closes the gap | Risk |
|---|---|---|---|---|
| A (recommended) | New family `jansen_rit` on the Configuration route (construct module, simulate path, refusals, walk-table entries, tests) | ~600-800 lines code+tests, 2 review loops | Yes: `Configuration → construct → simulate` reproduces the P3/P6 numbers | public-surface additions (errors index, docs, skill sync) |
| B | Declare function-level the supported surface; rewrite `JR-P6-API-CONFIG` as "by design, not a Configuration emitter" and add a docs page | ~1 doc change | Bounded, not resolved | leaves the `Configuration` grammar without a neural-mass family |
| C | Express JR as a network of `rate` units | n/a | No | wrong equations (per-synapse second-order states) |

## Proposed design for A

1. **Unit.** One network unit = one JR column. `network(name, n=N, cell_types={"column": 1.0})` gives `N` independent columns (no inter-column coupling in v1; `.connections()` is refused by name as unconsumed).
2. **Parameters.** `.emitter(family="jansen_rit", A, B, a, b, C, e0, v0, r)` with `C` expanded by the paper's ratios (`C1=C, C2=0.8C, C3=C4=0.25C`) unless `C1..C4` are given; defaults = the paper's standard set already pinned in `artifacts/etudes/papers/jansenrit1995/run_jr_fig3.py::STANDARD`. All checks reuse `check_jansen_rit_params`; unknown keys are refused.
3. **Input p(t).** Stationary input declared on the emitter: `drive={"kind": "uniform", "low": 120, "high": 320, "hold_ms": 2.0}` (the input of `run_jr_fig3.py`; the 2 ms hold is the P6 run's `hold_s=0.002`, and the paper's hold is unknown per that file's docstring), seeded by `Simulation.seed` through the same `numpy.random.default_rng(seed)` draw as `run_jr_fig3.drive`, so route output equals the function-level run bit-for-bit. `Simulation.poisson_drive`, `background_noise`, `gaussian_drive`, `paradigm`, `silence`, `replace`, `edge_gain`, `source_feedback`, continuation: refused by name. Alternative (new `Simulation.drive` field) costs a schema/hash/doc change and is not proposed for v1.
4. **Outputs.** Following the `rate` precedent: `V_m = y1 - y2` (EEG-like proxy, mV, shape `(n_steps, N)`), `spikes` all-False, `sources=None`, `field=None`, metadata `emitter_family="jansen_rit"`, `not_recorded=["sources","field","y"]`, `physical_amplitude_calibrated=False`, and a proxy label for the EEG-like readout. The six-state trajectory is not recorded in v1 (P3 scoring uses `eeg` only).
5. **Time and precision.** `dt` converted from `dt_ms` to seconds for the kernel (`a`, `b` in 1/s). `RuntimeConfig(dtype="float64")` honoured only when x64 is enabled; the realized dtype is reported in `metadata["runtime"]` (P3 ran float64).
6. **Every public `Model` method** gets a walk-table entry (`tests/test_adex_route.py` pattern: result checked, or refusal naming the method).

## Acceptance (all must pass)

- T1: route `V_m` equals `simulate_jansen_rit(...)["eeg"]` bit-for-bit for the same drive (x64), all 6 `C` values of Fig. 3.
- T2: P3 scorer on route output for seeds 100, 101 equals the function-level scores; `JR-P6-API-CONFIG` flips from GAP to PASS in a re-run of `p6/run_p6_public_api.py` (P3/P6 receipts stay preserved, new receipt beside them).
- T3: planted refusals (each refused field, `.connections()`, `kind`/key typos) fail by name; a mutation that drops the `0.8` ratio or the 2 ms hold turns T1 red.
- T4: walk table complete; `generate_errors_index.py --check`, API/docs parity tests, `check_replications.py --check` pass; broad gate shows no new failures against the baseline.
- Review: non-writer reviewer ACCEPT before any push to `dev`.

## Decisions for Hamm

1. A (register) or B (bound)? Recommendation: A.
2. Input location: emitter-declared `drive` (recommended) or a new `Simulation` field.
3. EEG-like output rides `V_m` per the `rate` precedent (recommended) or a dedicated `Signals` channel.
4. v1 = independent columns only (recommended) or include a coupling edge between columns now.
