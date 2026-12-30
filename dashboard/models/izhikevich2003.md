## Question

Does jaxfne's existing Izhikevich kernel reproduce the paper's single-cell firing patterns (Fig. 2) and the 1000-cell network rhythm (Fig. 3)? The port spec is `artifacts/etudes/papers/izhikevich2003/PORT_SPEC.md`.

## Formulation

$$\frac{dv}{dt} = 0.04v^2 + 5v + 140 - u + I, \qquad \frac{du}{dt} = a(bv - u)$$

At $v \ge 30$ mV: $v \leftarrow c$, $u \leftarrow u + d$.

| Preset | Pattern | $a$ | $b$ | $c$ | $d$ | Drive |
|---|---|---|---|---|---|---|
| `E_RS` | regular spiking | 0.02 | 0.20 | −65 | 8 | 5.0 |
| `PV_FS` | fast spiking | 0.10 | 0.20 | −65 | 2 | 3.0 |
| `SST_LTS` | low-threshold spiking | 0.02 | 0.25 | −65 | 2 | 3.5 |
| `VIP_IS` | intrinsic spiking / bursting | 0.02 | −0.10 | −55 | 6 | 3.0 |

## Implementation

The scored arm is the existing dense kernel `jaxfne.emitters.simulate_eig_izhikevich` with
per-cell $a, b, c, d$ arrays (`PORT_SPEC.md`); a NumPy transcription of the paper's program is the
reference arm. The table above lists the library's cell-type presets (`jaxfne/presets.py`,
`CELL_TYPE_PRESETS`), which the module labels metadata only, with no biological calibration or
empirical validation; drives are in native current units.

## Results

The signed run fails three of twelve criteria: the fast-spiking cell adapts more than the limit (ISI ratio
1.857 against 1.2), the resonator fires one spike where none is expected, and the network's median ISI CV is
0.40 to 0.41 against a band of 0.6 to 1.5. The network passes rate (8.48 to 8.83 Hz), alpha and gamma peaks
(`artifacts/etudes/papers/izhikevich2003/RESULT_P3.md`). The same network through the public API passes
its checks on five seeds, with the CV criterion still failing as a paper claim (`RESULT_P6.md`). Post hoc readings of the two failing cell types pass and
count as partial.

## Deviations and limitations

- The preset table is library metadata; the scored runs use the cell parameters of the paper's Fig. 2.
- `VIP_IS` does not appear in the paper, and its `source` field says so
  (`artifacts/etudes/papers/izhikevich2003/SOURCE_P1.md`).
- The mapping of patterns to PV, SST and VIP interneurons is the library's labelling.
- Of Fig. 1 only the model traces are scored (`fig1/RESULT_fig1.md`); the recorded neurons are not published and not
  compared. The efficiency claim at 1 ms resolution is not run. Under the post-transient recovery
  (`fig1/recovery/RESULT_fig1_fs_recovery.md`, independently reviewed `ACCEPT WITH CAVEATS`), `1 FS`
  reads `recovery pass (minimal)` after skipping the first 3 onset ISIs with the same parameters,
  beside the strict full-window `fail` (`isi_ratio = 1.857`).

## Reproduce

```
python artifacts/etudes/papers/izhikevich2003/core/run_izh_core.py scored --seeds 2 3 4 5 6 --t-s 10.2 --signed --out <folder>
```

The signed command and its receipt are described in `RESULT_P6.md`.
