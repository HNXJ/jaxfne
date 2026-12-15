## Question

Does a spiking predictive-coding microcircuit (`N_TOTAL = 1,320`, four cortical layers across two tone columns `A` and `B`, delay-line working memory `M`, and calcium-gated NMDA-dependent plasticity) reproduce mismatch negativity (MMN), omission responses, alternating/local-global violations, and predictive-vs-habituation contrasts from Wacongne, Changeux & Dehaene (2012)?

## Formulation

Izhikevich spiking neurons (`dt = 0.5 ms`) with AMPA, GABA, and voltage-dependent Mg2+-blocked NMDA conductances, synfire delay-line memory (`100` groups, `~360 ms` span), and calcium-gated `M -> P` STDP/LTD. Three explicit parameter modifications (`tone_amp = 5.0`, `nmda_dp_scale = 5.0`, `ca_scale = 3.5`) and two equation sign fixes (`m04-m06`, `m08`) are required relative to literal text values.

## Implementation & Interactive Notebook

- Standalone JAX implementation: `artifacts/etudes/papers/wacongne2012/wacongne2012_api.py`
- Public-API `P6` qualification: `artifacts/etudes/papers/wacongne2012/p6/run_p6_public_api.py`
- Interactive notebook: [wacongne-2012.html](../notebooks/wacongne-2012.html)

## Status

Class: `mixed`.

- **Historical mechanistic reconstruction (`v0.5.15`, `RESULT_P3.md`):** Reproduces delay-line jitter (`C2`), oddball `10%/20%/30%` scaling (`V1`), NMDA blockade (`89.7%` reduction), learned `M -> P` weights around `~200 ms` (`V2`), local-global violation (`V4`), omission (`V5`, `n=8`), and duration-dependent omission (`V6`) under one frozen `WacongneConfig`. Fails on literal unscaled `L0` (`V0`), the secondary `400 ms` weight peak, and Fig. 9 (`AA < AB` reversal).
- **Prospective `P6` qualification (`v0.5.16`, `RESULT_P6.md`, fresh seeds `100..102`):** `3/3` public-API `construct()`/`simulate()` checks pass (`RS`, `FS`, `200`-cell `E/I`) and `V1-ODDBALL` passes all 3 seeds; `V3-ALT` (`+0.61 Hz` mean after `620564a9` `alt_idx` fix) and `V5-OMISSION` (`+0.37 Hz` mean `P_B`, `-9.10 Hz` `D_B`) fail the strict per-seed check, while `V7-FIG9-NEG` and `V0-LITERAL-L0` remain failed as expected.
