# Owner question: do the Fig. 1 recordings leave the inventory, as Destexhe panel 12A did?

For HN. Written 2026-12-23. `dashboard/sources.json` is unchanged.

## Question

Should panels `1 RS`, `1 IB`, `1 FS` be moved to `excluded`?

## Evidence

- Fig. 1 (author's `spikes.pdf`, p. 1569, page rendered and read 2026-12-23): each of the three rows
  has **two** traces, "Rat's motor cortex" on the left and "Model" on the right. A dc step is drawn
  under the FS row, without a value.
- Caption: the model reproduces the firing patterns "of neurons recorded from the rat's motor
  cortex. Data are kindly shared by N. Desai, model parameters as in Fig. 2."
- Destexhe 2009 `12A` is excluded with the reason "in vivo recording, no model output"
  (`dashboard/sources.json`; in the file since 43c5f1cb). That panel holds a recording only.
- So the 12A reason covers the left half of each Fig. 1 row, not the row. The inventory has one
  entry per row, and the recordings are not entries of their own.
- Not stated in the article: the current for Fig. 1 ($I = 10$ is given for Fig. 2 only). The
  recordings are not part of the article as data.

## Options

| Option | Denominator | Score now | `3 v1(t)` partial (proposed) | `3 v1(t)` pass |
|---|---|---|---|---|
| **A (recommended)**: keep the three; count the model trace only | 13 | 58 | 62 | 65 |
| B: exclude the three | 10 | 75 | 80 | 85 |

Scores are computed with the dashboard rule (pass 1, partial 0.5, not run 0); 58 is the value in
`dashboard/data/replications.json`, the others are derived from the panel statuses.

## Recommendation: A

The rows hold model output, so excluding them would drop results that the paper claims and that we
have not tested. With A, the `1 RS` note "model against rat motor cortex recordings not compared"
would read "model trace not scored; recording not compared (data not published)", on all three rows.

Scoring a model trace under A needs its own criteria, written before the run. The unstated current
limits them to the pattern (RS: period lengthens; IB: burst, then single spikes; FS: fast train
without adaptation). `2 FS` fails that last statement under v7 (ISI ratio 1.86), so `1 FS` may not
pass.
