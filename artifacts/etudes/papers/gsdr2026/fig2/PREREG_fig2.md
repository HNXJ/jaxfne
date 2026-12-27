# GSDR 2026 Fig. 2 (panels 2A, 2B, 2C): criteria

**DRAFT, NOT OWNER-SIGNED.** Written 2026-12-23, before any optimizer was run on the function.
Exploratory runs before this file: none.

## What the paper gives

- Function (Results, display equation), with $\eta \sim U(0,1)$:
  $F = 2\eta x_1 x_2 + (x_1^2 - 2\cos 2\pi x_1) + (x_2^2 - 2\cos 2\pi x_2)$.
- 1000 iterations; three separate runs (A, B, C); methods GSDR, gradient descent (GD), stochastic
  gradient descent (SGD).
- Claims: GSDR handles the noisy, non-convex space; gradient methods tend to stay in local minima.
- Read from the figure image (not printed): axes about -5 to 5; all methods start at
  (-4.0, -3.9); GSDR ends on the global minimum (0, 0) in all three panels; GD and SGD end near
  (-2.85, -2.7).

**Not stated** in the article, and no script for this figure was found in `HNXJ/GSDR` (main,
read 2026-12-23): when $\eta$ is drawn, the loss given to GSDR (its offset matters for
$L \ge C L_{opt}$), every step size, momentum, what makes SGD stochastic, $C$, $\alpha$, the
exploration scale, the checkpoint interval, domain bounds, seeds.

## Choices

| Item | Choice | Reason |
|---|---|---|
| $\eta$ | one draw per iteration, shared by the loss and its gradient | the speckled contour of the figure suggests a draw per evaluation (inferred) |
| loss | $L = F + 4$ ($F \ge -4$) | keeps the ratio rule defined |
| start | (-4.0, -3.9) | figure |
| GD | `jaxfne.optim.step_gsgd_transform`, step 0.01, gradient at $\eta = 0.5$ (the mean function) | kernel default; 0.01 is below the stability limit of the curvature (about 0.025) |
| SGD | the same kernel and step, gradient at the drawn $\eta$ | the only noise the text names |
| GSDR | `jaxfne.optim.gsdr.gsdr_mcdp_transform`, all defaults (inner SGD 0.1 with momentum 0.4, C 3, a from 0 and dynamic, checkpoint 5, stochastic scale 1), factors R = 1, no weight clamp, gradient at the drawn $\eta$ | Algorithm 1 rule; R = 1 where MCDP is undefined (Alg. 1 legend) |
| precision | float32, CPU | |
| seeds | A = 101, B = 102, C = 103; population 1000 to 1099 | ours |

Also reported, not scored: `jaxfne.optim.gsdr_transform` (resets on a stagnation count, not on the
paper's $C$ rule) with its defaults.

## Criteria

Distance is that of the final iterate from (0, 0). **Reach**: distance $\le 0.5$ (the global basin).
**Stuck**: distance $> 0.5$.

| Id | Statement |
|---|---|
| panel X (A, B, C), on seed X | **pass**: GSDR reaches, and GD and SGD are stuck. **partial**: exactly one of "GSDR reaches" and "GD and SGD both stuck". **fail**: neither |
| P (population, 100 seeds) | GSDR reaches in $\ge 0.8$, GD stuck in $\ge 0.8$, SGD stuck in $\ge 0.8$. If P fails, no panel is scored above partial |

0.8 is ours: three successes of three have even odds at a success rate of about 0.79.
The figure's GD and SGD end point is reported, not scored.

## Controls that must fail

- K1: GSDR with stochastic scale 0 and inner SGD 0.01 without momentum must **not reach** (share
  over the 100 seeds at most 0.05). If it reaches, the success is not from exploration.
- K2: GD started at (0.3, 0.3) must **fail "stuck"** (the detector sees the global basin).

## Sensitivity (30 seeds, 1000 to 1029; reported only)

- GD and SGD step: 0.001, 0.003, 0.02, 0.05, 0.1.
- GSDR, one change at a time: inner step 0.01 and 0.03; momentum 0; C 1.5, 2, 10; checkpoint 10,
  50; stochastic scale 0, 0.1, 0.3, 3; a fixed at 0.5 and 1; a starting at 0.5 and 1, dynamic;
  loss $F$ without offset; $\eta = 0.5$ (no noise).
- All three methods: start (-4.1, -3.7) and (-3.8, -4.1); iterates clipped to [-5, 5].
