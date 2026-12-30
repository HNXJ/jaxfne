## Question

Does the jaxfne adaptive exponential kernel reproduce Destexhe (2009, J Comput Neurosci
27:493-506): a self-sustained asynchronous irregular state in a cortical network, which strong
spike-frequency adaptation silences and weak adaptation lets persist?

## Model summary

A network of 2000 adaptive exponential integrate-and-fire neurons, regular-spiking excitatory
and fast-spiking inhibitory cells, with no external input after a brief kick. In the paper the state holds with weak adaptation (Fig. 6B) and dies with strong
adaptation (Fig. 6A), and shows a coefficient of variation of the interspike intervals near
2.47 and a pairwise correlation near 0.005.

## Source record

`artifacts/etudes/papers/destexhe2009/SOURCE_P1.md`: the equations, the parameter tables and
the figure claims.

## Status

The signed run fails: on five seeds (10 s, kick of 25 % of the cells at 286 Hz) only two stay
alive, and neither closes the CV criterion (2.604 and 2.606, each 0.004 to 0.005 outside its
band). The correlation (0.0069 and 0.0085) and the strong-adaptation control (dead by 10 s)
pass (`artifacts/etudes/papers/destexhe2009/RESULT_P3.md`).

The thalamic panels (Figs. 2 to 4) are scored against unsigned draft criteria and no network
stays alive under the primary reading (`RESULT_FIGS1_4.md`). Fig. 1 patterns are mostly partial.

## Deviations and limitations

- The activity exists but is not stable: three of five seeds die before 10 s. Single-parameter
  `gi` recovery attempts (`67 -> 75 nS` on seeds `20..24`: `4/5` alive, `2/5` pass; `67 -> 78 nS`
  on fresh seeds `30..34`: `3/5` alive, `2/5` pass, `recovery/RESULT_recovery_6b_v2.md`) both stay
  below the `4/5` bar, so `6B` remains `recovery open`.
- The rebound-bursting cells (Fig. 7), Up and Down states and the thalamocortical networks are
  not run.
