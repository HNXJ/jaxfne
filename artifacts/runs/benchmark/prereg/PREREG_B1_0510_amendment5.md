# B1 preregistration, amendment 5 (after Stage 1, before the scored run)

Status: ruled by Hamm 2026-11-30 ("proceed with recommendations until the full release gate, you are fine to go"; the
recommendations were O-B2AMEND "declare it; then N = 1e4 authorization"), recorded by the jaxfne agent. Stage 1
(N <= 1e3, f9db7575) is the only B1 or B2 run; it is not scored.

Amends `PREREG_B1_0510.md` (signed 2026-11-06, pinned) together with amendments 1-4 and their errata (pinned, left as
written).

Declared after an outcome was seen. Stage 1 `--check-validity` read 106 VALID and 39 INVALID. P-078 (`ISSUE_LOG.md`)
traced every INVALID row to two baseline-port bugs, fixed in 1d712842 with red-first tests:
- Brian2 M1 checked the threshold before the step's input and decayed that input first. The fix uses exact decay, with
  input before the threshold check.
- NEST M2 added the recurrent weight to V without the dt factor.

The reference therefore changes after the outcome. This amendment declares that change; it does not hide it.

| Prior text or ruling (source) | Amended text |
|---|---|
| "the baselines are written to the same equations, and each baseline's script records its equation text" (`PREREG_B1_0510.md`:28-29); Stage 1 ran the ports at f9db7575 | The scored baseline cells run the ports at the candidate SHA, which include the P-078 fixes: Brian2 M1 `method="exact"`, PoissonInput and synaptic pathways `when="before_thresholds"`; NEST M2 recurrent weights × dt. The 19 Stage 1 baseline receipts stay as recorded (outside the repo) and are not scored. |
| Ruling (Hamm 2026-11-29, recorded in `todo_stack.md`, T-87): N-first serial; Stage 1 (N <= 1e3), then re-cost and review before N = 1e4; no concurrent cells | Stage 1 is reviewed (`state.md`, P-078). N = 1e4 is authorized. The scored run is every prereg cell except `GRID_NOT_RUN` (amendment 4), at one candidate SHA. It runs serially on CPU, with no concurrent cells. Run order (agent's choice, as in Stage 1, no effect on any metric): the jaxfne grid, then the baselines, each in ascending N. |

Unchanged: metrics, cells, seeds, the 20% validity tolerance (`--check-validity`, amendment 3), the driver's stopping
rules, the 72 h cell timeout and the stop threshold max(2x estimate, 10 s) (Hamm 2026-11-29). The jaxfne side and
every tolerance are unchanged.

Not claimed: Stage 1 does not validate the fixed baselines at N = 1e4. The scored run's `--check-validity` decides that.
A failure there is reported as recorded and stops the run (the stopping rule). It is not repaired after the fact
without a further amendment.
