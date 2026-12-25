# Main-lesson ruling (HN, 2026-12-24)

HN's words:

> consider all replications must at least pass conditionally because problems are at level of different code engine, seed issues and so on. so all will conditionally pass eventually, if main lesson is ther

Applied meaning:

- A paper passes conditionally only when its main lesson, stated from the paper itself, is shown by checks that could have failed. A check that would pass without the lesson being true, or that follows from the parameters by construction, does not count.
- Departures (engine, seed, parameter, scale, numerics, protocol, scoring) are listed as conditions beside the state. A test whose holding depends on a listed condition reads "holds with a condition".
- Strict verdicts stay visible beside the lesson state: criteria, panel scores and classes are unchanged.
- Where the lesson is absent from our runs, the record says so ("not shown"). The ruling makes no failure into a pass.
- It signs no draft criteria and changes no class, score or verdict.

Where it lives: the `lesson` block of each paper in `dashboard/sources.json`. The state is derived by `build_lesson` in `scripts/build_dashboard_data.py`, never stored. A paper without a lesson reads "main lesson not stated yet".
