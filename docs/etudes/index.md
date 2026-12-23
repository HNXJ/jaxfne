# Études

An **étude** is a frozen scientific proposition demonstrated with the jaxfne
grammar: a declared plant, protocol, controller or adaptation class, metrics,
and committed artifacts. Études answer *what the grammar can demonstrate*;
[tutorials](../tutorials/index.md) teach *how to use the grammar*.

## Available études

| Étude | Question | Document |
|-------|----------|----------|
| Homeostatic balance learning | Can a spiking network learn to balance an unstable object while a homeostatic loop holds its rates? | [Homeostatic balance learning](hdp_balance.md) |
| Predictive Coding Light | Does learned inhibition remove predictable spikes and keep stimulus information, standalone and as a registered HDP rule? | [Predictive Coding Light](pcl.md) |
| CAMINOS reference model | Reference laminar-cortex implementation and diagnostic checks | [CAMINOS](models/caminos.md) |

Earlier 0.4.x études are listed under the Archive navigation section; pre-0.5.10 tutorial and suite archives were relocated to `HNXJ/jaxfne-research` (`docs/archive_jaxfne_pre0510/`).

Committed bundles live under `artifacts/etudes/bundles/<name>/` and paper replications under `artifacts/etudes/papers/<name>/` with `metrics.json` and
`manifest.json` provenance. Field and spectral readouts in études are **proxy**
quantities unless an explicit calibration receipt is supplied.
