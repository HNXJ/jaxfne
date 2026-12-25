## Question

Does the jaxfne LIF core, at the paper's parameters, reproduce the Fig. 8 rates, regularity
and global frequencies of the SR, SI fast, AI and SI slow states of Brunel (2000,
J Comput Neurosci 8:183-208)?

## Model summary

A sparse network of leaky integrate-and-fire neurons, 80% excitatory and 20% inhibitory,
each cell receiving a fixed number of recurrent excitatory (`CE`) and inhibitory (`CI = 0.25 CE`)
delta-current inputs with one fixed delay `D`, plus independent Poisson external drive at rate
`nuext`. The paper's analysis predicts four regimes in the inhibition/excitation balance `g`
and the drive ratio `nuext/nuthr`: synchronous regular firing when excitation dominates, and
asynchronous irregular, fast synchronous irregular (~180 Hz global with ~60 Hz irregular cells)
and slow synchronous irregular (~20 Hz global with ~5 Hz cells) states when inhibition dominates.

## Source record

`artifacts/etudes/papers/brunel2000/SOURCE_P1.md` (P1): equations, the Fig. 8 parameter set
(`J` 0.1 mV, `CE` 1000, `CI` 250, `D` 1.5 ms, 10,000 E + 2,500 I cells), the four target claims
with the paper's simulation-vs-theory numbers, and the gaps (plain-LIF check, fixed indegree,
uniform delay, unstated simulation numerics, authors' code unknown).

## Status

Scored. The signed run (time step 0.1 ms, seeds 4 to 8) passes all nine criteria, as a conditional pass
(`artifacts/etudes/papers/brunel2000/RESULT_P3.md`). Through the public API, one fresh seed at a 0.5 ms step passes eight of nine: the fast rhythm
reads 200 Hz against about 180 Hz. At 0.1 ms it passes nine of nine, and fresh seeds 101 to 104 also pass all nine, under unsigned criteria and on the four-seed mean (seed 103 alone misses E3)
(`artifacts/etudes/papers/brunel2000/p6/RESULT_P6.md`, `p6/RESULT_P6_FRESH.md`). Figs. 1 to 3 and the second model are not run.
Interactive notebook: [brunel-2000](notebooks/brunel-2000.html).
