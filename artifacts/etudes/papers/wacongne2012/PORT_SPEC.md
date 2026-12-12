# PORT_SPEC — Wacongne et al. (2012) Replication in JaxFNE

## 1. Capability-Gap Matrix (`jaxfne==0.5.15`)

| Requirement in Wacongne (2012) | Existing JaxFNE (`0.5.15`) Primitive | Gap | Action |
|---|---|---|---|
| Conductance-based Izhikevich (`0.04v^2+5v+140-u+I_syn`, `V_E=40, V_I=-80`) | `jaxfne/emitters.py` Izhikevich kernels are current-based only (no `g*(V_rev - v)`) | `G-W1` | Implement exact conductance-Izhikevich kernel inside `wacongne2012_api.py` (no premature `jaxfne/` engine mutation) |
| 2-state saturating NMDA ($\tau_{\mathrm{rise}}=2, \tau_{\mathrm{decay}}=100\,\mathrm{ms}, \alpha=0.5$) + $\mathrm{Mg}^{2+}$ block | `jaxfne/emitters.py:208` has metadata `ReceptorSpec("NMDA", tau_ms=100.0)` only | `G-W1` | Implement exact 2-state saturating NMDA + $\mathrm{Mg}^{2+}$ block in `wacongne2012_api.py` |
| Calcium-gated ($I_{\mathrm{NMDA}} - \mathit{Th}$) STDP + presynaptic LTD | `jaxfne/emitters_lif.py` has standard exponential STDP without $I_{\mathrm{NMDA}}$ gating | `G-W2` | Implement exact Wacongne STDP/LTD on $M \to P$ in `wacongne2012_api.py` |
| `400 E + 100 I` delay-line traveling wave (~400 ms, Weber-law jitter) | No built-in delay-line wave generator | `G-W3` | Implement `build_delay_line()` in `wacongne2012_api.py` |

Engine policy: Keep `jaxfne/` (`v0.5.15`) untouched during the replication; only promote general-purpose primitives if Wacongne 2012 exposes a genuine engine-level need after qualification.

---

## 2. Pre-Registered Acceptance Criteria (Defined Before Full Simulation)

| Priority | Target | Quantitative Acceptance Criterion |
|---|---|---|
| **W2** | Receptor & neuron analytical controls | AMPA ($\tau=2$ ms) and GABA ($\tau=10$ ms) decay match $e^{-t/\tau}$ (`rtol < 1e-3`); 2-state NMDA matches RK4 (`dt=0.01 ms`, `rtol < 1e-2`) and stays in `[0, 1]`; CPU vs GPU deterministic short-run parity (`max |diff| == 0` spikes or `< 1e-4` rates). |
| **W3** | Delay-line memory & STDP (`Figs. 3–4`) | Delay line propagates wave across `400` stages in `250–450 ms` with monotonically increasing timing SD (early vs late stages); silent without input (`mean Vm` in `[-75, -60] mV`). After `A->B` (`150 ms`), `W_{M(A)->P(B)}` peaks near the `150 ms` stage and exceeds `W_{M(A)->P(A)}` (`ratio > 1.5x`). |
| **P0 (W4)** | `Fig. 7` Omission & `A`-only control | Across `n=5` networks: omitted `B` after `AB` training elicits significantly higher `P(B)` predictive current & firing in `[150, 250] ms` post-`A` than physically identical `A`-only control (`paired Cohen's d > 1.0`, `p < 0.05`). **Mechanistic dissociation:** Omission response is driven by early predictive `P(B)` AMPA/NMDA from `M(A)->P(B)` and predictive-layer firing, NOT late prediction-error $\delta(B)$ spiking ($\delta(B)$ spike rate during omission `<` standard/deviant $\delta$ response). |
| **P1 (W4)** | Learning- vs expression-phase NMDA blockade | **Expression-phase** NMDA blockade (`nmda_scale=0.1` after `AB` training) reduces oddball `B` sMMN NMDA current (`> 50%` reduction) while **preserving** the `P(B)` omission AMPA/spiking response (`> 50%` retained vs control). **Learning-phase** NMDA blockade (`nmda_scale=0.1` during training) prevents `M(A)->P(B)` weight acquisition and abolishes the omission response (`> 60%` reduction). |
| **P0 (W5)** | `Fig. 2 & 4` Classical oddball | Across `n=3` networks: `10%` deviant `B` elicits larger $\delta(B)$ firing & `P(B)` NMDA current than standard `A` (`Deviant > Standard`), and sMMN amplitude decreases monotonically as deviant probability increases `10% -> 20% -> 30%`. |
| **P1 (W5)** | `Fig. 5` Alternating repetition | Rare `AAA` repetition in `ABAB...` (`150 ms` ISI) elicits larger `P(A)`/`delta(A)` response than frequent `AB` alternation. |
| **P1 (W5)** | `Fig. 6` Local–global (`AAAAB`) | Frequent `AAAAB` retains a final-`B` error (`delta(B)` > `delta(A)` on tones 2–4) due to local `A->A` dominance & `1200 ms` inter-sequence reset (> `400 ms` memory span). |
| **P2 (W5)** | `Fig. 8` Duration deviance & irregularity | `150 ms` sound under `200 ms` rule produces displaced prediction & larger offset error than under `150 ms` rule; irregular jittered ISI degrades predictive peak (`Omission_irregular < Omission_regular`). |
