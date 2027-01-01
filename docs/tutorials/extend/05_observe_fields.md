# 05 — Observe: source → field → probe → spectra

> Continued from [04 — Simulate](../construct/04_simulate_tensor.md). Same frozen `model, signals` — observation varies only `O_k`.

One neural simulate; many observation operators post-hoc. This is the observation authority exercised in [Multiscale observation](../../etudes/multiscale_observation.md) and [Experiment A](../../etudes/experiment_a.md).

```python
import jaxfne as jtfne, numpy as np
# continued — model, signals from 04_simulate_tensor.md
from jaxfne.fields import project_laminar_sources

# field proxy (density-preserving Gaussian kernel, not PDE-solved)
lfp = signals.get("lfp_proxy")  # (2000, 16)  — (T, n_contacts)
csd = signals.get("csd_proxy")

# or explicitly on frozen Q:
# Y = project_laminar_sources(Q, positions, n_contacts=16, width=0.10)

# spectra on burn-in-trimmed traces
psd = jtfne.spectrolaminar_psd_jax(lfp[None, ...], fs=2000.0)  # (96, 16); fs = 1000.0 / dt_ms
kappa = jtfne.kappa_synchrony(np.asarray(signals.get("spikes")), dt_ms=0.5)
print(f"kappa={kappa:.3f}")  # expect ≈0 (async-irregular)
```

Rules:
- Freeze `X, Q`; then `K_a ≠ K_b ⇒ Y_a ≠ Y_b` (distinct operators give distinct readouts on same trajectory).
- Current source density (CSD) = `Dzz·LFP`, with LFP the local field potential, suppresses the broad deep alpha/beta. Compute the spectrolaminar crossover on **LFP** (`signal_key="lfp_contacts"`).
- EEG/MEG/EMM are toy/declared linear leadfields (`analysis_only`); field amplitudes are `proxy_relative` / `physical_amplitude_calibrated=False`.

<!-- jx-figure -->
## Figure

=== "Still"

    ![Laminar LFP proxy read from the frozen trajectory](../../assets/readme/lfp.png)

=== "Interactive"

    <iframe class="jx-frame" src="https://hnxj.github.io/jaxfne/figures/readme/lfp.html" loading="lazy" title="Laminar LFP proxy read from the frozen trajectory"></iframe>

Laminar LFP proxy read from the frozen trajectory, in relative units (calibration is a separate, explicit step). [Open full page](https://hnxj.github.io/jaxfne/figures/readme/lfp.html).

Next: [06 — Add state](06_add_state.md) — carry a per-neuron `H` container.

## Interactive atlas (dark)

Dark-theme Plotly panels from the pinned 1000 ms reference run of this same canonical column: [Circuit schematic](https://hnxj.github.io/jaxfne/figures/readme/schema.html) · [Network 3D](https://hnxj.github.io/jaxfne/figures/readme/network_3d.html) · [Spike raster](https://hnxj.github.io/jaxfne/figures/readme/raster.html) · [LFP proxy](https://hnxj.github.io/jaxfne/figures/readme/lfp.html) · [Oscillatory response](https://hnxj.github.io/jaxfne/figures/readme/oscillatory.html)

Regenerate: `python scripts/generate_readme_atlas.py --html-only`.
