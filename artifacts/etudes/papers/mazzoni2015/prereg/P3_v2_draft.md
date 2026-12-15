# Mazzoni et al. (2015) — P3 Preregistration (DRAFT v2)

- **Status:** `DRAFT — UNSIGNED; no scored runs authorized until Hamm signs.`
- **Target:** Mazzoni et al. (2015), *PLOS Comput Biol* 11(12):e1004584 (`doi:10.1371/journal.pcbi.1004584`), Figs. 4, 5, 6C, and 7C.
- **Canonical Route:** `artifacts/etudes/papers/mazzoni2015/mazzoni2015_api.py` (`emitter="lif"` + `exponential_synaptic_trace` + `kernel_lfp` substitute ground truth `S-GT1`, or Dryad/LFPy 3D oracle).
- **Note on `PREREG_P3.md`:** Preserves the original pinned `PREREG_P3.md` (`seeds 1..5` placeholder) untouched (`scripts/record_hashes.json`); this v2 draft sets the held-out evaluation seeds to `10..14` (disjoint from `seed 0` pilot and `seeds 99..101` B8 modal-transfer runs).

## Simulation & Analysis Protocol (Fixed Before Signature)

- **Network & Time Grid:** `N_E = 4000` (or declared `N_E = 400, N_I = 100` scaled regime), `T = 10.1 s` (discarding first `100 ms`), `dt = 0.05 ms` (or `0.2 ms` for scaled LIF sensitivity), CPU `float32`, thalamic Poisson input `0.5, 1.5, 3.0 spikes/ms` with OU cortical noise (`tau = 16 ms, sigma = 0.25 mV`) and differentiated `J_AMPA_th` onto I cells.
- **Ground Truth Declaration:** Separate Dryad/LFPy 3D ground truth (`RWS` $\alpha = 1.65$, $\tau_{\mathrm{AMPA}} = 6\text{ ms}$, $\tau_{\mathrm{GABA}} = 0\text{ ms}$) from substitute cable ground truth (`S-GT1a` standard Hagen `L23E`, `S-GT1b` distal-filtered cable) and physically constrained `M3_K3` modal transfer.
- **Pre-signature freeze requirement:** Freeze `J_AMPA_th` and cortical OU noise parameters in `PORT_SPEC.md` and confirm no tuning on `seeds 10..14` prior to Hamm's signature.

## Proposed Estimands and Criteria (Aggregate Pass Rule: `>= 4 of 5` Fresh Seeds `10..14`)

1. **MAZ-R1 (Silent floor, Fig. 4):** At `0.5 spikes/ms`, network firing remains silent/near-silent with no usable LFP proxy.
2. **MAZ-R2 (RWS variance explained, Fig. 5B–C / Fig. 6C):** Depth-averaged $\langle R^2 \rangle \ge 0.88$ under Dryad/LFPy 3D ground truth (reported separately under `S-GT1a`/`S-GT1b` alongside `M3_K3` modal transfer).
3. **MAZ-R3 (Proxy ranking, Fig. 4F–G):** $\langle R^2 \rangle(\mathrm{RWS}) \ge \langle R^2 \rangle(\sum|I|) > \langle R^2 \rangle(\mathrm{FR})$ on the 3D ground truth.
4. **MAZ-R4 (Gamma peak tracking, Fig. 7C):** RWS and $\sum|I|$ predict the LFP gamma peak frequency within $\pm 5\text{ Hz}$ for thalamic inputs $\ge 1.5\text{ spikes/ms}$.
5. **MAZ-R5 (Explicit failure preservation):** Any divergence between `S-GT1` (`0–1 ms` lag) and Mazzoni's `6 ms` dendritic delay, or `~22°` distal gamma phase error under `S-GT1b`, is preserved as an explicit scientific qualification rather than post-hoc retuned.
