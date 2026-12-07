# Mazzoni et al. (2015) — P3 Preregistration (DRAFT)

- **Status:** `DRAFT — unsigned; no scored runs authorized.`
- **Target:** Mazzoni et al. (2015), *PLOS Comput Biol* 11(12):e1004584 (`doi:10.1371/journal.pcbi.1004584`), Figs. 4, 5, 6C, and 7C.
- **Route:** `artifacts/etudes/papers/mazzoni2015/mazzoni2015_api.py` (`emitter="lif"` + `kernel_lfp` S-GT1 or Dryad/LFPy oracle).

## Proposed Estimands and Criteria

1. **R1 (RWS variance explained, Fig. 5B–C / Fig. 6C):** Depth-averaged $\langle R^2 \rangle$ between RWS ($\alpha = 1.65$, $\tau_{\mathrm{AMPA}} = 6\text{ ms}$, $\tau_{\mathrm{GABA}} = 0\text{ ms}$) and multi-depth LFP at $1.5\text{ spikes/ms}$ across fresh seeds `1..5` (keeping $t \ge 100\text{ ms}$). Criterion proposal: $\langle R^2 \rangle \ge 0.88$ under LFPy/Dryad ground truth (and reported separately under S-GT1).
2. **R2 (WS optimal $\alpha$, Fig. 5A):** Optimal $\alpha(z)$ from Eq. 3 stays positive across non-inversion depths and mean $\alpha$ lies in $[1.0, 2.5]$.
3. **R3 (Proxy ranking, Fig. 4F–G):** $\langle R^2 \rangle(\mathrm{RWS}) \ge \langle R^2 \rangle(\sum|I|) > \langle R^2 \rangle(\mathrm{FR})$.
4. **R4 (Gamma peak tracking, Fig. 7C):** RWS and $\sum|I|$ predict the LFP gamma peak frequency within $\pm 5\text{ Hz}$ for thalamic inputs $\ge 1.5\text{ spikes/ms}$.

## Scoring Protocol (Post-Signature)

- Fresh seeds `1..5` (never `seed 0`), full duration $10.1\text{ s}$ (discarding first $100\text{ ms}$), $dt = 0.05\text{ ms}$, written to `scored/` only after owner signature.
