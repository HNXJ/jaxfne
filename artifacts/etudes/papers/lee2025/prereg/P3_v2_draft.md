# Lee, Pennartz & Mejias (2025) — P3 Preregistration (DRAFT v2)

- **Status:** `DRAFT — UNSIGNED; no scored runs authorized until Hamm signs.`
- **Target:** Lee, Pennartz & Mejias (2025), *PLOS Comput Biol* 21(9):e1013469 (`doi:10.1371/journal.pcbi.1013469`), Stage 0 (Fig. 7 motif search) and Stage 1 (Fig. 6 interneuron silencing).
- **Canonical Route:** `artifacts/etudes/papers/lee2025/lee2025_motif_check.py` using public `jaxfne.construct(..., emitter="rate")` + `model.simulate(...)` with zero-intercept `transfer="relu"` (`jaxfne/emitters_rate.py`, Core gap G1 closed).
- **Note on `PREREG_P3.md`:** Preserves the original pinned `PREREG_P3.md` untouched (`scripts/record_hashes.json`); this v2 draft sets fresh held-out evaluation seeds `10..14` for Stage-1 stochastic/trained runs (Stage-0 combinatorial search is deterministic).

## Simulation & Analysis Protocol (Fixed Before Signature)

- **Stage 0 (Deterministic Motif & Contrast-Cone Analysis):** All `512` valid connectivity matrices under the 7 fixed white constraints (`E->all = +1`, `PV/SST->E = -1`, `VIP->SST = -1`) evaluated with `transfer="relu"`, `tau_ms = 20.0 ms`, `dt_ms = 0.5 ms` across contrast ratios $\rho = \mathrm{TD}/\mathrm{BU} \in \{1.05, 1.1, 1.2, 1.5, 2.0, 3.0, 5.0, 10.0, 100.0\}$.
- **Stage 1 (Held Until G2/G3 Resolution):** Blocked on Core gap G2 (inter-area Hebbian learning Eq. 2) and G3 (CIFAR-10 + training hyperparameters `gamma_w`, `dt`, `W_init`).
- **Pre-signature freeze requirement:** Freeze exact `(BU, TD)` test amplitudes and Stage-1 Hebbian parameters in `PORT_SPEC.md` prior to Hamm's signature.

## Proposed Estimands and Criteria

1. **LEE-R0 (Stage 0 — Native `relu` KKT correspondence):** Public `emitter="rate"` with `transfer="relu"` converges within `1e-4` of the analytical active-set KKT fixed point $(I - W_A)^{-1} u_A$ on representative `universal` motifs across `(BU, TD)` contrasts.
2. **LEE-R1 (Stage 0 — Fig. 7 combinatorial motif count):** Under declared `(BU, TD)` test amplitudes, verify passing motif count against `173 / 32,768` (preserving the contrast-dependent `[135, 215]` range until original stimulus magnitudes are resolved).
3. **LEE-R2 (Stage 1 — Fig. 6 dynamical classes, post-G2/G3):** Across fresh seeds `10..14`, control shows damped `~6 Hz` oscillation; PV silencing increases `PE` without oscillation; SST silencing causes sustained undamped oscillation; VIP silencing silences `PE`.
4. **LEE-R3 (Stage 1 — Fig. 6 MSE ranking, post-G2/G3):** `MSE(control) < MSE(PV off) < MSE(SST off) < MSE(VIP off)`, each within `2x` of `[0.00538, 0.0132, 0.0711, 0.223]`.
5. **LEE-R4 (Explicit failure preservation):** Any unresolved `S1 Table` weight or stimulus-magnitude discrepancy is preserved as `off`/`blocked` without post-hoc fitting.
