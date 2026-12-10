# Lee, Pennartz & Mejias (2025) — P3 Preregistration (DRAFT)

- **Status:** `DRAFT — unsigned; no scored runs authorized.`
- **Target:** Lee, Pennartz & Mejias (2025), *PLOS Comput Biol* 21(9):e1013469 (`doi:10.1371/journal.pcbi.1013469`), Stage 0 (Fig. 7 motif search) and Stage 1 (Fig. 6 interneuron silencing).

## Proposed Estimands and Criteria

1. **R0 (Stage 0 — Fig. 7 combinatorial motif search):** Under the 7 fixed connectivity constraints (`512` matrices) and 2 fixed input constraints (`64` patterns), verify the exact passing motif count against the paper's `173 / 32,768` under declared `(BU, TD)` test amplitudes.
2. **R1 (Stage 1 — Fig. 6 dynamical classes, post-G1/G2):** Control shows damped `~6 Hz` oscillation to fixed point; PV silencing increases `PE` without oscillation; SST silencing causes sustained undamped oscillation; VIP silencing silences `PE`.
3. **R2 (Stage 1 — Fig. 6 reconstruction MSE ranking, post-G1/G2):** `MSE(control) < MSE(PV off) < MSE(SST off) < MSE(VIP off)`, each within a factor of 2 of the printed values (`0.00538, 0.0132, 0.0711, 0.223`).
