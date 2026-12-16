# RESULT_P6 — Lee, Pennartz & Mejias (2025) Public-API Qualification

**Verdict:** `in progress` (`LEE-P6-API-RELU` & `LEE-P6-STAGE0-CW` `api-qualified`; Core gap G1 `relu` closed; Stage-0 `173/512` input magnitudes & Stage-1 Hebbian G2 remain open).

- **Native `transfer="relu"` public-API qualification (`emitter="rate"`, `tau=20 ms`, `dt=0.5 ms`, `T=1.0 s`, CPU `float32`):** Executed `jaxfne.construct` + `model.simulate` on `universal` motif `0` (`E, PV, SST, VIP`) across `eq_1_1`, `td_1_2`, and `bu_2_1`, matching analytical active-set KKT fixed points $(I - W_A)^{-1} u_A$ with `max_abs_err = 9.54e-8 < 1e-4`.
- **Stage-0 $\mathcal{C}_W$ & causal edge partition:** `135` `universal`, `76` `threshold_gated`, `4` `band_limited`, `297` `infeasible` (`512` total; paper's `173/512` falls inside the contrast-dependent range `[135, 215]`); `VIP->VIP` `+59`, `SST->VIP` `+35`, `PV->VIP` `+25` vs `PV->SST` `-63`, `SST->PV` `-67`.
- **Receipts:** [score_p6.json](score_p6.json) · [manifest.json](manifest.json) · [LEDGER.md](LEDGER.md)
