# Claude Fable High Coauthor Peer Review Disposition

Both `paper/source_to_field/` (`review_manuscript.md`) and the propofol–macaque programme / replications / report / tests (`review_programme.md`) were reviewed once each by `claude -p --model fable --effort high --permission-mode plan` at `a3acf1c47b6498b04dab05e720f857bb5b8aa30f`.

## Verified & Implemented Actions

| ID | Finding | Action Taken |
|---|---|---|
| **Man-C1 / Prog-C2** | `3,574` was unwhitened $\kappa(J)$ (not FIM), row 4 was a `-22.99` FFT-bin jump, and `SE=0.0435` lacked a noise model | Dropped quantized row, built 3-row SD-whitened log-parameter Jacobian ($\kappa(J_w)=122.8$), removed fake CRLB SEs |
| **Man-C2 / Prog-C1** | `M5` `20.7 -> 11.3 Hz` shift could be DC bias (`+0.059 uA/cm^2`) rather than closed-loop feedback | Added 2s `M4_matched_dc` (`i_app_tc_base=0.309`) control: reproduced `11.3 Hz` (`alpha_frac=0.578`); reworded `main.tex`, `supplement.tex`, `RESULT_P3.md`, report |
| **Man-C3** | Single-compartment TC current labeled `physical_dipolar` | Relabeled TC dipole as `neural_mass_dipole_proxy`; updated `supplement.tex` & `RESULT_P3.md` |
| **Man-C4** | `liang2015`, `xiong2024`, `eisen2024` BibTeX author/title errors | Fixed all 3 entries in `references.bib` against `SOURCE_P1.md` |
| **Prog-C3 / Man-M1..M3** | Unsourced `0.3`/`10.5` targets, `1.33 Hz` zero-spectrum artefact, identical clamped `M2/M3`, `k21` bug, awake/floor mismatch | Removed `0.3`/`10.5` targets, merged clamped `M2/M3` & used `---` in Table S4, fixed `k21=1.29/18.9/60.0`, disclosed `3.98 Hz` awake & `2.25 Hz` floor |
| **Man-M4..M9** | 80-cell step-size lead, `"rate-matched"` -> `"firing-restored"`, long-horizon AD `"unusable"`, Liang `"by construction"`, Soplata caveats, Wacongne `n=5`, jargon | Applied all prose/table/caption fixes across `main.tex` & `supplement.tex` |
| **Prog-M5, M8, M9, M11** | Absent EEG alpha surge (`1.03-1.05x`), `450x` `1/k_e0=0.29 s`, `dt_tc` TC-rate convergence, `soplata2017/RESULT_P3.md` `128.37` | Recorded `tc_rate_hz`/`tc_peak_hz` in `dt_convergence_m5`, fixed `128.37 mV^2`, disclosed EEG negative result & `1/k_e0` |
| **Prog-M1** | Coupled `soplata_tc` node differs in 4 terms from standalone `soplata2017_api.py` (`k3`, RE `I_T`, `GABA_B`, `Ca`) | Preserved as distinct exploratory lineage; prose no longer equates the two models |
| **Prog-M12 / Minor** | Batch kernel mutation test, `DATA_PROVENANCE.md` vs report gap-list alignment | Added 1% `simulate_hh_batch` mutation falsifier in `test_hh_batch.py`; aligned 7-item gap list in `jason_two_email_report.md` |
