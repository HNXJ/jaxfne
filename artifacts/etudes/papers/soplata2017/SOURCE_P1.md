# Source Provenance: Soplata et al. (2017)

- **Citation:** Soplata AE, McCarthy MM, Sherfey J, Lee S, Purdon PL, Brown EN, Kopell NJ (2017). *Thalamocortical control of propofol phase-amplitude coupling*. PLOS Computational Biology 13(12): e1005879. DOI: `10.1371/journal.pcbi.1005879`.
- **Primary code repositories (inspected read-only):**
  - Mechanism repository: `https://github.com/asoplata/propofol-coupling-2017-mechanisms` (`models/*.mech`, `models/*.m`, `tcre_run_script.m`, 34 files)
  - Full reproduction repository: `https://github.com/asoplata/propofol-coupling-2017-full` (`runscripts/**`, `dynasim/**`, 170 files; `models/` verified bit-for-bit identical to `mechanisms/models/` except `thalamus_specification.mat`)
- **Primary text:** Open-access PLOS Comp Biol manuscript XML (`soplata2017_pcbi1005879.xml`, `158,801` B) and S1 Appendix (`soplata2017_S1.pdf`, 4 pages).

## Verified Discrepancies Between Code (`.mech`/Runscripts) and Printed S1/Text

1. **Driving force (`V` vs `V_T`):** S1 Appendix §§2.2–2.4, 3.2–3.4 prints shifted $(V_T - E_{\mathrm{ion}})$ in $I_{\mathrm{Na}}$, $I_{\mathrm{K}}$, $I_{\mathrm{T}}$; ALL `.mech` files (`iNaChing2010TC.mech:19`, `iKChing2010TC.mech:17`, `iTChing2010TC.mech:21`, `iNaChing2010RE.mech:19`, `iKChing2010RE.mech:17`, `iTChing2010RE.mech:25`) use unshifted $(V - E_{\mathrm{ion}})$, with `v_shift` entering gating functions only.
2. **`iHChing2010TC.mech` vs `iHChing2010TCSwapped.mech`:** Starter `tcre_run_script.m:40` loads `iHChing2010TC.mech` (`Pzero/0.01`, unswapped typo); ALL paper runscripts use `iHChing2010TCSwapped.mech` (`(1-Pzero)/0.01`) or `iHChing2010TCSwitchSwa.mech`, matching S1 §2.5.
3. **RE missing `iKLeak` and `CaBuffer`:** S1 §§3.1, 3.4 write $I_{\mathrm{KLeak}}$ and $[\dot{\mathrm{Ca}}]_i$ for RE; in code RE has neither `iKLeak` nor `CaBuffer` (`iTChing2010RE.mech:11,20` uses fixed $E_{\mathrm{T}} = 120\ \mathrm{mV}$).
4. **Faraday constant typos:** `iTChing2010TC.mech:17` uses `96846`, S1 §2.4 prints `96486`, `CaBufferChing2010TC.mech:13` uses `96489` (true $F = 96485.3\ \mathrm{C/mol}$).
5. **Runscript conductance overrides:** `.mech` defaults (`gAMPA=0.4`, `gGABAA_base=0.1`, `g_esyn=1`) are overridden in all paper runscripts to `gAMPA=0.08`, `gGABAA_base=0.069`, `g_esyn=0.05` (and `prob_cxn=0.5` vs `0.25` in `tcre_run_script.m`).
6. **Documented as-run code bugs:** $E_{\mathrm{AMPA}} = E_{\mathrm{esyn}} = 1\ \mathrm{mV}$ (vs $0\ \mathrm{mV}$); double-exponential Poisson EPSP kernel peaks at $\approx 3.15$ (effective $g_{\mathrm{esyn}} \approx 0.15\ \mathrm{mS/cm}^2$); `RE->RE` `netcon = ones(N_pre, N_post)` includes diagonal autapses.
7. **Simulation durations:** Paper Methods says `8 s` for planes, while `p1d1q40c2i1/2.m:24` set `time_end = 6000 ms` (`8000 ms` for Fig. 3/5/6 traces, `11000 ms` for Fig. 7–8 triple-switch).
8. **Fig. 7–8 `gH` and `I_app` asymmetry:** `p1d1w2f7to8r2.m:60,85,95` switches `gH` (`0.01 -> 0.003 -> 0.0018`) and sets `stim2 = 0.0` (TC) vs `0.2` (RE) during trough-max (`1–6 s`).
9. **Alpha band definition:** Abstract/Intro use `8–12 Hz`; Methods uses `8–13 Hz`.
