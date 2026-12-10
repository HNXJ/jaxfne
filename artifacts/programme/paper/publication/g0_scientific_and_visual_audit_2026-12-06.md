# `G-0` Scientific & Visual Readiness Audit (`2026-12-06`, P0 / P1 / P2)

> **Verdict:** **NOT SUBMISSION-READY (`REJECT / MAJOR REVISION FOR SUBMISSION`).** Automated claim-ledger checks (`34/34`), record integrity (`298/298`), and zero margin overflow are necessary but insufficient; direct visual inspection (`pdftoppm` 150 DPI on `/mnt/f/warehouse/jaxfne/v0513_campaign/g0_manuscript_review_2026-12-06.pdf`, `60` pp, SHA `4a6f4266...`) and non-writer `Pro` scientific refereeing (`a704979b`) identified concrete **P0**, **P1**, and **P2** blockers.

---

## 1. P0 — Mathematical Formulation, Scientific Claims, and Figures (Blockers)

1. **Main-text factorization universality contradicts `v0.5.13` codebase (`methods.md:5`):**
   - `methods.md:5` asserts every protocol follows `(X, H) -> S -> Q -> F -> Phi -> P -> Y`, whereas `AdEx`/`HH` refuse `field()`/`probe()`, `kernel_lfp` is a separate `spikes -> kernel` path bypassing `Q`, `Protocol C` evaluates on `V_m` with no field stage, and `D3`'s activity-writing kernel (`jaxfne/emitters.py:2326`) raises `ValueError` on positive edge delays.
   - **Required:** Scope `(X, H) -> S -> Q -> F -> Phi -> P -> Y` explicitly to the Izhikevich point-emitter route and place `kernel_lfp`/`AdEx`/delay-exclusion boundaries in the main `Methods` architecture table.
2. **Formal notation collisions and Eq. (1) / Eq. (7) discrepancies (`methods.md:14, 38, 98–107, 120, 152`):**
   - `E_theta: (x_t, u_t, xi_t) -> x_{t+1}` places `u_t` both inside `x_t` and as a separate slot while omitting `I_drive(t)`; bare symbols (`x, u, s, P, F, Phi, theta, K`) collide across sections (tracked in `arxiv_paper_plan.md` `task-notation`, unapplied in `G-0`).
   - Eq. (1) omits the `v0.5.13` `v_lin = 4.1, v_const = 108` branch (`VIP`/`I`); Eq. (7) activity boost reads previous-step `h_readout` (`emitters.py:4293`), `rho_passive/H^2` floors `H^2` at `1e-8`, `methods.md:105` drops `*` on $H^* = 5.05$, `methods.md:120` conflates step increment `dw_w_ctrl` with rate `dm/dt`, and `csd_proxy` (`proxy.py:1373–1401`) computes $-\partial^2\Phi/\partial z^2$ without $\sigma_e$ (estimating $q/\sigma_e$).
3. **Split-brain manuscript identity (`v0.4.17` core vs `v0.5.13` addenda) & `H1` 8-figure gaps (`abstract.md:3`, `supplement.md:848–860`):**
   - `Abstract`/`Introduction`/`Methods`/`Results` describe a `v0.4.17` 7-figure wave/RBS paper (`CL-01..CL-21`), while `v0.5.13` (`CL-22..CL-34`, `S18–S.19`, `tfne/2`, `P-052`, `P-056`) is bolted onto `Discussion` and `Supplement`.
   - `S.19.3` lists `H1` 8-figure gaps (`Fig. 2` gap, `Fig. 3/7/8` partial, `Fig. 5 -> Supp. S15`), while `results.md` + `build_manuscript.py` still embed frozen `fig01–fig07` (with `fig05` as Main Fig. 5 and `fig04` purely schematic).
4. **`fig05` staleness (`O-FIG05`) and two-set PNG hash mismatch (`results.md:213–218`):**
   - `abstract.md:3`, `introduction.md:13`, and `results.md:213–218` claim `7/7` clean-checkout pixel identity, whereas `O-FIG05` holds `fig05` stale on `darwin` (`865e74bb`) and Linux CI checks only image dimensions. Furthermore, `build_manuscript.py` embeds `artifacts/figures/publication/final/*.png` (polished), while `results.md:214` / `frozen_manifest.json` hash the unpolished `artifacts/figures/publication/*.png`.
5. **`V1`/`V2` naming collision & inverted A-1a velocity range (`methods.md:216` vs `discussion.md:33`; `results.md:47–48`):**
   - `V1`/`V2` denote deferred recovery-clock/rarity-penalty batteries in `methods.md:216` but executed PING/SSA arms in `discussion.md:33` / `S18`; `results.md:47–48` prints `53.4 to 39.3 mm/s` (first-to-last case) instead of `[26.70, 78.54] mm/s`.

---

## 2. P1 — Numerical Validation, Negative Results, and Reproducibility

- **Strength:** Implementation-boundedness (`jnp.clip`), numerical domain boundedness (`A-3`), and unresolved dynamical stability (`W3b` `S=0, X=1944`) are cleanly separated, and negative mechanisms (`C3`, `D3`, `H4`, `E2 V1/V2`) are transparently attributed.
- **Gap:** The `v0.4.17` (`Python 3.13.7, JAX 0.10.1, dev@8cc60a6`) vs `v0.5.13` (`64531e43`, `at_head: false` on `CL-09, 18, 20, 22, 24, 26`) reproducibility split is buried in `Discussion`/`S.19` rather than surfaced in `Abstract`/`Results`.

---

## 3. P2 — Presentation & Visual Inspection Defects (Directly Observed in Rendered PNGs)

1. **`|` absolute-value pipes misparsed as tables (`build_manuscript.py:425–455`, observed on `p.22`, `p.26`, `p.31`):**
   - `if "|" in block:` treats prose containing `|ΔV_m|` or `|fpk_E - fpk_I|` as a Markdown table and drops every line in the paragraph lacking `|`: `p.22` loses 11/12 lines of *Predeclared dynamic search* (`results.md:68–79`), `p.26` loses 10/11 lines of *Causal disablement and propagation* (`results.md:198–209`), and `p.31` splits `discussion.md:45` into a 3-column table.
2. **Literal Markdown/LaTeX tokens (`p.5`, `p.18`, `p.31`, `p.59–60`):**
   - `build_manuscript.py` escapes raw strings into ReportLab `Paragraph`, rendering literal `` `...` ``, `**...**`, `$H$`, `- `, stray ` .`, `{Appendix}` (`results.md:40`), and prompt meta-lines (`> Verbatim task coverage: ...` in `supplement.md:657, 693, 731, 751, 773`).
3. **Internal label overlaps inside frozen figures (`p.18`, `p.19`, `p.22`, `p.24`, `p.26`):**
   - `Fig. 1` (`p.18`): Panel A header overlaps `"Area"` box; Panel E arrow crosses `Y = P_{C,η}[Φ]`; bottom blue banner overlaps Panel F x-axis ticks/label/legend.
   - `Fig. 2` (`p.19`): literal `\n` in y-label `Q_i(t)\n(canonical rel.)`; legend overlaps traces; generic `Figures 2–4` caption.
   - `Fig. 5` (`p.22`): Panel A `"recovered: TRAVELING_WAVE..."` collides with Panel B y-label; Panel C diagnostic box crosses colorbar; Panel D/E titles overlap row 1 / text box.
   - `Fig. 6` (`p.24`): Panel B/C/F titles overlap markers/text; `SH` bar touches top frame; Panel G legend header overlaps pill border.
   - `Fig. 7` (`p.26`): main title collides with subtitle; Panel B `"4 ms"` touches inset; Panel F title/brown note overlap box/bar.
4. **60-page bloat & duplicated bibliography:** `p.1` lacks author/affiliation/date header; `introduction.md:17–32` (`14` refs, missing 9 DOIs and core model citations) is duplicated verbatim at `discussion.md:55–70`; `supplement.md` (`29` pp) repeats `methods.md` specs plus internal audit logs.
