# `G-0` Revision Architecture (WP2–WP4) & LaTeX vs ReportLab Evaluation (WP5) (`2026-12-06`)

> **Scope:** Implements `Work Packages 2–5` of Hamm's `2026-12-06` `G-0` major-revision directive without reopening the software release cycle (`0.5.14` and Paper #4 remain held).

---

## 1. WP2 — Contribution-Driven 7-Section Manuscript Architecture

Replaces the `v0.4.17` wave-paper core + `v0.5.13` bolted-on addenda with a single contribution-organized structure. **Valid historical evidence is retained with explicit scope; historical experiments are NOT re-run solely for version-label uniformity.**

| Target Section | Scientific Purpose | Mapped Existing Evidence (Historical vs Current) |
|---|---|---|
| **Introduction** | Scientific problem (implicit stage contracts, uncalibrated proxies, silent parameter drops) & limitations of existing tools | Unified framing + single deduplicated BibTeX bibliography (`Izhikevich 2003`, `Hagen 2018`, `Deistler 2025`, `Tahvili 2026`, `Pronneke 2015`, etc.) |
| **Theory** | TFNE formalism, admissible compositions $\mathcal{M}_\theta = \mathcal{O}_k \circ \cdots \circ \mathcal{O}_1 \in \mathfrak{M}_{\mathrm{adm}}$, reduction identities, unified notation | `g0_wp1_mathematical_formulation_2026-12-06.md` + `docs/theory/doctrine/tfne_algebra.md` |
| **Implementation** | Computational realization (`CircuitSpec -> construct -> Model -> simulate -> Signals`) & 4-tier supported/refused scope | Izhikevich (`5/140` & `4.1/108`), `AdEx` (`VIP`+`L1`), `HH`, `kernel_lfp`, `proxy.py`, `tfne/2` conformance gaps (`S6,S8,S9,S11–S14,S25`) |
| **Validation** | Analytical oracles, discrete-map accuracy, reduction identities, determinism & scaling | `C1`/`A-1a` synthetic controls, `E1–E4` reduction identities, `A-3` boundedness, `v0.5.13` `9,509` CPU / `124` CUDA / `N=66,552` smoke |
| **Applications** | Representative scientific capabilities & replication outcomes | Replications with explicit polarity: passing/partial (`Brunel 2000`, `Izhikevich 2003`, `CAMINOS`) vs `off` (`Potjans 2014`, `Vogels 2011`) and `FAIL` (`Destexhe 2009`, `PCL Fig. 3`, `GSDR 2026` morphology confound); plus `P-056` bounded `N=4,000` 4-class column |
| **Discussion** | Negative results, failed replications, unresolved regions, & explicit validity boundaries | `C3`/`A-1b` (`NO_WAVE`), `D3` (`NO_ADAPTATION`), `H4` (`P3`), `W3b` (`S=0, X=1944`), `E2-PING`/`E2-SSA` (`V1/V2`), failed/`off` replication lanes (`Potjans`, `Vogels`, `Destexhe`, `PCL Fig. 3`, `GSDR`), `CL-24` historical vs `v0.5.10` balanced preset |
| **Supplement** | Extended derivations, full protocol tables, & version-specific provenance | Clean split between historical `v0.4.17` frozen provenance (`CL-01..21`) and `v0.5.10–0.5.13` (`CL-22..34`); removes internal prompt/audit scaffolding |

---

## 2. WP3 & WP4 — Figure Architecture & Evidence Provenance Plan

1. **Main-figure role alignment (`Fig. 1–7/8`):**
   - Retain `Fig. 1` (TFNE grammar & admissibility), `Fig. 2–3` (canonical source & local proxy readouts, merging schematic `fig04` into `Fig. 1` or `Methods` boundary table), `Fig. 5 -> Supp. S15` (negative/unresolved register), `Fig. 6` (RBS/HDP ladder), `Fig. 7` (E-integration), and add dashboard-backed replication alignment + `v0.5.13` scaling panels.
2. **Internal visual defects to repair before WP6 (`g0_scientific_and_visual_audit_2026-12-06.md`):**
   - `fig01`: separate Panel A header/`Area` box, Panel E arrow/`Y = P_{C,eta}[Phi]`, and bottom blue banner/Panel F x-axis.
   - `fig02`: replace literal `\n` in y-label, move legend off data traces, assign Fig. 2-specific caption.
   - `fig05` (`S15`): fix Panel A/B collision, Panel C colorbar box overlap, Panel D/E title overlaps; re-freeze under change control on `darwin` (`O-FIG05`) or migrate `equivalence_gate` freeze baseline to Linux CI with Hamm's authorization.
   - `fig06` / `fig07`: fix title-marker/box collisions and subtitle vertical collision.
3. **Provenance unification (WP4):** Point `build_manuscript`, `frozen_manifest.json`, and `results` hashes to **one** canonical figure PNG directory (eliminating the `artifacts/figures/publication/final/*.png` vs `artifacts/figures/publication/*.png` split).

---

## 3. WP5 — Empirical Evaluation: LaTeX (`pdflatex` + `bibtex`) vs ReportLab (`build_manuscript.py`)

Compiled representative arXiv prototype `/mnt/f/warehouse/jaxfne/v0513_campaign/g0_latex_prototype_2026-12-06.pdf` (`3` pages, `744,166` B, `pdflatex` TeX Live 2025 + `bibtex`) and compared directly against the patched ReportLab build (`g0_manuscript_review_2026-12-06.pdf`):

| Criterion | Patched ReportLab (`scripts/build_manuscript.py`) | arXiv `pdflatex` + `bibtex` Prototype |
|---|---|---|
| **Document integrity (`\|...\|` prose)** | Required explicit `_is_markdown_table()` guard after silently dropping 10–11 lines per paragraph (`p.22`, `p.26`). | Native LaTeX math `$|\Delta V_m|$` and `tabular`/`booktabs` environments never collide; zero prose loss. |
| **Mathematics & inline markup** | No LaTeX math engine; required custom `_inline_markup()` regex for `` `code` `` and `**bold**`; `$H$` renders literally. | Native `amsmath`/`amssymb` display & inline equations, `\mathfrak{M}_{\mathrm{adm}}`, `\mathcal{O}_k`, zero raw markup. |
| **Title, cross-refs & bibliography** | Hardcoded header; no `\ref` numbering; duplicated manual reference lists in `introduction.md` & `discussion.md`. | Native `\maketitle`, `\label`/`\ref`, `natbib` + single `.bib` (`0` `??` citations, DOI-ready). |
| **arXiv `C12` & maintenance** | Custom 564-line parser that still cannot render LaTeX math cleanly. | Standard arXiv TeX Live `pdflatex` + `bibtex` (`article`, `amsmath`, `booktabs`, `geometry`, `hyperref`, `natbib` all verified installed on `vlix`). |

**Recommendation (WP5):** **Migrate `G-0` manuscript compilation to the standard `pdflatex` + `bibtex` pipeline** for the major revision (retaining `build_manuscript.py` with the `_is_markdown_table()` P0 fix only as a legacy check until migration completes).
