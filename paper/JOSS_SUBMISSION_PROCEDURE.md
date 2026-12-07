# JOSS v0.5.13 Submission Readiness & Zenodo Version DOI Procedure

> **Status:** Technical prerequisites complete (`joss_paper_preview.pdf`, `4` pages, `239,230` B, `SHA-256: 48b213c1b3d504abfcb550e25369ec86810df7d245d59750132f5311198dd928`, `0` unresolved `??` citations). **No reserved publication or DOI action has been executed.**

---

## 1. Consolidated `[OWNER-FILL]` Metadata Fields

### 1.1 `paper/paper.md` (lines `10–16`, `54`)

Replace the `[OWNER-FILL: ...]` placeholders in `paper/paper.md`:

```yaml
authors:
  - name: '<Full Name>'
    orcid: '<0000-0000-0000-0000>'
    corresponding: true
    affiliation: 1
affiliations:
  - name: '<Institution, City, Country>'
    index: 1
```

And at `# Acknowledgements` (line `54`):

```markdown
# Acknowledgements

<Funding and contributor acknowledgements, or `None.`>
```

### 1.2 `CITATION.cff` (`lines 6, 10, 29`)

- `date-released: "2026-12-06"` (`CITATION.cff:6`, verified against `v0.5.13` tag `2026-12-06T03:56:48Z`, GitHub Release `2026-12-06T03:57:20Z`, PyPI upload `2026-12-06T03:57:41Z`, `artifacts/release/v0_5_13_release_receipt.json`).
- Keep **only** the concept DOI `10.5281/zenodo.21448155` in `CITATION.cff` (`tests/test_citation_cff.py:35` forbids any other Zenodo DOI in `CITATION.cff`); record the minted `v0.5.13` version DOI on the JOSS submission form (and in `paper/paper.md` if cited).

---

## 2. Step-by-Step `v0.5.13` Zenodo Version DOI Procedure

1. **Verify GitHub Release `v0.5.13` & live Zenodo versions (checked `2026-12-06`):**
   - GitHub Release: `https://github.com/HNXJ/jaxfne/releases/tag/v0.5.13` (`3ecdf83f` -> `64531e43`, matching `main` `688268b6` tree `100790a8`).
   - Live Zenodo API (`https://zenodo.org/api/records?q=conceptrecid:21448155&all_versions=true`): latest archived version is **`v0.5.9`** (`10.5281/zenodo.23966035`, `2026-11-05`). **No `v0.5.10–v0.5.13` deposits exist** (GitHub–Zenodo webhook stopped after `v0.5.9`), so creating one `v0.5.13` **New version** deposit under `21448155` will not duplicate an existing record.
2. **Create a new Zenodo version under concept DOI `10.5281/zenodo.21448155`:**
   - Click **New version** on concept record `21448155`, upload the exact GitHub Release `v0.5.13` source tarball (`jaxfne-0.5.13.tar.gz` / `v0.5.13.tar.gz`), set Version `0.5.13`, Publication date `2026-12-06`, License `MIT`, and verify author/ORCID metadata.
3. **Reserve/Mint the `v0.5.13` version DOI (owner-only action):** Publish the Zenodo `v0.5.13` version deposit and record the newly assigned version DOI (e.g., `10.5281/zenodo.<version_id>`).
4. **Sync metadata & inspect final JOSS-rendered PDF:**
   - Fill `paper/paper.md` lines `10–16, 54`, commit, and push to the target GitHub branch (`main` / `dev`) before submitting in Step 5 (`main` `688268b6` currently holds `[OWNER-FILL]`).
   - Inspect `paper/paper.md:10-16, 54` directly, then render and visually inspect the final manuscript using the **JOSS OpenJournals renderer** (`openjournals/inara` / JOSS template) — a generic `pandoc --citeproc` preview does not establish JOSS template conformity — and confirm `0` `[OWNER-FILL]` or `??` hits.
5. **Submit to JOSS (owner-only action):** Open the submission at `https://joss.theoj.org/papers/new` referencing `https://github.com/HNXJ/jaxfne` (`paper/paper.md`) and the `v0.5.13` Zenodo archive DOI.
