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

### 1.2 `CITATION.cff` (lines `6`, `10`)

- Update `date-released: "2026-12-04"` (`CITATION.cff:6`) to `"2026-12-06"` (the `v0.5.13` PyPI/GitHub release date).
- Keep concept DOI `10.5281/zenodo.21448155` in `identifiers` (`CITATION.cff:29`), and optionally update top-level `doi:` (`CITATION.cff:10`) or add the minted `v0.5.13` version DOI once Zenodo assigns it.

---

## 2. Step-by-Step `v0.5.13` Zenodo Version DOI Procedure

1. **Verify GitHub Release `v0.5.13` target:** Confirm the release at `https://github.com/HNXJ/jaxfne/releases/tag/v0.5.13` (tag `3ecdf83f` pointing to `RC_SHA` `64531e43`, matching `main` merge `688268b6` tree `100790a8`).
2. **Create a new Zenodo version under concept DOI `10.5281/zenodo.21448155`:**
   - If the GitHub-Zenodo webhook already auto-deposited `v0.5.13`, open the `HNXJ/jaxfne` concept record `21448155` in Zenodo and verify the `v0.5.13` draft/record.
   - Otherwise, click **New version** on concept record `21448155`, upload the exact GitHub Release `v0.5.13` source tarball (`jaxfne-0.5.13.tar.gz` / `v0.5.13.tar.gz`), set Version `0.5.13`, Publication date `2026-12-06`, License `MIT`, and verify author/ORCID metadata.
3. **Reserve/Mint the `v0.5.13` version DOI (owner-only action):** Publish the Zenodo `v0.5.13` version deposit and record the newly assigned version DOI (e.g., `10.5281/zenodo.<version_id>`).
4. **Sync metadata & rebuild JOSS PDF:**
   - Fill `paper/paper.md` lines `10–16, 54`, update `CITATION.cff`, and record the `v0.5.13` version DOI.
   - Inspect `paper/paper.md:10-16, 54` directly (vanilla `pandoc --citeproc` omits YAML `authors:`/`affiliations:` from body text), rebuild the JOSS PDF (or via the JOSS OpenJournals Docker/template), and confirm `0` `[OWNER-FILL]` or `??` hits.
5. **Submit to JOSS (owner-only action):** Open the submission at `https://joss.theoj.org/papers/new` referencing `https://github.com/HNXJ/jaxfne` (`paper/paper.md`) and the `v0.5.13` Zenodo archive DOI.
