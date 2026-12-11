# Reproducing the Manuscript Figures and PDFs (`paper/source_to_field`)

All 32 manuscript figures (`fig01.pdf`--`fig12.pdf`, `figS01.pdf`--`figS20.pdf`) and both PDFs (`main.pdf`, `supplement.pdf`) can be regenerated from a clean checkout without external private caches using the archived inputs in `paper/source_to_field/data/`.

## 1. Regenerate All 32 Figures

```bash
python paper/source_to_field/build_figures.py --all
```

Optional flags:
- `--data-dir <path>` (or env `JAXFNE_PREPRINT_DATA`): override the default `paper/source_to_field/data` input directory.
- `--out-dir <path>`: override the output `paper/source_to_field/figures` directory.
- `--manifest <path>`: write a JSON build/overlap-check manifest.

## 2. Run Executable Worked Examples

```bash
python paper/source_to_field/worked_examples.py --examples-only
```

## 3. Compile `main.pdf` and `supplement.pdf`

```bash
cd paper/source_to_field
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex

pdflatex -interaction=nonstopmode supplement.tex
bibtex supplement
pdflatex -interaction=nonstopmode supplement.tex
pdflatex -interaction=nonstopmode supplement.tex
```
