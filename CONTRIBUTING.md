# Contributing to jaxfne

Thank you for contributing to `jaxfne`.

## Issues and Support

- Report bugs, numerical discrepancies, or installation problems via [GitHub Issues](https://github.com/HNXJ/jaxfne/issues) with a minimal reproducing script, `jaxfne.__version__`, Python/JAX versions, and backend (`cpu` or `cuda`).
- Follow standard collaborative conduct: keep discussions constructive, evidence-based, and reproducible.

## Development Setup

```bash
git clone https://github.com/HNXJ/jaxfne.git
cd jaxfne
pip install -e ".[dev,viz]"
```

See [docs/start/install.md](docs/start/install.md) for platform notes and optional extras.

## Verification and Pull Requests

1. Add focused tests under `tests/` (bugs require a failing test before the fix).
2. Run local verification before opening a pull request:
   - Fast architectural gate: `python scripts/run_test_gate.py dev`
   - Documentation & hygiene gate: `python scripts/run_test_gate.py docs`
   - Vocabulary audit: `python scripts/audit_vocabulary.py --check`
   - Full CPU suite: `JAX_PLATFORMS=cpu python scripts/run_test_gate.py broad`
   - Strict documentation build: `mkdocs build --strict`
3. Extending `jaxfne`:
   - **Emitters / channels:** register in `jaxfne/emitter_registry.py`, classify in `jaxfne/public_surface.py`, test `dt_ms` invariance and `x64`, and document in `docs/reference/api/model/emitters.md`.
   - **HDP / PK-PD / multiscale rules:** use `register_hdp_rule` (`jaxfne/hdp_rule.py`), test fixed-`W` controls, inhibition bounds, and `step_idx == 0` rate scaling.
   - **Field / analysis operators:** declare SI units vs `RELATIVE_PROXY`, guard autodiff at zero, and test null controls.
4. Target pull requests against `dev` with concise descriptions and observed check outputs.

## License and Citation

- Licensed under the MIT License ([LICENSE](LICENSE)).
- Citation metadata: [CITATION.cff](CITATION.cff).
