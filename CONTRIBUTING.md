# Contributing to jaxfne

Thank you for contributing to `jaxfne`.

## Issues and Support

- Report bugs, numerical discrepancies, or installation problems via [GitHub Issues](https://github.com/HNXJ/jaxfne/issues) with a minimal reproducing script, `jaxfne.__version__`, Python/JAX versions, and backend (`cpu` or `cuda`).
- Follow standard collaborative conduct: keep discussions constructive, evidence-based, and reproducible.

## Development Setup

```bash
git clone https://github.com/HNXJ/jaxfne.git
cd jaxfne
pip install -e ".[dev,viz,opt]"
```

See [docs/start/install.md](docs/start/install.md) for platform notes and optional extras.

## Verification and Pull Requests

1. Add focused tests under `tests/` (bugs require a failing test before the fix).
2. Run local verification before opening a pull request:
   - Fast architectural gate: `python scripts/run_test_gate.py dev`
   - Full CPU suite: `JAX_PLATFORMS=cpu python scripts/run_test_gate.py broad`
   - Strict documentation build: `mkdocs build --strict`
3. Target pull requests against `dev` with concise descriptions and observed check outputs.

## License and Citation

- Licensed under the MIT License ([LICENSE](LICENSE)).
- Citation metadata: [CITATION.cff](CITATION.cff).
