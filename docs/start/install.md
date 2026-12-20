# Install

## PyPI

```bash
pip install -U jaxfne
```

The published **PyPI** release is **`jaxfne==0.5.17`** (tag `v0.5.17`),
built from commit `13d516db`. The previous release is **`0.5.16`**
(tag `v0.5.16`). Source version **`0.5.18`** on `dev` is an unpublished
**release candidate** awaiting owner authorization for `main` promotion,
tagging, and PyPI publication. The
**development** public API on `dev` is documented in
[Public API contract](../reference/public_surface_contract.md) (210-symbol surface). To pin
the published PyPI release explicitly:

```bash
pip install "jaxfne==0.5.17"
```

For a development checkout, use the editable install below and check
`jaxfne.__version__` against the version in `pyproject.toml`.

Optional extras:

```bash
pip install "jaxfne[viz]"      # plotting (matplotlib, plotly)
pip install "jaxfne[opt]"      # Optax adapters
pip install "jaxfne[jaxley]"   # Jaxley bridge
pip install "jaxfne[jax-fem]"  # JAX-FEM bridge (optional; GPLv3)
pip install "jaxfne[io]"       # NWB/PyNWB I/O helpers
pip install "jaxfne[jnwb]"     # jnwb integration (Python >= 3.12)
pip install "jaxfne[all]"      # all optional non-dev extras
pip install "jaxfne[dev]"      # tests and lint helpers
```

## Source checkout

```bash
git clone https://github.com/HNXJ/jaxfne.git
cd jaxfne
pip install -e .[dev,viz,opt]
```

## Verify

```python
import jaxfne as jtfne
print(jtfne.__version__)
```
