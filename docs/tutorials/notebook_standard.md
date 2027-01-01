# jaxfne Colab Notebook Standard

jaxfne tutorials are Colab-ready Jupyter notebooks that teach the source-to-field/readout workflow. This page defines the standard all tutorial notebooks follow.

## Core Rules

### 1. Installation Cell (First Code Cell)

Every notebook **must** start with:

```bash
!pip install jaxfne
```

### 2. Version Verification (Second Code Cell)

The second code cell **must** verify installation:

```python
import jaxfne
print(f"jaxfne version: {jaxfne.__version__}")
```

### 3. No Private Paths

Notebooks should avoid:
- Absolute paths like `/Users/your-name/...`
- Local-only data paths
- Private credentials or API keys

Use relative paths or public example data only.

### 4. CPU-Safe

Notebooks should run on CPU without GPU requirement. jaxfne is CPU-safe by default.

### 5. Outputs Cleared Before Commit

Notebooks **must** have empty outputs when committed to the repository. Output is regenerated when users run the notebook in Colab or locally.

Use `Kernel → Clear all outputs` in Jupyter before committing.

### 6. Reproducible Output Bundles

When applicable, notebooks **should** demonstrate and inspect jaxfne's output bundles:

```python
# Run simulation (jtfne.simulate(model, sim) is equivalent to model.simulate(sim);
# use the free function for consistency with the rest of the tutorial set)
signals = jtfne.simulate(model, sim)

# Inspect manifest
manifest = model.manifest(signals)
print(f"Simulation complete. Manifest keys: {list(manifest.keys())[:5]}")
```

### 7. Public Vocabulary

Notebooks **must** use the canonical vocabulary in repository file
`artifacts/control/vocabulary/JAXFNE_VOCABULARY.md` (private to the checkout; summarized here):

- **proxy**: readout without calibrated physical units
- **calibrated**: only with an explicit calibration receipt
- **source → field → probe**: standard pipeline terminology
- **relative**: default output status within the model

**Avoid:** generic meta-words (`doctrine`, `truth`, `framework` as filler),
undeclared placeholders, and equating proxies with physical measurements.

Always frame readouts as computational or declared proxy rather than as validated physical measurements without supporting validation workflow and evidence.

## Notebook Structure

Every tutorial notebook **should** follow this structure:

1. **Title and overview** (markdown)
2. **Install jaxfne** (code cell: `!pip install jaxfne`)
3. **Verify installation** (code cell: import and print version)
4. **Imports** (markdown heading + code cells)
5. **Configuration** (markdown + code cells to set up model)
6. **Simulation** (markdown + code cells to run example)
7. **Inspection** (markdown + code cells to examine outputs)
8. **Next steps** (markdown with links to other tutorials/docs)

## Template

See `artifacts/tutorials/templates/jaxfne_notebook_template.ipynb` for a minimal working template.

## Validation

Before pushing a notebook:

1. **Clear outputs:** `Kernel → Clear all outputs`
2. **Run top-to-bottom:** Press `Ctrl+F9` to run all cells
3. **Check for private paths:** Search notebook for `/Users/`, `/home/`, or absolute paths
4. **Verify first cell:** Confirm it contains `!pip install jaxfne`
5. **Inspect vocabulary:** Check that internal terms are not used

## Colab-Ready Checklist

- [ ] First code cell: `!pip install jaxfne`
- [ ] Second code cell: Version verification
- [ ] No absolute/private paths
- [ ] CPU-safe (no GPU requirement)
- [ ] Outputs cleared
- [ ] Public vocabulary throughout
- [ ] Runs top-to-bottom without errors
- [ ] Includes section headings and markdown explanations
- [ ] Links to relevant docs/guides at the end

## Example Notebooks

Legacy notebooks present under `artifacts/legacy/notebooks/`:

1. **01_single_neuron_multimodal** (`01_single_neuron_multimodal.ipynb`): Single Izhikevich neuron with spikes, voltage, LFP-proxy
2. **02_two_neuron_ei_multimodal** (`02_two_neuron_ei_multimodal.ipynb`): Excitatory-inhibitory pair, recurrent coupling
3. **03_network_100_ei_multimodal** (`03_network_100_ei_multimodal.ipynb`): Balanced network (100 neurons), population dynamics

Earlier stack entries without notebooks under `artifacts/legacy/notebooks/` (superseded by the cumulative track in [Tutorials Overview](index.md)):

4. **04_v1_column**: Laminar V1 column (six layers), depth-specific readouts
5. **05_v1_pfc_dual_column**: Two-column cross-area model, trial-chained HDP carryover

Also under `artifacts/legacy/notebooks/`: `00_template_colab.ipynb` and `v030/` (`v0301_single_izhikevich_neuron.ipynb`, `v0302_single_neuron_parameter_sweep.ipynb`).

Each notebook teaches a progressively more complex workflow using the same source-to-field/readout model.

## Next Steps

- **[Tutorials Overview](index.md)**: All tutorial notebooks
- **[Calibration](../guides/state/calibration.md)**: Preparing outputs for validation
- **[Guides](../guides/index.md)**: Detailed documentation
