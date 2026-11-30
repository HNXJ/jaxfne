- `fields.kernel_lfp`: hybrid kernel LFP (Hagen et al. 2016). Vertical passive cable cells (`cable_cell`, and `profile_cell` from depth profiles of membrane area and axial-equivalent diameter, with a per-compartment `area_factor`), area-weighted synapse placement by depth, exact passive cable response and transmembrane currents, line-source potentials averaged over lateral cell distances, per-synapse laminar kernels in mV, and their convolution with network spike counts. Every biophysical value is a required argument; invalid values are refused.
- `fields.hagen2016_cells`: the Hagen et al. (2016) hybrid-LFP morphologies reduced to 10 µm depth profiles (SHA-256 of each source file recorded), and `hagen2016_cell(population, target_bounds_um)` placing a population's cell in a column with given layer boundaries.
- The dashboard has a Notebooks tab: each paper replication as one notebook that remakes the paper's figures
  (CAMINOS Cell Reports and PLoS Comput Biol 2026 first), exported by `scripts/export_dashboard_notebook.py`
  with the code shown. Each CAMINOS notebook opens with its network built and run live in jaxfne
  (`Configuration`, `construct`, `Model.simulate`); PLoS Fig 1E reads the P6 jaxfne runs.
- `BackgroundNoise` (Poisson event current: `rate_hz`, `amplitude`, required `seed`, `target`) and the
  `NeuronalTensor` fields `baseline_drive` and `background_noise`, realized on the Izhikevich route and
  recorded as `realized_drive` and `realized_noise` in the metadata and manifest. A caller's
  `Simulation(background_noise=)` or `poisson_drive` replaces the preset's noise; both together,
  continuation, `SpikeTrainInput` and every other emitter family refuse it. New preset
  `canonical-v1-column-1000n-balanced` meets the P-BALANCED bounds on seeds 0-4 (E rate 8.9-9.1 Hz,
  CV_ISI 0.74-0.76, |r_sc| <= 0.08, inhibition x2 shift 0.24-0.26).
