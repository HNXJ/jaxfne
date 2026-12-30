---
name: jaxfne-plasticity
description: Enable, disable, clamp or mask HDP plasticity (dW/dt = F_W(H, ...)) with explicit controls.
metadata:
  audience: agents
---
# jaxfne plasticity

## WHEN
Any run where weights change: HDP rules, masks, frozen controls, clamps.

## AUTHORITIES
1. Live capability discovery: `jaxfne.public_surface.discover_capabilities("plasticity")` (HDP is `dW/dt = F_W(H, ...)`).
2. Live code: `jaxfne.hdp_network` (`projection_mask`, `enable_plasticity`,
   `disable_plasticity`, `clamp_plasticity`, `pin_projection_weights`), `Configuration.hdp`,
   and registered `H`-state rules (`pkpd_modulation`, `ion_nernst_k_accumulation` via `jaxfne.multiscale.register_ion_nernst_hdp_rule`, `register_macro_bridge_rule`).

## TUNE
- API: `jaxfne.optim`, `jaxfne.objectives` (`Objective`, `rate_targets`, `EdgeParameterSpec`/`MatrixParameterSpec`, `Model.tune()`), provenance frozen via `with_trained_weights`.
- `Model.tune()` accepts `optax_adam`, `optax_adamw`, `optax_sgd`, or raw `optax.GradientTransformation`; non-`supervised` `agsdr_optax_transform` modes are refused by `Model.tune()` (and `supervised` is pass-through) — use a direct loop passing `aux_updates=...`. For stochastic decentralized plasticity, `from jaxfne.optim.gsdr import gsdr_mcdp_transform` gives the MCDP Optax transform (the attribute `jaxfne.optim.gsdr` is a function that hides the module).
- `0.5.19+` sign-preserving HDP/homeostatic bounds: plasticity updates with `eta != 0` stop at zero instead of crossing sign, and E/I class is determined by weight sign rather than receptor index.
- Black-box optimizers (`agsdr` / evolutionary) score each candidate with its own simulation seed unless shared seeds are requested; always re-evaluate `best_parameters` on fresh independent seeds before claiming improvement. Route verification to `jaxfne-verify`.

## RULES
- Every plastic result needs a fixed-W control on the identical realized network.
- Masks select edges by realized ownership (`jaxfne.ensemble_edge_ownership` for ensembles);
  never by guessed index ranges.
- `hdp_params` is a compatibility transport; name the semantic group you change.
- Stored != plastic != free != optimizer-exposed parameters.

## STEPS
1. Build one realized network; copy it per arm (same `W0`).
2. Plastic arm: `hdp_params`; control: `disable_plasticity(hp)` (a rule without a
   `k_w` default raises; use an all-zero mask instead).
3. Partial: `m = projection_mask(n_edges, values=...)`, then `disable_plasticity(hp, mask=m)`
   or `clamp_plasticity(hp, mask=m, value=v)` with `pin_projection_weights`.
4. Capture `w_final`/`w_trace` per arm (`jaxfne-state` rule on diagnostics).

## STOP
- Arms built from different realizations; a mask whose length is not `n_edges`.

## VERIFY
- Control arm `W` bit-equal to `W0`; plastic arm `W` differs; masked edges unchanged.

## DONE
- Per-arm weight change with its control, on one realized network.
