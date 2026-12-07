# Lee, Pennartz & Mejias (2025) — P2 Port Specification

## Stage 0 vs Stage 1 Scope

- **Stage 0 (Fig. 7 combinatorial motif search — executable now without core edits):** `lee2025_motif_check.py` evaluates all `512 x 64 = 32,768` `(W, input)` configurations of Eq. 1 ($\tau = 20\text{ ms}$, `ReLU`) across `BU = TD`, `BU > TD`, and `BU < TD`.
- **Stage 0b (jaxfne public-API `emitter="rate"` microcircuit wiring):** `build_microcircuit_spec` constructs the 4-type (`E, PV, SST, VIP`) L2/3 microcircuit via `NeuronalTensor + RuntimeConfiguration(emitter="rate") -> construct -> Model -> simulate -> Signals` under the declared `threshold_linear` stand-in **S1**.

## Declared Core Gaps (Blocking Stage 1 Fig. 6 Training/Silencing)

- **G1 (Zero-intercept `ReLU` transfer in `jaxfne/emitters_rate.py`):** `RATE_TRANSFER_FUNCTIONS` currently provides `threshold_linear` (`max(0, 1 + gain * x)`, normalized to `phi(0) = 1`), `sigmoid`, and `x_over_one_minus_exp`, whereas Lee et al. (2025) Eq. 1 uses zero-intercept `ReLU(x) = max(0, x)` (`phi(0) = 0`) so unstimulated PE units rest at `0`. Adding `"relu"` to `jaxfne/emitters_rate.py` is a small future core change (deferred under current core-code hold).
- **G2 (Inter-area Hebbian learning rule Eq. 2):** Requires an HDP realization `dW/dt = F_W(r_{PE+}, r_{PE-}, r_{Rep})`.
- **G3 (Training dataset & hyperparameters):** Grayscale CIFAR-10 (`2560` images, `100` presentations, batch `64`) and $\gamma_w$, `dt`, `W_init` (`unknown` in main text; requires `CoCoPC` / S1 Table inspection).
