# `G-0` Work Package 1 — Mathematical Formulation Specification (`2026-12-06`)

> **Scope:** Replaces the false universal factorization claim in `methods.md:5` with an **admissible operator-composition formalism** $\mathcal{M}_\theta = \mathcal{O}_k \circ \cdots \circ \mathcal{O}_1 \in \mathfrak{M}_{\mathrm{adm}}$ grounded in `tfne/2` (`docs/theory/doctrine/tfne_algebra.md`) and `JaxFNE` `v0.5.13` implementation reality. **Zero runtime code changes are made here.**

---

## 1. Compatibility Assessment: Admissible Compositions vs Sealed `tfne/2` Doctrine

In `docs/theory/doctrine/tfne_algebra.md:19-28`, a TFNE model has specification form $x : \mathcal{A} : y$ and realized discrete-time execution normal form:
$$
\mathcal{A} \longrightarrow (s, h_0), \qquad (h_t, x_t; s) \longmapsto (h_{t+1}, y_t).
$$
Hamm's proposed family of admissible operator compositions:
$$
\mathcal{M}_\theta = \mathcal{O}_k \circ \cdots \circ \mathcal{O}_1, \qquad \mathcal{M}_\theta \in \mathfrak{M}_{\mathrm{adm}},
$$
is **fully compatible** with `tfne/2` and resolves `methods.md:5`'s contradiction because:
1. It treats $(X, H) \to S \to Q \to F \to \Phi \to P \to Y$ as **one admissible composition** (the Izhikevich point-emitter + laminar-proxy route), rather than a universal law for all `JaxFNE` models.
2. It accommodates distinct admissible compositions (`kernel_lfp`: `spikes -> cable_kernel -> Phi_LFP`; `Protocol C`: `V_m -> wave_estimator`; `AdEx`/`HH`: `(h_t, x_t; s) -> (h_{t+1}, X_t)` without `F`/`P`) via explicit domain/state/unit **admissibility predicates** $\mathrm{Adm}(\mathcal{O}_{j+1}, \mathcal{O}_j)$.

---

## 2. Four-Tier Scope Matrix (General Formalism -> Implemented -> Validated -> Unsupported)

| Tier | Scope & Definitions | Exact Code / Receipt Anchors |
|---|---|---|
| **1. General Formalism** ($\mathfrak{M}_{\mathrm{adm}}$) | Typed state/signal spaces $(X, H, \mathfrak{s}, Q, \Phi, Y)$, domain/unit signatures (Relative vs `[0,1]` vs `mm`/`um`/`m`), pairwise admissibility $\mathrm{Adm}(\mathcal{O}_{j+1}, \mathcal{O}_j)$, downstream observation purity (no $Y \to X$ feedback unless explicit opt-in hook), and reduction identities ($H_K = 1$, $\Gamma_H = I$, $\tau = 0$, observation-off). | `docs/theory/doctrine/tfne_algebra.md`, `tfne_containment_architecture.md`, `relative_quantity_grammar.md` |
| **2. Implemented Subset** (`v0.5.13`) | **Izhikevich route:** standard `0.04 v^2 + 5 v + 140 - u + I` (`IZH_V_LIN_STANDARD=5.0, IZH_V_CONST_STANDARD=140.0`) **plus** `VIP`/`I` class-1 branch `0.04 v^2 + 4.1 v + 108` (`emitters.py:138-151, 324`); supports $S \to Q \to F \to \Phi \to P \to Y$, classical (`:1544`), owned `E3`/`E5` `D1`/`D2a` (`:2034`), `rbd` (`:2652`), and `HDP` (`:3424, :3972`) with `delay_steps >= 0`, whereas standalone `D1`/`D2a`/`D2b` reject `delay_steps > 0` (`:1779, 1923, 2326`). **AdEx route:** conductance-based + `VIP` (`Pronneke2015`) + per-layer `poisson_drive`; refuses `field`/`probe` at construction (`_construct_adex.py:35-100, 210-225`). **HH route:** `construct_hh_model` (`_construct_hh.py:168-315`, `_construct_core.py:1571-1577`) accepts `.field()`/`.probe()` at construction but leaves `sources`/`field` unrecorded at simulation (`_model_simulate.py:2826-2833`). **HDP discrete map (`emitters.py:4273-4413`):** boost $1 + g_{\mathrm{boost}}\max(0, 1 - h_{\mathrm{readout}})$ reads previous-step `h_readout` (`:4293`); $\rho_{\mathrm{passive}} / \max(H^2, 10^{-8})$ (`:4316-4317`); pure-barrier fixed point $H^* = 5.05$ (`tests/test_hdp_barrier_equilibrium.py:93`); clipped weight-magnitude update $\lvert w\rvert_{t+1} = \mathrm{clip}(\lvert w_t\rvert + \Delta t \cdot dw, w_{\mathrm{floor}}, w_{\mathrm{ceiling}})$, $w_{t+1} = \mathrm{sign}(w_t)\lvert w\rvert_{t+1}$ (`:4364-4374`); discrete `C_spike` drain (`:4401-4413`). **Field proxies (`fields/proxy.py:1370-1401`):** `csd_tensor` computes $-\partial^2 \Phi / \partial z^2$ (`mode="edge"`), estimating $q/\sigma_e$ (no $\sigma_e$). **Kernel LFP (`fields/kernel_lfp.py`):** separate `spikes -> cable_kernel -> LFP` path ($\sum i_m = 0$). **Unit layers:** `[0,1]` TFNE fractions -> `mm` realized `(x,y,z)` -> relative `z/H` in `proxy.py` -> `um` in `kernel_lfp.py` -> `m` in `head.py`. | `jaxfne/emitters.py`, `_construct_adex.py`, `_construct_hh.py`, `_model_simulate.py`, `fields/proxy.py`, `fields/kernel_lfp.py`, `fields/head.py` |
| **3. Validated Subset** (Historical `v0.4.17` vs `v0.5.10–0.5.13`) | **Historical `v0.4.17` frozen evidence (`CL-01..CL-21`):** `C3` `60/60 NO_WAVE` (`O-FIG05` darwin PNG stale post-`865e74bb`, Linux-CI qualified), `A-1a` `48/48` + `5/5`, `A-1b` `45/45 NO_POSITIVE_DOMAIN`, `A-2` (`38/40`, `gamma*=1.0`, `10/12`), `A-3` boundedness, `D3` `9/9 NO_ADAPTATION`, `H4` negative (`P3`), `W3b` unresolved (`N_S=0, N_X=1944`), `E5` `3/3 HIERARCHICAL_PROPAGATION` (`noise_scale=0.0` nominal seeds). **`v0.5.10–0.5.13` evidence:** `E2-PING` (`V1` `0/5`, `~7.22 Hz` harmonic comb), `E2-SSA` (`V2` `SI=-0.084`, `swap_max=0.426`), `AT-10-N20` (`CL-22,23,26` `at_head: false`), balanced preset (`tests/test_balanced_preset_acceptance.py` `6/6` CPU), `P-056` `BOUNDED` (`N=4,000` 4-class AdEx + `L1`), `N=66,552` CUDA smoke, `9,509` CPU / `124` CUDA tests. | `publication_claim_ledger.json`, `v0_5_13_release_receipt.json` |
| **4. Unsupported / Refused Combinations** | `AdEx` + `field()`/`probe()` (construct refusal, `_construct_adex.py:210-225`); `HH` + `field()`/`probe()` (`sources`/`field` unrecorded at simulate, `_model_simulate.py:2826-2833`); standalone `D1`/`D2a`/`D2b` + `delay_steps > 0` (`emitters.py:1779, 1923, 2326`); mixed-family tensors (`neuronal_tensor.py:2945-2954`, `task-mixfam` held); `tfne/2` syntactic gaps (`S6, S8, S9, S11–S14, S25`); `Model.tune` differentiable route (`P-052`); `W3b` active closed-loop HDP stability (`S=0, X=1944`). | `emitters.py`, `_construct_adex.py`, `_model_simulate.py`, `neuronal_tensor.py:2945-2954`, `tfne_algebra.md:163-174` |

---

## 3. Unified Collision-Free Notation & Protocol Disambiguation

| Old Colliding Symbol | Unified `G-0` Symbol | Meaning & Domain |
|---|---|---|
| `x` (input vs neural state) | $x_t$ (upstream input), $X_t = (v_t, u_t, s^{\mathrm{syn}}_t, r_t)$ (neural state) | External drives/stimuli vs emitter state trajectory (`u_t \in X_t` is recovery, not $H$) |
| `u` (recovery vs input) | $u_t$ (recovery only) | Emitter recovery variable; upstream input is $x_t$ |
| `s` (static vs spikes) | $\mathfrak{s}$ (static realized spec), $r_t \in \{0,1\}^N$ (spike vector) | Topology/params/geometry vs binary spikes |
| `P` (proportions vs probe) | $\pi$ (cell-type proportions), $\mathcal{P}_\eta$ (probe operator) | Realization proportions vs downstream readout probe |
| `F` (field vs $F_H/F_W$) | $\mathcal{F}_\gamma$ (field operator), $\mathcal{G}_H, \mathcal{G}_W$ (HDP generators) | Field projection vs hidden-state/weight update maps |
| `Phi` (field vs ephaptic) | $\Phi_t$ (field proxy), $\Lambda_{\mathrm{lat}}(v_t)$ (lateral voltage coupling) | Downstream field vs `hdp_rules_ephaptic.py` lateral coupling |
| `V1`/`V2` (colliding protocol tags) | **`E2-PING` / `E2-SSA`** (executed) vs **`RC-1` / `RP-1`** (deferred) | Eliminates `methods.md:216` vs `discussion.md:33` / `S18` naming collision |
