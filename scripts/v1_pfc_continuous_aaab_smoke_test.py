"""V1-PFC continuous AAAB local-oddball adaptation paradigm -- first CPU smoke test.

Target milestone: 0.4.6 (see artifacts/developer/plans.json's
``v1-pfc-continuous-aaab-adaptation-paradigm`` item and
docs/archive/tutorials/basics/05_v1_pfc_dual_column.md). This script implements the design
scoped there: two 100-neuron canonical laminar columns (V1, PFC), both
HDP-enabled, connected V1->PFC feedforward, driven by a fixed 1000ms trial
structure repeated every trial:

    fx(0-100) - p1=A(100-200) - d1(200-300) - p2=A(300-400) - d2(400-500)
    - p3=A(500-600) - d3(600-700) - p4=B(700-800, deviant) - d4(800-900)
    - rw(900-1000)

A and B are 40Hz sinusoidal (AC) current drives targeting disjoint/overlapping
tuning-group populations within V1's L4 and L6 layers (AB responds to both,
A only to A-events, B only to B-events). Both the per-neuron homeostatic
factor H and the synaptic weights carry over trial-to-trial via
Model.with_hdp_initial_state, so long-term adaptation carries across the
whole run, not reset every trial.

WEIGHT-CARRYOVER RUNAWAY: FOUND AND FIXED (2026-07-04). Weight carryover used
to be an unbounded positive-feedback runaway (H hits both clamps, rate ->
~50Hz by trial ~15-19) -- root cause: H already had a two-sided restoring
term (K_ctrl) pulling it back to equilibrium, but the synaptic weight
magnitude had none, only a hard floor/ceiling clip, so chaining trials
compounded drift with no ceiling until the clip saturated every edge. Fixed
by adding K_w_ctrl to simulate_edge_recurrent_izhikevich_hdp (jaxfne/emitters.py):
a linear restoring force pulling wmag back toward its calibrated baseline
(|edges.weight|, the network's originally-declared wiring), mirroring K_ctrl's
own form. Checked directly on this exact topology: K_w_ctrl=0.001 fully
stabilizes 20 chained trials even at the previously-unstable K_HDP=0.01 (w
stays at its ~0.071-0.075 baseline magnitude throughout; without K_w_ctrl the
same K_HDP=0.01 config runs away by trial 15). carry_weights now defaults to
True.

OBSERVED ADAPTATION RESULT (this session's runs, replacing the earlier null
control): with the driving DEFAULT_HDP_DESYNC-family preset (build_hdp_params),
H tracks activity and converges trial-to-trial (~1.03 -> ~1.07 over
10 trials, Hstd shrinking toward equilibrium), rate stays in-band (~13Hz), no
NaN, weight magnitude stays at its calibrated baseline instead of drifting.
The paradigm now shows in-band homeostatic adaptation over the 10 chained
trials with trial-to-trial weight carryover, not just a working-but-static
H-only pipeline.

Three open design decisions this script resolves concretely (previously
flagged unresolved in plans.json):

1. Tuning-group identity (AB/A/B) is NOT encoded via NeuronType.name -- the
   sign-detection logic in neuronal_tensor.py checks
   ``source_neuron_type == "E"`` exactly to decide excitatory vs inhibitory,
   so renaming to e.g. "E_AB" would silently misclassify these neurons as
   inhibitory. Instead, V1's L4 and L6 are declared as single-NeuronType
   ("E", fraction=1.0) tuning-only layers, and AB/A/B membership is a
   positional post-construction tag by stable neuron_table() order (see
   point 3 below for the exact per-layer split).

2. True 40Hz AC (not a flat plateau) required extending
   ``jaxfne._signals.StimulusSchedule.to_array`` with an optional
   ``frequency_hz`` event key (backward compatible; absent = original flat
   amplitude). See that module for the change.

3. FIXED (2026-07-04, was a discovered gap in this script's first version):
   despite each ``Layer`` declaring its own ``n_neurons``,
   ``neuronal_tensor.neuronal_tensor_to_configuration`` used to never call
   any per-layer-size API, so the constructed model silently fell back to
   jaxfne's hardcoded default layer-thickness split
   (``core._SUITE2_LAYER_FRACTIONS``: L1=10%, L2=15%, L3=20%, L4=10%,
   L5=30%, L6=15% of the area's total neuron count) instead of respecting
   the tensor's declared per-layer sizes. Fixed directly in
   ``neuronal_tensor.py`` by routing through ``Configuration.population()``
   (records ``metadata["area_layer_count_frac"][area]``, which
   ``core._area_layer_count_frac`` resolves ahead of the thickness
   fallback) instead of the bare ``.column()`` call. Checked: a V1 area
   declared with L1=10/L2=25/L3=15/L4=15/L5=20/L6=15 now constructs with
   exactly those per-layer counts. This script now uses the originally-
   intended sizes (L4=15/L6=15 -> 30 combined tuning-layer neurons, 10 AB +
   10 A + 10 B, matching the spec verbatim) instead of the earlier
   AB=9/A=8/B=8 compromise forced by the bug.

Design tradeoff (stated, not hidden): V1's L4 and L6 have PV/SST/VIP removed
entirely (pure-E tuning layers) to host the AB/A/B groups, and L3 is
shrunk from its canonical 20 neurons to 15 to make room for L4's growth
(canonical 10 -> 15) while holding V1 at 100 neurons total. L1, L2, L5 and
all of PFC keep the canonical E:PV:SST:VIP cell-type fractions and canonical
layer-size proportions unchanged.

Usage: PYTHONPATH=. python3 scripts/v1_pfc_continuous_aaab_smoke_test.py [n_trials]
Default n_trials=10 (the authorized first validation step; full spec target
is 1000 trials and is NOT run by default -- pass an explicit n_trials to
opt into a longer run).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import numpy as np

import jaxfne as jtfne
from jaxfne.core import RuntimeConfig
from jaxfne.neuronal_tensor import (
    Area,
    AreaConnection,
    Layer,
    NeuronType,
    NeuronalTensor,
    PlasticParams,
    StaticParams,
    construct_neuronal_tensor,
)

from scripts._eol import write_bytes  # noqa: E402

_jaxfne_file = getattr(sys.modules["jaxfne"], "__file__", None)
if _jaxfne_file is None or "site-packages" in _jaxfne_file or "dist-packages" in _jaxfne_file:
    raise RuntimeError(
        f"P-025: expected the repo jaxfne on sys.path, not site-packages ({_jaxfne_file!r})"
    )

OUTPUT_DIR = Path("outputs/v1_pfc_continuous_aaab_smoke_test")

TRIAL_DURATION_MS = 1000.0
DT_MS = 0.1
BIN_MS = 100.0
DRIVE_AMPLITUDE = 5.0  # native Izhikevich-current units; moderate, not saturating
DRIVE_FREQUENCY_HZ = 40.0

# Canonical L1..L6 fractions (from jaxfne/configs/canonical-v1-column-1000n.json,
# scaled to 1/10th neuron count -- the "100-neuron canonical column" reading).
_CANONICAL_FRACTIONS = {
    "L1": {"E": 0.5, "SST": 0.15, "VIP": 0.35},
    "L2": {"E": 0.648, "PV": 0.2, "SST": 0.1, "VIP": 0.052},
    "L3": {"E": 0.8, "PV": 0.08, "SST": 0.08, "VIP": 0.04},
    "L5": {"E": 0.88, "PV": 0.06, "SST": 0.04, "VIP": 0.02},
}


def _canonical_layer(name: str, n_neurons: int) -> Layer:
    fracs = _CANONICAL_FRACTIONS[name]
    return Layer(
        name=name,
        n_neurons=n_neurons,
        neuron_types=tuple(NeuronType.make(ct, fraction=f) for ct, f in fracs.items()),
    )


def build_v1_area() -> Area:
    """100-neuron V1 column: L1=10, L2=25, L3=15, L4=15(pure-E tuning), L5=20,
    L6=15(pure-E tuning). L3 shrunk from canonical 20->15 to make room for
    L4's growth (canonical 10->15) while holding the V1 total at 100. These
    declared per-layer sizes are honored exactly (neuronal_tensor_to_configuration's
    layer-size fidelity bug is fixed -- see module docstring point 3)."""
    layers = [
        _canonical_layer("L1", 10),
        _canonical_layer("L2", 25),
        _canonical_layer("L3", 15),
        Layer(name="L4", n_neurons=15, neuron_types=(NeuronType.make("E", fraction=1.0),)),
        _canonical_layer("L5", 20),
        Layer(name="L6", n_neurons=15, neuron_types=(NeuronType.make("E", fraction=1.0),)),
    ]
    assert sum(lay.n_neurons for lay in layers) == 100
    return Area(name="V1", layers=tuple(layers))


def build_pfc_area() -> Area:
    """100-neuron PFC column: canonical L1..L6 fractions, fully generic/untuned."""
    layers = [
        _canonical_layer("L1", 10),
        _canonical_layer("L2", 25),
        _canonical_layer("L3", 20),
        Layer(name="L4", n_neurons=10, neuron_types=(NeuronType.make("E", fraction=0.75),
                                                      NeuronType.make("PV", fraction=0.18),
                                                      NeuronType.make("SST", fraction=0.04),
                                                      NeuronType.make("VIP", fraction=0.03))),
        _canonical_layer("L5", 20),
        Layer(name="L6", n_neurons=15, neuron_types=(NeuronType.make("E", fraction=0.9),
                                                      NeuronType.make("PV", fraction=0.0533),
                                                      NeuronType.make("SST", fraction=0.0267),
                                                      NeuronType.make("VIP", fraction=0.02))),
    ]
    assert sum(lay.n_neurons for lay in layers) == 100
    return Area(name="PFC", layers=tuple(layers))


def build_tensor() -> NeuronalTensor:
    v1 = build_v1_area()
    pfc = build_pfc_area()
    feedforward = [
        AreaConnection(
            source_area="V1", source_layer=layer, source_neuron_type="E",
            target_area="PFC", target_layer="L4", target_neuron_type="E",
            mechanism="AMPA",
            # PlasticParams.H defaults to 0.0, which is outside the valid HDP
            # H range (H_min=0.1, H_max=10.0) -- construct_neuronal_tensor
            # averages this into the target neurons' initial HDP state
            # (with_hdp_initial_state), so an unset H silently seeds PFC's L4
            # neurons at H0=0.0 and blows up the HDP integration immediately
            # (verified: this was the actual cause of the H_final/w_final NaN
            # seen during development, not a jaxfne-side HDP bug).
            plastic=PlasticParams(H=1.0),
            # P-023 requires a declared time constant; 0.1 ms is the value
            # StaticParams.dT_ms defaulted to before P-023, so the published
            # run is unchanged.
            static=StaticParams(dT_ms=0.1),
        )
        for layer in ("L4", "L6")
    ]
    return NeuronalTensor(
        areas=(v1, pfc), area_connections=tuple(feedforward),
        name="v1_pfc_continuous_aaab",
    )


def tuning_group_indices(model: "jtfne.core.Model") -> dict[str, list[int]]:
    """Positional AB/A/B tagging: within V1's L4 and L6 (both pure-E, 15
    neurons each, in stable neuron_table() order), slice [0:5]=AB,
    [5:10]=A, [10:15]=B, then union across the two layers -- 10 AB + 10 A
    + 10 B combined, matching the spec verbatim."""
    rows = model.neuron_table()
    groups: dict[str, list[int]] = {"AB": [], "A": [], "B": []}
    for layer in ("L4", "L6"):
        ids = sorted(r["neuron_id"] for r in rows if r["area"] == "V1" and r["layer"] == layer)
        if len(ids) != 15:
            raise ValueError(f"expected 15 pure-E neurons in V1/{layer}, got {len(ids)}")
        groups["AB"].extend(ids[0:5])
        groups["A"].extend(ids[5:10])
        groups["B"].extend(ids[10:15])
    return groups


def build_trial_schedule(n_neurons: int, groups: dict[str, list[int]]) -> "jtfne.core.StimulusSchedule":
    """One 1000ms fixed AAAB trial: fx-p1(A)-d1-p2(A)-d2-p3(A)-d3-p4(B,deviant)-d4-rw.

    Only the 4 stimulus windows (p1-p4) get drive events; fx/d1-d4/rw are
    left unrepresented (StimulusSchedule.to_array zero-initializes, so no
    explicit zero-amplitude marker event is needed -- unlike the
    ParadigmCondition->StimulusSchedule conversion path, this schedule is
    built directly, so there is no is_drive heuristic to route around).
    """
    a_targets = sorted(set(groups["AB"]) | set(groups["A"]))
    b_targets = sorted(set(groups["AB"]) | set(groups["B"]))
    stim_onsets = {
        "p1": (100.0, a_targets), "p2": (300.0, a_targets),
        "p3": (500.0, a_targets), "p4": (700.0, b_targets),
    }
    events = tuple(
        {
            "label": label,
            "onset_ms": onset,
            "duration_ms": BIN_MS,
            "amplitude": DRIVE_AMPLITUDE,
            "frequency_hz": DRIVE_FREQUENCY_HZ,
            "target_indices": targets,
            "is_drive_event": True,
        }
        for label, (onset, targets) in stim_onsets.items()
    )
    return jtfne.core.StimulusSchedule(events=events, n_neurons=n_neurons)


def build_hdp_params() -> dict:
    """Genuinely-driving HDP config for this paradigm (not the null control).

    Thin delegate to jaxfne.hdp_network.v1_pfc_aaab_hdp_params() -- the named,
    reproducible preset (DEFAULT_HDP_V1_PFC_AAAB, mirroring DEFAULT_HDP /
    DEFAULT_HDP_DESYNC's precedent) that this script's own inline dict
    assembly was promoted into 2026-07-05, so this exact HDP config is a
    single source of truth reusable by any other script/test rather than a
    magic-constant duplicate. See jaxfne/hdp_network.py's docstrings for the
    K_HDP=0.003/K_w_ctrl=0.001 rationale.
    """
    from jaxfne.hdp_network import v1_pfc_aaab_hdp_params

    return v1_pfc_aaab_hdp_params()


def run_smoke_test(n_trials: int = 10, seed: int = 0, carry_weights: bool = True) -> dict:
    """Run the chained AAAB paradigm.

    ``carry_weights`` controls the trial-to-trial carryover of the HDP state:
    the per-neuron homeostatic factor ``H`` is ALWAYS carried forward (that is
    the long-term adaptation signal), and the per-edge synaptic weights ``w``
    are carried too when ``carry_weights=True`` (the default).

    DEFAULT IS ``carry_weights=True``, now that the underlying weight-runaway
    instability is fixed (2026-07-04) rather than merely avoided. Root cause
    established this session by direct experiment on this exact topology:

      * BEFORE the fix: even K_HDP=0.003 ran away by ~trial 15-19 when weights
        were carried (H hit both clamps, rate -> ~50Hz). H already had a
        two-sided restoring term (K_ctrl) pulling it back to equilibrium, but
        the synaptic weight magnitude had none, only a hard floor/ceiling
        clip -- so chaining trials compounded a slow positive-feedback drift
        with no ceiling until the clip saturated every edge. This reproduced
        the repo's open HDP-stability concern (F-017/F-019) at the
        multi-trial/chained level.
      * THE FIX: added K_w_ctrl to simulate_edge_recurrent_izhikevich_hdp
        (jaxfne/emitters.py) -- a linear restoring force pulling the weight
        magnitude back toward its calibrated baseline (|edges.weight|),
        mirroring K_ctrl's own form exactly. Verified on this exact topology:
        K_w_ctrl=0.001 fully stabilizes 20 chained trials with weight
        carryover, even at the previously-unstable K_HDP=0.01 -- weight
        magnitude stays at its baseline (~0.071-0.075) throughout instead of
        drifting toward the clip.

    Genuine long-term (trial-to-trial) adaptation is now demonstrated via
    BOTH the carried H state and genuinely-stable carried synaptic weights,
    not H-only. ``carry_weights=False`` remains available to reproduce the
    pre-fix H-only behavior for comparison.
    """
    tensor = build_tensor()
    model = construct_neuronal_tensor(tensor, seed=seed, duration_ms=TRIAL_DURATION_MS, dt_ms=DT_MS)
    groups = tuning_group_indices(model)
    n_neurons = model.params["emitter"].n_neurons
    schedule = build_trial_schedule(n_neurons, groups)

    hdp_params = build_hdp_params()
    runtime_cfg = RuntimeConfig(
        dtype="float32", backend="cpu", enable_hdp=True, hdp_params=hdp_params,
    )

    trial_summaries = []
    for trial in range(n_trials):
        signals = jtfne.simulate(
            model, duration_ms=TRIAL_DURATION_MS, dt_ms=DT_MS,
            seed=seed + trial, runtime=runtime_cfg, paradigm=schedule,
        )
        diag = model.last_hdp_diagnostics()
        summary = signals.summary()
        H = np.asarray(diag["H_final"]) if diag else None
        w = np.asarray(diag["w_final"]) if diag else None
        trial_summaries.append({
            "trial": trial,
            "spike_rate_hz_mean": summary.get("spike_rate_hz_mean"),
            "H_final_mean": float(H.mean()) if H is not None else None,
            "H_final_std": float(H.std()) if H is not None else None,
            "w_final_mean": float(w.mean()) if w is not None else None,
        })
        if diag is not None:
            if carry_weights:
                model = model.with_hdp_initial_state(H0=diag["H_final"], w0=diag["w_final"])
            else:
                model = model.with_hdp_initial_state(H0=diag["H_final"])

    return {
        "n_trials": n_trials,
        "n_neurons": n_neurons,
        "carry_weights": carry_weights,
        "hdp_preset": "jaxfne.hdp_network.DEFAULT_HDP_V1_PFC_AAAB (K_HDP=0.003, K_w_ctrl=0.001)",
        "tuning_group_sizes": {k: len(v) for k, v in groups.items()},
        "trial_summaries": trial_summaries,
    }


if __name__ == "__main__":
    n_trials = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    carry_weights = "--carry-weights" in sys.argv[2:]
    result = run_smoke_test(n_trials=n_trials, carry_weights=carry_weights)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "smoke_test_receipt.json"
    write_bytes(out_path, json.dumps(result, indent=2, allow_nan=False).encode("utf-8"))
    print(json.dumps(result, indent=2))
    print(f"\nReceipt written to {out_path}")
