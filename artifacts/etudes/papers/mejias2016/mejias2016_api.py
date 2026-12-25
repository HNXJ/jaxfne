"""mejias2016 replication, library-path runner.

Builds the network only from the jaxfne public API and runs it through
``NeuronalTensor + RuntimeConfiguration(emitter="lif") -> construct ->
Model -> simulate -> Signals`` (checklist E1). Estimators come from
``jaxfne.analysis`` (checklist E3). No scored run: outputs land in the
caller's directory, never under a ``scored`` path
(``lane_kit.refuse_scored_dir``). Every run writes a manifest with code SHA,
backend, dtype and seeds (checklist P4).

Port decisions live in ``PORT_SPEC.md``. The paper's unit is a Wilson-Cowan
rate pair per laminar module (gap G1: no rate emitter in the core); ``run``
executes the declared spiking stand-in S1 (lif E-PV pairs per module) and
labels it as such. Digits denote Figs. 2-3 of Mejias et al. (2016).
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve().parents[4]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

import jaxfne as J
assert "site-packages" not in J.__file__, (
    "P-025: expected the repo jaxfne on sys.path, not site-packages"
)
from jaxfne import neuronal_tensor as nt
from scripts import lane_kit

# Stand-in constants (PORT_SPEC.md rows S1, 8-10; paper values in SOURCE_P1.md).
DT_MS = 0.5
D_MS = 1.0
CONNECTIVITY_P = 0.5
POISSON_RATE_HZ = 400.0
POISSON_AMPLITUDE_MV = 2.0
DRIVE_E_MV = 0.0
DRIVE_I_MV = 0.0
#: FB infra:supra weight ratio, declared (PORT_SPEC.md row 6; value under G6).
FB_INFRA_SUPRA_RATIO = 2.0

#: Zeroed lif extras: plain lif with absolute reset, no PCL
#: refractory/adaptation tail (PORT_SPEC.md row S1).
_LIF_MEJIAS = dict(
    tau_m_ms=20.0,
    v_thresh_mV=20.0,
    v_reset_mV=10.0,
    v_min_mV=-1000.0,
    eta_rp_mV=0.0,
    tau_rp_ms=5.0,
    tau_sra_ms=100.0,
    delta_sra_mV=0.0,
)

_LAYERS = ("L23", "L56")


def _lif_types(drive_e=DRIVE_E_MV, drive_i=DRIVE_I_MV):
    lif = dict(_LIF_MEJIAS)
    return [
        nt.NeuronType.make("E", fraction=0.8, emitter="lif",
                           emitter_params=dict(lif), drive=float(drive_e)),
        nt.NeuronType.make("PV", fraction=0.2, emitter="lif",
                           emitter_params=dict(lif), drive=float(drive_i)),
    ]


def _local_rules(area, w_mech=1.0):
    """Intra-module E/I rules plus the Fig. 3A interlaminar motif."""
    rules = []
    for lay in _LAYERS:
        for src in ("E", "PV"):
            for tgt in ("E", "PV"):
                rules.append(nt.AreaConnection(
                    source_area=area, source_layer=lay, source_neuron_type=src,
                    target_area=area, target_layer=lay, target_neuron_type=tgt,
                    mechanism=("AMPA" if src == "E" else "GABA_A"),
                    static=nt.StaticParams(dT_ms=2.0),
                    plastic=nt.PlasticParams(w_mech=float(w_mech)),
                    delay_ms=D_MS,
                    probability=CONNECTIVITY_P,
                ))
    # Fig. 3A motif: L23E to L5E; L5E to L2/3I (PORT_SPEC.md row 4).
    rules.append(nt.AreaConnection(
        source_area=area, source_layer="L23", source_neuron_type="E",
        target_area=area, target_layer="L56", target_neuron_type="E",
        mechanism="AMPA",
        static=nt.StaticParams(dT_ms=2.0),
        plastic=nt.PlasticParams(w_mech=float(w_mech)),
        delay_ms=D_MS,
        probability=CONNECTIVITY_P,
    ))
    rules.append(nt.AreaConnection(
        source_area=area, source_layer="L56", source_neuron_type="E",
        target_area=area, target_layer="L23", target_neuron_type="PV",
        mechanism="AMPA",
        static=nt.StaticParams(dT_ms=2.0),
        plastic=nt.PlasticParams(w_mech=float(w_mech)),
        delay_ms=D_MS,
        probability=CONNECTIVITY_P,
    ))
    return rules


def build_spec(n=20, seed=0):
    """The lane network built only from the public API (PORT_SPEC.md rows).

    Single-area two-layer local module (Figs. 2-3): lif E-PV pairs per
    layer with the Fig. 3A interlaminar motif. The Wilson-Cowan rate pair
    is gap G1; this is the declared stand-in S1.
    """
    del seed  # wiring draws seed from RuntimeConfiguration at construct time
    n = int(n)
    tensor = nt.NeuronalTensor(
        name="mejias2016-local",
        areas=[nt.Area(name="V1", layers=[
            nt.Layer(name=lay, n_neurons=n, neuron_types=_lif_types())
            for lay in _LAYERS
        ])],
        area_connections=_local_rules("V1"),
    )
    return tensor


def build_two_area(n=20, seed=0):
    """Two areas with the interareal motifs (PORT_SPEC.md rows 5-6).

    FF: V1 L23E to V4 L23E. FB: V4 L56E to all four V1 populations,
    infra-weighted by FB_INFRA_SUPRA_RATIO (declared; value under G6).
    """
    del seed  # wiring draws seed from RuntimeConfiguration at construct time
    n = int(n)
    rules = _local_rules("V1") + _local_rules("V4")
    rules.append(nt.AreaConnection(
        source_area="V1", source_layer="L23", source_neuron_type="E",
        target_area="V4", target_layer="L23", target_neuron_type="E",
        mechanism="AMPA",
        static=nt.StaticParams(dT_ms=2.0),
        plastic=nt.PlasticParams(w_mech=1.0),
        delay_ms=D_MS,
        probability=CONNECTIVITY_P,
    ))
    for tgt_layer in _LAYERS:
        for tgt_type in ("E", "PV"):
            w = FB_INFRA_SUPRA_RATIO if tgt_layer == "L56" else 1.0
            rules.append(nt.AreaConnection(
                source_area="V4", source_layer="L56", source_neuron_type="E",
                target_area="V1", target_layer=tgt_layer,
                target_neuron_type=tgt_type,
                mechanism="AMPA",
                static=nt.StaticParams(dT_ms=2.0),
                plastic=nt.PlasticParams(w_mech=float(w)),
                delay_ms=D_MS,
                probability=CONNECTIVITY_P,
            ))
    tensor = nt.NeuronalTensor(
        name="mejias2016-pair",
        areas=[nt.Area(name=area, layers=[
            nt.Layer(name=lay, n_neurons=n, neuron_types=_lif_types())
            for lay in _LAYERS
        ]) for area in ("V1", "V4")],
        area_connections=rules,
    )
    return tensor


def build_sim(T_s=1.0, dt_ms=DT_MS, seed=0):
    """The ``Simulation`` for a run (duration, dt, noise drive)."""
    return J.Simulation(
        duration_ms=float(T_s) * 1000.0,
        dt_ms=float(dt_ms),
        seed=int(seed),
        poisson_drive={"rate_hz": POISSON_RATE_HZ,
                       "amplitude": POISSON_AMPLITUDE_MV, "seed": int(seed)},
        runtime=J.RuntimeConfig(recurrent_backend="edge_list"),
    )


def run(seed, tag, out_dir, *, n=20, T_s=1.0, signed=False):
    """Build, run and write the raster plus the ``manifest.json`` the scorer reads."""
    import os
    import time

    import numpy as np

    lane_kit.refuse_scored_dir(out_dir, signed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fname = "spikes_seed%d_%s.npz" % (int(seed), tag)
    sha = lane_kit.git_sha(_repo_root)
    prior = lane_kit.refuse_existing(out, fname, sha, signed=signed)
    entries = {e["file"]: e for e in prior["runs"]} if prior else {}
    t0 = time.perf_counter()
    model = J.construct(
        build_spec(n=n, seed=seed),
        nt.RuntimeConfiguration(seed=int(seed), duration_ms=float(T_s) * 1000.0,
                                dt_ms=DT_MS, emitter="lif"),
    )
    t_construct = time.perf_counter() - t0
    sim = build_sim(T_s=T_s, seed=seed)
    signals = model.simulate(sim)
    t_simulate = time.perf_counter() - t0 - t_construct
    spikes = np.asarray(signals.spikes, dtype=bool)
    assert spikes.shape == (sim.n_steps, sum(
        1 for _ in model.neuron_table())), "raster must cover every neuron"
    assert bool(np.isfinite(np.asarray(signals.V_m)).all()), "V must stay finite"
    regime = score(spikes, DT_MS)
    layer_rates = _layer_rates(spikes, model)
    tmp = out / (fname + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, spikes=spikes)
    import os

    import jax

    os.replace(tmp, out / fname)
    backend = jax.default_backend()  # the backend the run used, never a fixed label
    entry = {"seed": int(seed), "tag": tag, "file": fname,
             "engine": "lif-stand-in-S1",
             "n": int(spikes.shape[1]), "steps": int(spikes.shape[0]),
             "dt_ms": DT_MS, "duration_ms": float(T_s) * 1000.0,
             "dtype": "float32", "backend": backend,
             "poisson_drive": {"rate_hz": POISSON_RATE_HZ,
                               "amplitude": POISSON_AMPLITUDE_MV,
                               "seed": int(seed)},
             "wall_s": {"construct": t_construct, "simulate": t_simulate},
             "regime": regime, "layer_rates_hz": layer_rates}
    entries[fname] = entry
    manifest = {"git_sha": sha, "dtype": "float32", "backend": backend,
                "engine": "lif-stand-in-S1 (PORT_SPEC.md; gap G1)",
                "runs": list(entries.values())}
    lane_kit.write_manifest(out, "manifest.json", manifest, sha=sha)
    return {"spikes": spikes, "steps": sim.n_steps, "regime": regime,
            "layer_rates_hz": layer_rates,
            "wall_s": {"construct": t_construct, "simulate": t_simulate}}


def _layer_rates(spikes, model):
    """Mean per-neuron rate in Hz per layer (PORT_SPEC.md row S2)."""
    import numpy as np

    layers = np.array([str(r["layer"]) for r in model.neuron_table()])
    out = {}
    for lay in ("L23", "L56"):
        m = layers == lay
        out[str(lay)] = float(spikes[:, m].mean() / (DT_MS / 1000.0)) if m.any() else 0.0
    return out


def score(spikes, dt_ms=DT_MS):
    """Score a raster with ``jaxfne.analysis`` estimators (checklist E3)."""
    from jaxfne.analysis import activity_regime as _activity_regime
    from jaxfne.analysis import wang_buzsaki_kappa as _kappa

    import numpy as np

    arr = np.asarray(spikes, dtype=bool)
    regime = _activity_regime(arr, float(dt_ms))
    return {"rate_hz": float(regime["rate_hz"]),
            "cv_isi": float(regime["cv_isi"]),
            "kappa": float(_kappa(arr, float(dt_ms))),
            "active_fraction": float(regime["active_fraction"]),
            "spectral_peak_excess": float(regime["spectral_peak_excess"]),
            "label": str(regime["label"])}


def _rate_types(layer_name: str, sigma: float):
    """Wilson-Cowan E/I rate pair for L23 (fast) or L56 (slow) (PORT_SPEC row 1)."""
    tau_e, tau_i = (6.0, 15.0) if layer_name == "L23" else (30.0, 75.0)
    return [
        nt.NeuronType.make(
            "E", fraction=0.5, emitter="rate",
            emitter_params={"tau_ms": tau_e, "transfer": "x_over_one_minus_exp",
                            "gain": 1.0, "sigma": float(sigma), "r0": 1.0},
            drive=0.0,
        ),
        nt.NeuronType.make(
            "PV", fraction=0.5, emitter="rate",
            emitter_params={"tau_ms": tau_i, "transfer": "x_over_one_minus_exp",
                            "gain": 1.0, "sigma": float(sigma), "r0": 1.0},
            drive=0.0,
        ),
    ]


def build_rate_spec(*, two_area: bool = False, sigma: float = 0.3, seed: int = 0):
    """Build single- or two-area Mejias et al. (2016) network on the core ``rate`` emitter."""
    del seed  # wiring uses RuntimeConfiguration seed at construct time
    area_names = ("V1", "V4") if two_area else ("V1",)
    rules = []
    for area in area_names:
        for lay in _LAYERS:
            for src in ("E", "PV"):
                for tgt in ("E", "PV"):
                    w = 0.8 if (src == "E" and tgt == "PV") else (1.2 if src == "PV" else 0.5)
                    rules.append(nt.AreaConnection(
                        source_area=area, source_layer=lay, source_neuron_type=src,
                        target_area=area, target_layer=lay, target_neuron_type=tgt,
                        mechanism=("AMPA" if src == "E" else "GABA_A"),
                        static=nt.StaticParams(dT_ms=2.0),
                        plastic=nt.PlasticParams(w_mech=float(w)),
                        delay_ms=D_MS,
                        probability=1.0,
                    ))
        rules.append(nt.AreaConnection(
            source_area=area, source_layer="L23", source_neuron_type="E",
            target_area=area, target_layer="L56", target_neuron_type="E",
            mechanism="AMPA",
            static=nt.StaticParams(dT_ms=2.0),
            plastic=nt.PlasticParams(w_mech=0.4),
            delay_ms=D_MS,
            probability=1.0,
        ))
        rules.append(nt.AreaConnection(
            source_area=area, source_layer="L56", source_neuron_type="E",
            target_area=area, target_layer="L23", target_neuron_type="PV",
            mechanism="AMPA",
            static=nt.StaticParams(dT_ms=2.0),
            plastic=nt.PlasticParams(w_mech=0.4),
            delay_ms=D_MS,
            probability=1.0,
        ))
    if two_area:
        rules.append(nt.AreaConnection(
            source_area="V1", source_layer="L23", source_neuron_type="E",
            target_area="V4", target_layer="L23", target_neuron_type="E",
            mechanism="AMPA",
            static=nt.StaticParams(dT_ms=2.0),
            plastic=nt.PlasticParams(w_mech=0.5),
            delay_ms=D_MS,
            probability=1.0,
        ))
        for tgt_layer in _LAYERS:
            for tgt_type in ("E", "PV"):
                w = 0.4 if tgt_layer == "L56" else 0.2
                rules.append(nt.AreaConnection(
                    source_area="V4", source_layer="L56", source_neuron_type="E",
                    target_area="V1", target_layer=tgt_layer, target_neuron_type=tgt_type,
                    mechanism="AMPA",
                    static=nt.StaticParams(dT_ms=2.0),
                    plastic=nt.PlasticParams(w_mech=float(w)),
                    delay_ms=D_MS,
                    probability=1.0,
                ))
    return nt.NeuronalTensor(
        name=("mejias2016-rate-pair" if two_area else "mejias2016-rate-local"),
        areas=[nt.Area(name=area, layers=[
            nt.Layer(name=lay, n_neurons=2, neuron_types=_rate_types(lay, sigma))
            for lay in _LAYERS
        ]) for area in area_names],
        area_connections=rules,
    )


def build_mejias_original_rate_spec(
    *,
    two_area: bool = True,
    s: float = 0.05,
    gw: float = 1.0,
    i_e: float = 8.0,
    coupled_interlaminar: bool = True,
    seed: int = 0,
):
    """Build the exact ``OpenSourceBrain/MejiasEtAl2016`` (Fig. 2/3/5) rate network.

    Provenance: ``Matlab/fig{2,3,5}/parameters.m``, ``trial.m``, ``trialstat.m``.
    ``AreaConnection`` divides ``PlasticParams.w_mech`` by the square root of the
    model's total neuron count (8 for two areas, 4 for one), so each target weight
    ``w`` is passed as ``sqrt(total) * w`` and the realized
    ``rate_edge_arrays(model)["weight"]`` matches Mejias's exact ``J`` and ``W``.
    """
    del seed  # wiring uses RuntimeConfiguration seed at construct time
    import math
    area_names = ("V1", "V4") if two_area else ("V1",)
    w_scale = math.sqrt(2 * len(_LAYERS) * len(area_names))
    local_j = {
        ("E", "E"): 1.5,
        ("E", "PV"): 3.5,
        ("PV", "E"): 3.25,
        ("PV", "PV"): 2.5,
    }
    rules = []
    for area in area_names:
        for lay in _LAYERS:
            for (src, tgt), w in local_j.items():
                rules.append(nt.AreaConnection(
                    source_area=area, source_layer=lay, source_neuron_type=src,
                    target_area=area, target_layer=lay, target_neuron_type=tgt,
                    mechanism=("AMPA" if src == "E" else "GABA_A"),
                    static=nt.StaticParams(dT_ms=2.0),
                    plastic=nt.PlasticParams(w_mech=w_scale * float(w)),
                    delay_ms=0.2,
                    probability=1.0,
                    allow_self=(True if src == tgt else None),
                ))
        if coupled_interlaminar:
            rules.append(nt.AreaConnection(
                source_area=area, source_layer="L23", source_neuron_type="E",
                target_area=area, target_layer="L56", target_neuron_type="E",
                mechanism="AMPA",
                static=nt.StaticParams(dT_ms=2.0),
                plastic=nt.PlasticParams(w_mech=w_scale * 1.0),
                delay_ms=0.2,
                probability=1.0,
            ))
            rules.append(nt.AreaConnection(
                source_area=area, source_layer="L56", source_neuron_type="E",
                target_area=area, target_layer="L23", target_neuron_type="PV",
                mechanism="AMPA",
                static=nt.StaticParams(dT_ms=2.0),
                plastic=nt.PlasticParams(w_mech=w_scale * 0.75),
                delay_ms=0.2,
                probability=1.0,
            ))
    if two_area:
        rules.append(nt.AreaConnection(
            source_area="V1", source_layer="L23", source_neuron_type="E",
            target_area="V4", target_layer="L23", target_neuron_type="E",
            mechanism="AMPA",
            static=nt.StaticParams(dT_ms=2.0),
            plastic=nt.PlasticParams(w_mech=w_scale * float(gw) * 1.0),
            delay_ms=0.2,
            probability=1.0,
        ))
        fb_targets = (
            ("L23", "E", 2.0 * float(s)),
            ("L56", "E", 1.0 - float(s)),
            ("L23", "PV", 0.5),
            ("L56", "PV", 0.5),
        )
        for tgt_layer, tgt_type, w in fb_targets:
            if w == 0.0:
                continue
            rules.append(nt.AreaConnection(
                source_area="V4", source_layer="L56", source_neuron_type="E",
                target_area="V1", target_layer=tgt_layer, target_neuron_type=tgt_type,
                mechanism="AMPA",
                static=nt.StaticParams(dT_ms=2.0),
                plastic=nt.PlasticParams(w_mech=w_scale * float(gw) * float(w)),
                delay_ms=0.2,
                probability=1.0,
            ))

    def _orig_types(lay: str):
        tau_e, tau_i = (6.0, 15.0) if lay == "L23" else (30.0, 75.0)
        sig = 0.3 if lay == "L23" else 0.45
        return [
            nt.NeuronType.make(
                "E", fraction=0.5, emitter="rate",
                emitter_params={"tau_ms": tau_e, "transfer": "x_over_one_minus_exp",
                                "gain": 1.0, "sigma": sig, "r0": 1.0},
                drive=float(i_e),
            ),
            nt.NeuronType.make(
                "PV", fraction=0.5, emitter="rate",
                emitter_params={"tau_ms": tau_i, "transfer": "x_over_one_minus_exp",
                                "gain": 1.0, "sigma": sig, "r0": 1.0},
                drive=0.0,
            ),
        ]

    return nt.NeuronalTensor(
        name=("mejias2016-orig-pair" if two_area else "mejias2016-orig-local"),
        areas=[nt.Area(name=area, layers=[
            nt.Layer(name=lay, n_neurons=2, neuron_types=_orig_types(lay))
            for lay in _LAYERS
        ]) for area in area_names],
        area_connections=rules,
    )


def run_rate_pilot(
    seed: int = 0,
    tag: str = "rate_b8",
    out_dir: str | Path | None = None,
    *,
    T_s: float = 2.0,
    dt_ms: float = DT_MS,
    sigma: float = 0.3,
    signed: bool = False,
) -> dict:
    """Run an unscored B8 seed-0 multi-layer rate-route pilot and write ``manifest.json``."""
    import os
    import tempfile
    import time

    import jax
    import numpy as np

    from jaxfne.analysis import directionality_index, granger_spectral, rate_welch_psd

    if out_dir is None:
        out_dir = Path(tempfile.gettempdir()) / "jaxfne_mejias2016_pilot"
    lane_kit.refuse_scored_dir(out_dir, signed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fname = f"rate_seed{int(seed)}_{tag}.npz"
    sha = lane_kit.git_sha(_repo_root)
    prior = lane_kit.refuse_existing(out, fname, sha, signed=signed)
    entries = {e["file"]: e for e in prior["runs"]} if prior else {}

    t0 = time.perf_counter()
    model = J.construct(
        build_rate_spec(two_area=True, sigma=sigma, seed=seed),
        nt.RuntimeConfiguration(seed=int(seed), duration_ms=float(T_s) * 1000.0,
                                dt_ms=float(dt_ms), emitter="rate"),
    )
    t_construct = time.perf_counter() - t0
    sim = J.Simulation(
        duration_ms=float(T_s) * 1000.0,
        dt_ms=float(dt_ms),
        seed=int(seed),
        runtime=J.RuntimeConfig(recurrent_backend="edge_list"),
    )
    signals = model.simulate(sim)
    t_simulate = time.perf_counter() - t0 - t_construct

    rates = np.asarray(signals.V_m, dtype=np.float64)
    assert bool(np.isfinite(rates).all()), "rate state must stay finite"
    rows = model.neuron_table()
    areas = np.array([str(r["area"]) for r in rows])
    layers = np.array([str(r["layer"]) for r in rows])
    types = np.array([str(r["cell_type"]) for r in rows])

    v1_l23_e = rates[:, (areas == "V1") & (layers == "L23") & (types == "E")].mean(axis=1)
    v1_l56_e = rates[:, (areas == "V1") & (layers == "L56") & (types == "E")].mean(axis=1)
    v1_sig = rates[:, (areas == "V1") & (types == "E")].mean(axis=1)
    v4_sig = rates[:, (areas == "V4") & (types == "E")].mean(axis=1)

    dt_s = float(dt_ms) / 1000.0
    win_s = min(1.0, float(len(v1_l23_e)) * dt_s * 0.5)
    f_l23, p_l23 = rate_welch_psd(v1_l23_e, dt_s, win_s=win_s)
    f_l56, p_l56 = rate_welch_psd(v1_l56_e, dt_s, win_s=win_s)
    gc = granger_spectral(v1_sig, v4_sig, float(dt_ms), 4, np.array([10.0, 40.0]))
    dai = directionality_index(gc["gc_xy"], gc["gc_yx"])

    tmp = out / (fname + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, rates=rates)
    os.replace(tmp, out / fname)

    backend = jax.default_backend()
    entry = {
        "seed": int(seed),
        "tag": tag,
        "file": fname,
        "engine": "core-rate-emitter",
        "n": int(rates.shape[1]),
        "steps": int(rates.shape[0]),
        "dt_ms": float(dt_ms),
        "duration_ms": float(T_s) * 1000.0,
        "dtype": "float32",
        "backend": backend,
        "wall_s": {"construct": t_construct, "simulate": t_simulate},
        "regime": {"label": "rate_b8_pilot", "finite": True,
                   "v1_l23_mean": float(v1_l23_e.mean()), "v1_l56_mean": float(v1_l56_e.mean())},
        "l23_peak_hz": float(f_l23[int(np.argmax(p_l23))]),
        "l56_peak_hz": float(f_l56[int(np.argmax(p_l56))]),
        "dai_10hz": float(dai[0]),
        "dai_40hz": float(dai[1]),
    }
    entries[fname] = entry
    manifest = {
        "git_sha": sha,
        "dtype": "float32",
        "backend": backend,
        "engine": "core-rate-emitter (PORT_SPEC.md row 1)",
        "runs": list(entries.values()),
    }
    lane_kit.write_manifest(out, "manifest.json", manifest, sha=sha)
    return entry


def linearized_rate_system(
    tau_ms: "np.ndarray | list[float]",
    W: "np.ndarray",
    *,
    gain_slope: float = 0.5,
    sigma: "np.ndarray | float" = 0.3,
) -> tuple["np.ndarray", "np.ndarray"]:
    """Build ``(J, B)`` in s^-1 for ``dx/dt = J x + B xi`` matching ``emitters_rate.py``.

    For ``transfer="x_over_one_minus_exp"`` with ``gain=g``, ``phi'(0) = g / 2``.
    For ``transfer="threshold_linear"`` with ``gain=g``, ``phi'(0) = g``.
    """
    import numpy as np

    tau_s = np.asarray(tau_ms, dtype=np.float64) / 1000.0
    inv_tau = 1.0 / tau_s
    w_arr = np.asarray(W, dtype=np.float64)
    n = len(tau_s)
    J_mat = inv_tau[:, None] * (-np.eye(n, dtype=np.float64) + float(gain_slope) * w_arr)
    sig_arr = np.broadcast_to(np.asarray(sigma, dtype=np.float64), (n,))
    B_mat = np.diag(sig_arr * np.sqrt(inv_tau))
    return J_mat, B_mat


def eigenmode_analysis(J_mat: "np.ndarray", labels: tuple[str, ...] | None = None) -> dict:
    """Compute eigenvalues, stability, resonant frequencies (Hz), and dominant mode weights."""
    import numpy as np

    evals, evecs = np.linalg.eig(np.asarray(J_mat, dtype=np.float64))
    order = np.argsort(-evals.real)
    evals = evals[order]
    evecs = evecs[:, order]
    modes = []
    for k, lam in enumerate(evals):
        freq_hz = abs(float(lam.imag)) / (2.0 * np.pi)
        vec = np.abs(evecs[:, k])
        dom_idx = int(np.argmax(vec))
        modes.append({
            "real_s_inv": float(lam.real),
            "imag_rad_s": float(lam.imag),
            "freq_hz": float(freq_hz),
            "dominant_unit": labels[dom_idx] if labels is not None else str(dom_idx),
        })
    return {
        "stable": bool(np.all(evals.real < 0.0)),
        "max_real_s_inv": float(np.max(evals.real)),
        "modes": modes,
    }


def transfer_psd(
    J_mat: "np.ndarray",
    B_mat: "np.ndarray",
    freqs_hz: "np.ndarray",
) -> "np.ndarray":
    """Compute one-sided analytical PSD ``[n_freqs, n_units]`` from ``H(w) = (iwI - J)^-1 B``."""
    import numpy as np

    f_arr = np.asarray(freqs_hz, dtype=np.float64)
    n = J_mat.shape[0]
    eye_n = np.eye(n, dtype=np.complex128)
    psd_out = np.empty((len(f_arr), n), dtype=np.float64)
    for k, f in enumerate(f_arr):
        w = 2.0 * np.pi * float(f)
        H = np.linalg.solve(1j * w * eye_n - J_mat, B_mat)
        S = 2.0 * (H @ H.conj().T)
        psd_out[k] = np.real(np.diag(S))
    return psd_out


def directional_asymmetry_spectrum(
    J_mat: "np.ndarray",
    B_mat: "np.ndarray",
    freqs_hz: "np.ndarray",
    idx_a: "list[int] | tuple[int, ...]",
    idx_b: "list[int] | tuple[int, ...]",
) -> "np.ndarray":
    """Analytical spectral directional asymmetry ``(P_{A->B} - P_{B->A}) / (P_{A->B} + P_{B->A})``.

    Measures the noise-driven cross-areal power transmitted from A's intrinsic
    noise sources to B's readout minus B's noise transmitted to A's readout
    through ``H(iw) = (iwI - J)^-1 B``.
    """
    import numpy as np

    f_arr = np.asarray(freqs_hz, dtype=np.float64)
    n = J_mat.shape[0]
    eye_n = np.eye(n, dtype=np.complex128)
    ia = list(idx_a)
    ib = list(idx_b)
    asym = np.empty(len(f_arr), dtype=np.float64)
    for k, f in enumerate(f_arr):
        w = 2.0 * np.pi * float(f)
        H = np.linalg.solve(1j * w * eye_n - J_mat, B_mat)
        # Power at B driven by A's noise vs power at A driven by B's noise.
        p_a_to_b = float(np.sum(np.abs(H[np.ix_(ib, ia)]) ** 2))
        p_b_to_a = float(np.sum(np.abs(H[np.ix_(ia, ib)]) ** 2))
        denom = p_a_to_b + p_b_to_a
        asym[k] = (p_a_to_b - p_b_to_a) / denom if denom > 1e-24 else 0.0
    return asym


def build_mejias_linear_circuit(
    *,
    tau_l23_ms: tuple[float, float] = (3.5, 4.0),
    tau_l56_ms: tuple[float, float] = (14.0, 16.0),
    w_ei_l23: float = 1.6,
    w_ei_l56: float = 1.6,
    w_interlaminar: float = 0.25,
    w_ff: float = 0.35,
    w_fb_supra: float = 0.15,
    w_fb_infra: float = 0.45,
    two_area: bool = True,
    gain_slope: float = 0.5,
    sigma: float = 0.02,
) -> dict:
    """Construct analytical ``(J, B)`` for laminar L2/3 (gamma) + L5/6 (alpha) Wilson-Cowan circuits."""
    import numpy as np

    def _local_block():
        # [L23E, L23I, L56E, L56I]
        W = np.zeros((4, 4), dtype=np.float64)
        W[0, 0], W[0, 1] = 1.2, -w_ei_l23
        W[1, 0], W[1, 1] = w_ei_l23, -0.4
        W[2, 2], W[2, 3] = 1.2, -w_ei_l56
        W[3, 2], W[3, 3] = w_ei_l56, -0.4
        # Fig. 3A interlaminar motif: L23E -> L56E (+), L56E -> L23I (+)
        W[2, 0] = w_interlaminar
        W[1, 2] = w_interlaminar
        return W

    taus_one = [tau_l23_ms[0], tau_l23_ms[1], tau_l56_ms[0], tau_l56_ms[1]]
    if not two_area:
        W = _local_block()
        taus = taus_one
        labels = ("V1_L23E", "V1_L23I", "V1_L56E", "V1_L56I")
    else:
        W = np.zeros((8, 8), dtype=np.float64)
        W[:4, :4] = _local_block()
        W[4:, 4:] = _local_block()
        # FF: V1 L23E (0) -> V4 L23E (4)
        W[4, 0] = w_ff
        # FB: V4 L56E (6) -> V1 L23E/I (0,1) and L56E/I (2,3)
        W[0, 6] = w_fb_supra
        W[1, 6] = w_fb_supra
        W[2, 6] = w_fb_infra
        W[3, 6] = w_fb_infra
        taus = taus_one + taus_one
        labels = (
            "V1_L23E", "V1_L23I", "V1_L56E", "V1_L56I",
            "V4_L23E", "V4_L23I", "V4_L56E", "V4_L56I",
        )
    J_mat, B_mat = linearized_rate_system(taus, W, gain_slope=gain_slope, sigma=sigma)
    return {"W": W, "taus_ms": taus, "labels": labels, "J": J_mat, "B": B_mat}


def pole_residue_decomposition(
    J_mat: "np.ndarray",
    B_mat: "np.ndarray",
    *,
    C_obs: "np.ndarray | None" = None,
    labels: tuple[str, ...] | None = None,
) -> dict:
    """Compute biorthogonal pole-residue expansion ``H(s) = sum_j (C v_j)(w_j^T B) / (s - lam_j)``."""
    import numpy as np

    J = np.asarray(J_mat, dtype=np.float64)
    B = np.asarray(B_mat, dtype=np.float64)
    n = J.shape[0]
    C = np.eye(n, dtype=np.float64) if C_obs is None else np.asarray(C_obs, dtype=np.float64)
    evals, V = np.linalg.eig(J)
    W_left_T = np.linalg.inv(V)  # rows w_j^T satisfy w_j^T v_k = delta_jk

    residues = []
    modes = []
    for j, lam in enumerate(evals):
        vj = V[:, j]
        wjT = W_left_T[j, :]
        Rj = np.outer(C @ vj, wjT @ B)  # [n_obs, n_in]
        residues.append(Rj)
        dom_idx = int(np.argmax(np.abs(vj)))
        re_lam = float(lam.real)
        im_lam = abs(float(lam.imag))
        q_val = im_lam / (2.0 * abs(re_lam)) if abs(re_lam) > 1e-12 else 0.0
        modes.append({
            "index": int(j),
            "lambda": complex(lam),
            "real_s_inv": re_lam,
            "freq_hz": im_lam / (2.0 * np.pi),
            "quality_factor_Q": float(q_val),
            "dominant_unit": labels[dom_idx] if labels is not None else str(dom_idx),
            "residue_norm": float(np.linalg.norm(Rj)),
        })
    return {
        "evals": evals,
        "V": V,
        "W_left_T": W_left_T,
        "residues": np.stack(residues, axis=0),
        "modes": modes,
    }


def pole_weight_sensitivity(
    decomp: dict,
    mode_idx: int,
    taus_ms: "np.ndarray | list[float]",
    *,
    gain_slope: float = 0.5,
) -> "np.ndarray":
    """Analytical sensitivity ``d(lambda_j) / dW_{ab} = (1000 * gain_slope / tau_a) * w_{j,a} * v_{j,b}``."""
    import numpy as np

    vj = decomp["V"][:, int(mode_idx)]
    wj = decomp["W_left_T"][int(mode_idx), :]
    inv_tau_s = 1000.0 / np.asarray(taus_ms, dtype=np.float64)
    return (inv_tau_s * float(gain_slope))[:, None] * np.outer(wj, vj)


def generation_vs_expression_demo(sys_dict: dict, *, freqs_hz: "np.ndarray | None" = None) -> dict:
    """Compare standard readout vs gamma-orthogonal readout on the exact same circuit poles."""
    import numpy as np

    if freqs_hz is None:
        freqs_hz = np.linspace(2.0, 60.0, 59)
    J, B = sys_dict["J"], sys_dict["B"]
    decomp = pole_residue_decomposition(J, B, labels=sys_dict["labels"])

    # Pick dominant V1_L23 gamma pole (imag > 0, freq ~30 Hz)
    gamma_modes = [m for m in decomp["modes"] if m["lambda"].imag > 0 and m["freq_hz"] > 15.0]
    g_mode = max(gamma_modes, key=lambda m: m["freq_hz"])
    g_idx = g_mode["index"]
    v_g = decomp["V"][:, g_idx]

    # Standard V1_L23E readout vs orthogonalized readout C_perp with C_perp @ v_g == 0
    c_std = np.zeros((1, J.shape[0]), dtype=np.complex128)
    c_std[0, 0] = 1.0  # V1_L23E
    # Construct real-valued readout orthogonal to both Re(v_g) and Im(v_g)
    vr, vi = np.real(v_g), np.imag(v_g)
    basis = np.column_stack([vr, vi])
    # Project e_0 onto orthogonal complement of span(Re(v_g), Im(v_g))
    q, _ = np.linalg.qr(basis)
    e0 = np.zeros(J.shape[0], dtype=np.float64)
    e0[0] = 1.0
    c_perp_vec = e0 - q @ (q.T @ e0)
    c_perp_vec /= max(float(np.linalg.norm(c_perp_vec)), 1e-12)
    c_perp = c_perp_vec[None, :]

    d_std = pole_residue_decomposition(J, B, C_obs=np.real(c_std), labels=sys_dict["labels"])
    d_perp = pole_residue_decomposition(J, B, C_obs=c_perp, labels=sys_dict["labels"])

    def _obs_gamma_peak(C_mat):
        ps = []
        eye_n = np.eye(J.shape[0], dtype=np.complex128)
        for f in freqs_hz:
            H = C_mat @ np.linalg.solve(1j * 2.0 * np.pi * float(f) * eye_n - J, B)
            ps.append(float(np.real(2.0 * (H @ H.conj().T)[0, 0])))
        return float(np.max(ps))

    return {
        "gamma_freq_hz": float(g_mode["freq_hz"]),
        "gamma_real_s_inv": float(g_mode["real_s_inv"]),
        "std_gamma_residue_norm": float(d_std["modes"][g_idx]["residue_norm"]),
        "perp_gamma_residue_norm": float(d_perp["modes"][g_idx]["residue_norm"]),
        "std_peak_psd": _obs_gamma_peak(np.real(c_std)),
        "perp_peak_psd": _obs_gamma_peak(c_perp),
    }


FREQS_ALPHA_HZ: tuple[float, ...] = (6.0, 9.0, 12.0, 15.0, 18.0)
FREQS_GAMMA_HZ: tuple[float, ...] = (30.0, 40.0, 50.0, 60.0, 70.0)
DAI_DENOM_EPS: float = 1e-12


def var_companion_spectral_radius(x, y, order: int) -> float:
    """Return max eigenvalue magnitude of the bivariate ``VAR(order)`` companion matrix."""
    import numpy as np

    xa = np.asarray(x, dtype=float).ravel()
    ya = np.asarray(y, dtype=float).ravel()
    n = xa.size
    if ya.size != n or n - int(order) < 3 * int(order) or int(order) < 1:
        raise ValueError(f"Invalid VAR inputs: len={n}, len_y={ya.size}, order={order}")
    p = int(order)
    cols = []
    for k in range(1, p + 1):
        cols.append(xa[p - k : n - k])
        cols.append(ya[p - k : n - k])
    Z = np.column_stack(cols)
    Y = np.column_stack([xa[p:], ya[p:]])
    coef, _, _, _ = np.linalg.lstsq(Z, Y, rcond=None)
    comp = np.zeros((2 * p, 2 * p), dtype=float)
    for k in range(p):
        A_k = np.array(
            [
                [coef[2 * k, 0], coef[2 * k + 1, 0]],
                [coef[2 * k, 1], coef[2 * k + 1, 1]],
            ],
            dtype=float,
        )
        comp[:2, 2 * k : 2 * (k + 1)] = A_k
    if p > 1:
        comp[2:, : 2 * (p - 1)] = np.eye(2 * (p - 1), dtype=float)
    return float(np.max(np.abs(np.linalg.eigvals(comp))))


def safe_band_dai(gc_xy, gc_yx, *, denom_eps: float = DAI_DENOM_EPS) -> dict[str, float | int | None]:
    """Compute band-averaged DAI excluding near-zero denominator bins (< ``denom_eps``)."""
    import numpy as np

    a = np.asarray(gc_xy, dtype=float).ravel()
    b = np.asarray(gc_yx, dtype=float).ravel()
    if a.shape != b.shape or a.size == 0:
        raise ValueError(f"safe_band_dai shape mismatch: {a.shape} vs {b.shape}")
    denom = a + b
    valid = denom >= float(denom_eps)
    n_valid = int(np.sum(valid))
    mean_dai = float(np.mean((a[valid] - b[valid]) / denom[valid])) if n_valid > 0 else None
    return {
        "mean_dai": mean_dai,
        "n_valid_bins": n_valid,
        "n_total_bins": int(a.size),
        "n_near_zero_denom": int(a.size - n_valid),
        "min_denom": float(np.min(denom)),
    }