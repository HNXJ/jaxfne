"""Herrera et al. (2026) scaled-column circuit replication enablers (B02)."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

import jaxfne as jf
from jaxfne._construct_adex import (
    adex_external_drive_kwargs,
    adex_kernel_args,
    construct_adex_model,
)
from jaxfne.emitters_adex import simulate_adex

# Canonical 19 populations from Allen V1 core column (Herrera et al. 2026,
# ALLEN_V1_REPLICA_SPEC.md §1, total N_full = 66,552).
HERRERA_POPS: dict[str, tuple[int, str, str]] = {
    "L1_Inh": (603, "i", "SOM"),
    "L23_Exc": (16784, "e", "E"),
    "L23_PV": (552, "i", "PV"),
    "L23_SST": (400, "i", "SOM"),
    "L23_VIP": (913, "i", "SOM"),
    "L4_Exc": (17403, "e", "E"),
    "L4_PV": (1188, "i", "PV"),
    "L4_SST": (635, "i", "SOM"),
    "L4_VIP": (328, "i", "SOM"),
    "L5_ET": (2435, "e", "E"),
    "L5_IT": (6555, "e", "E"),
    "L5_NP": (375, "e", "E"),
    "L5_PV": (1067, "i", "PV"),
    "L5_SST": (941, "i", "SOM"),
    "L5_VIP": (188, "i", "SOM"),
    "L6_Exc": (15053, "e", "E"),
    "L6_PV": (519, "i", "PV"),
    "L6_SST": (519, "i", "SOM"),
    "L6_VIP": (94, "i", "SOM"),
}

G_FACTORS = {"ee": 0.1438, "ei": 0.0954, "ie": 0.0925, "ii": 0.1490}


def _layer_of(pop: str) -> str:
    return pop.split("_", 1)[0]


def _kind_of(pop: str) -> str:
    s = pop.split("_", 1)[1]
    return {
        "Exc": "E",
        "ET": "E",
        "IT": "E",
        "NP": "E",
        "PV": "PV",
        "SST": "SST",
        "VIP": "VIP",
        "Inh": "VIP",
    }[s]


def _build_scaled_herrera_column(
    *,
    scale: float = 0.05,
    wiring: str = "H",
    seed: int = 1,
    silenced_pops: tuple[str, ...] = (),
):
    sizes = {p: max(1, int(round(n_full * scale))) for p, (n_full, _, _) in HERRERA_POPS.items()}
    n_total = sum(sizes.values())
    type_counts: dict[str, int] = {}
    for p, cnt in sizes.items():
        lab = HERRERA_POPS[p][2]
        type_counts[lab] = type_counts.get(lab, 0) + cnt

    cfg = (
        jf.Configuration()
        .network(
            name="allen_v1_replica",
            n=n_total,
            cell_types={t: c / n_total for t, c in type_counts.items()},
        )
        .emitter(family="adex", adex_decay="euler", adex_step_order="default")
        .mechanisms(name="ampa", kind="receptor", params={"tau_ms": 2.0, "reversal_mV": 0.0})
        .mechanisms(name="gaba", kind="receptor", params={"tau_ms": 8.0, "reversal_mV": -80.0})
    )

    rows: list[dict] = []
    for p in HERRERA_POPS:
        start = len(rows)
        lab = HERRERA_POPS[p][2]
        rows.extend(
            {"neuron_id": start + i, "area": "C", "layer": p, "cell_type": lab}
            for i in range(sizes[p])
        )

    # Representative pmax (~0.05-0.12) matching spec g-factor and W1 normalization.
    probs: dict[tuple[str, str], float] = {}
    for pre, (n_pre_full, ei_pre, lab_pre) in HERRERA_POPS.items():
        for post, (_, ei_post, lab_post) in HERRERA_POPS.items():
            if (
                wiring == "H"
                and _layer_of(pre) == _layer_of(post)
                and _kind_of(post) == "SST"
                and _kind_of(pre) in ("PV", "SST")
            ):
                p_eff = 0.0
            else:
                pmax = 0.08 if _layer_of(pre) == _layer_of(post) else 0.02
                p_eff = pmax * G_FACTORS[ei_pre + ei_post]
            k_full = p_eff * n_pre_full
            p_scaled = min(1.0, k_full / sizes[pre]) if p_eff > 0.0 else 0.0
            probs[(pre, post)] = p_scaled
            if p_scaled <= 0.0:
                continue
            w = 2.0 if ei_pre == "e" else 3.0
            cfg = cfg.connections(
                name=f"{pre}__{post}",
                source={"cell_type": lab_pre, "layer": pre},
                target={"cell_type": lab_post, "layer": post},
                probability=float(p_scaled),
                weight=float(w),
                mechanism="ampa" if ei_pre == "e" else "gaba",
                delay_ms=2.0,
                sampling="bernoulli",
            )

    cfg = cfg.connectivity(edge_seed=seed)
    over = (
        {("C", p, HERRERA_POPS[p][2]): {"VT_mV": 500.0, "Vpeak_mV": 1000.0} for p in silenced_pops}
        or None
    )
    model = construct_adex_model(
        cfg,
        neuron_rows=rows,
        positions=np.zeros((len(rows), 3)),
        param_overrides=over,
    )
    return model, rows, sizes, probs


@pytest.fixture(scope="module")
def _herrera_base_h():
    return _build_scaled_herrera_column(scale=0.05, wiring="H", seed=1)


def test_herrera_19pop_wiring_and_edge_zcheck(_herrera_base_h):
    assert len(HERRERA_POPS) == 19
    assert sum(n for n, _, _ in HERRERA_POPS.values()) == 66552

    model_h, rows, sizes, probs_h = _herrera_base_h
    assert len(rows) == sum(sizes.values()) == 3328

    rules_meta = {name: i for i, (name, _) in enumerate(model_h.static["adex"]["rules"])}
    counts = Counter(np.asarray(model_h.static["adex"]["rule_id"]).tolist())
    assert len(rules_meta) == 353  # 361 - 8 within-layer PV/SST -> SST blocks

    assert np.all(
        np.asarray(model_h.static["adex"]["pre"]) != np.asarray(model_h.static["adex"]["post"])
    )
    bad = []
    for (pre, post), p in probs_h.items():
        if p <= 0.0:
            continue
        rname = f"{pre}__{post}"
        rid = rules_meta[rname]
        npre, npost = sizes[pre], sizes[post]
        m = npre * (npre - 1) if pre == post else npre * npost
        obs = counts.get(rid, 0)
        denom = np.sqrt(max(p * (1.0 - p) * m, 1e-12))
        z = (obs - p * m) / denom
        if abs(z) > 5.0:
            bad.append((rname, z))
    assert not bad

    model_a0, _, _, _ = _build_scaled_herrera_column(scale=0.05, wiring="A0", seed=1)
    assert len(model_a0.static["adex"]["rules"]) == 361


def test_herrera_pv_silencing_non_vacuous(_herrera_base_h):
    drive = {
        "n_sources": 560,
        "rate_hz": 4.0,
        "weight_nS": 2.5,
        "mechanism": "ampa",
        "target_cell_types": ["E", "PV"],
        "delay_ms": 2.0,
        "seed": 1,
    }
    sim = jf.Simulation(duration_ms=100.0, dt_ms=0.1, poisson_drive=drive)

    base_model, rows, _, _ = _herrera_base_h
    pv_idx = [i for i, r in enumerate(rows) if _kind_of(r["layer"]) == "PV"]
    spk_base = np.asarray(base_model.simulate(sim).spikes)
    assert int(spk_base[:, pv_idx].sum()) > 0

    pv_pops = tuple(p for p in HERRERA_POPS if _kind_of(p) == "PV")
    sil_model, _, _, _ = _build_scaled_herrera_column(
        scale=0.05, wiring="H", seed=1, silenced_pops=pv_pops
    )
    spk_sil = np.asarray(sil_model.simulate(sim).spikes)
    assert int(spk_sil[:, pv_idx].sum()) == 0


def test_herrera_layer_specific_lgn_drive_via_a02(_herrera_base_h):
    model, rows, _, _ = _herrera_base_h
    # Herrera lgn_params ratios against L4_Exc (1.0): L2/3 0.63, L5_ET 0.50, L6 0.11.
    lgn_layers = [
        ("L4_Exc", 10.0, 11),
        ("L23_Exc", 6.3, 12),
        ("L5_ET", 5.0, 13),
        ("L6_Exc", 1.1, 14),
    ]
    drives = [
        {
            "n_sources": 200,
            "rate_hz": rate,
            "weight_nS": 3.0,
            "mechanism": "ampa",
            "target_cell_types": ["E"],
            "target_layers": [lyr],
            "delay_ms": 2.0,
            "seed": sd,
        }
        for lyr, rate, sd in lgn_layers
    ]
    sim = jf.Simulation(duration_ms=100.0, dt_ms=0.1, poisson_drive=drives)
    sig = model.simulate(sim)
    spk = np.asarray(sig.spikes)
    l4_idx = [i for i, r in enumerate(rows) if r["layer"] == "L4_Exc"]
    l6_idx = [i for i, r in enumerate(rows) if r["layer"] == "L6_Exc"]
    rate_l4 = float(spk[:, l4_idx].sum(axis=0).mean()) / 0.1
    rate_l6 = float(spk[:, l6_idx].sum(axis=0).mean()) / 0.1
    assert np.isfinite(rate_l4) and np.isfinite(rate_l6)
    assert rate_l4 > rate_l6
    assert [e["target_layers"] for e in sig.metadata["poisson_drive"]["entries"]] == [
        [lyr] for lyr, _, _ in lgn_layers
    ]


def test_herrera_spikes_only_record_v_false_parity(_herrera_base_h):
    model, rows, _, _ = _herrera_base_h
    sim = jf.Simulation(
        duration_ms=50.0,
        dt_ms=0.1,
        poisson_drive={
            "n_sources": 560,
            "rate_hz": 4.0,
            "weight_nS": 2.5,
            "mechanism": "ampa",
            "target_cell_types": ["E", "PV"],
            "delay_ms": 2.0,
            "seed": 1,
        },
    )
    kk = adex_kernel_args(model, sim.dt_ms)
    dk = adex_external_drive_kwargs(model, sim)
    out_full = simulate_adex(**kk, **dk, n_steps=sim.n_steps, dt_ms=sim.dt_ms, record_v=True)
    out_spk = simulate_adex(**kk, **dk, n_steps=sim.n_steps, dt_ms=sim.dt_ms, record_v=False)
    spk_arr = np.asarray(out_spk["spikes"])
    np.testing.assert_array_equal(np.asarray(out_full["spikes"]), spk_arr)
    assert out_spk.get("V_mV") is None

    # Finite population rate and 1 ms binned rfft PSD check.
    e_idx = [i for i, r in enumerate(rows) if r["cell_type"] == "E"]
    e_rate_hz = float(spk_arr[:, e_idx].sum(axis=0).mean()) / 0.05
    assert np.isfinite(e_rate_hz) and e_rate_hz > 0.0
    e_binned_hz = spk_arr[:, e_idx].reshape(50, 10, len(e_idx)).sum(axis=(1, 2)) / (
        len(e_idx) * 0.001
    )
    psd_hz2 = (np.abs(np.fft.rfft(e_binned_hz - float(e_binned_hz.mean()))) ** 2) / 50.0
    assert np.all(np.isfinite(psd_hz2)) and float(psd_hz2.sum()) > 0.0
