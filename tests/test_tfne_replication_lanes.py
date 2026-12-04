"""TFNE-2 replication lanes: AdEx execution parity for destexhe2009 and caminos."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

import jaxfne
from artifacts.etudes.papers.caminos import caminos_api
from artifacts.etudes.papers.destexhe2009 import destexhe_api
from jaxfne._construct_adex import adex_kernel_args
from jaxfne.adex_destexhe import apply_destexhe_params
from jaxfne.tfne import (
    TFNEError,
    TFNEExclusionUnknown,
    TFNEInvalidProportion,
    TFNEMechanismNotPermitted,
    TFNEMechanismUnresolved,
    TFNEProjectionRedundant,
    normalize,
    parse,
    realization_summary,
    realize,
    resolve,
    to_configuration,
)

AB = "A := [C = {E}; N = 2; model = adex]; B := [C = {PV}; N = 2; model = adex];"


def _destexhe_tfne(*, n_rs: int = 160, n_fs: int = 40, p: float = 0.02) -> str:
    return (
        f"O[rs_rs] := [probability = {p}; sampling = capped_bernoulli; delay = {destexhe_api.DELAY_MS}; "
        f"$L > $R [mech=ampa, weight={destexhe_api.GE_NS}, tau_ms={destexhe_api.TAU_E_MS}, reversal_mV={destexhe_api.REV_E_MV}]];\n"
        f"O[rs_fs] := [probability = {p}; sampling = capped_bernoulli; delay = {destexhe_api.DELAY_MS}; "
        f"$L > $R [mech=ampa, weight={destexhe_api.GE_NS}, tau_ms={destexhe_api.TAU_E_MS}, reversal_mV={destexhe_api.REV_E_MV}]];\n"
        f"O[fs_rs] := [probability = {p}; sampling = capped_bernoulli; delay = {destexhe_api.DELAY_MS}; "
        f"$L > $R [mech=gaba, weight={destexhe_api.GI_NS}, tau_ms={destexhe_api.TAU_I_MS}, reversal_mV={destexhe_api.REV_I_MV}]];\n"
        f"O[fs_fs] := [probability = {p}; sampling = capped_bernoulli; delay = {destexhe_api.DELAY_MS}; "
        f"$L > $R [mech=gaba, weight={destexhe_api.GI_NS}, tau_ms={destexhe_api.TAU_I_MS}, reversal_mV={destexhe_api.REV_I_MV}]];\n"
        f"E := [C = {{E}}; P = {{E: 1.0}}; N = {n_rs}; model = adex];\n"
        f"PV := [C = {{PV}}; P = {{PV: 1.0}}; N = {n_fs}; model = adex];\n"
        "Net := E O PV;\n"
        "x : Net "
        "O (Net.E[E] O[rs_rs] Net.E[E]) "
        "O (Net.E[E] O[rs_fs] Net.PV[PV]) "
        "O (Net.PV[PV] O[fs_rs] Net.E[E]) "
        "O (Net.PV[PV] O[fs_fs] Net.PV[PV]) : y\n"
    )


def _caminos_tfne_explicit(*, n_e: int = 800, n_pv: int = 75, n_som: int = 75, p: float = 0.05) -> str:
    d = caminos_api.DELAY_MS
    ti = caminos_api.TAU_I_MS
    ri = caminos_api.REV_I_MV
    return (
        f"O[e_e] := [probability = {p}; sampling = bernoulli; delay = {d}; "
        f"$L > $R [mech=AMPA, weight={caminos_api.Q_E_E}]];\n"
        f"O[e_pv] := [probability = {p}; sampling = bernoulli; delay = {d}; "
        f"$L > $R [mech=AMPA, weight={caminos_api.Q_E_INH}]];\n"
        f"O[e_som] := [probability = {p}; sampling = bernoulli; delay = {d}; "
        f"$L > $R [mech=AMPA, weight={caminos_api.Q_E_INH}]];\n"
        f"O[pv_e] := [probability = {p}; sampling = bernoulli; delay = {d}; "
        f"$L > $R [mech=gaba_caminos, weight={caminos_api.Q_INH}, tau_ms={ti}, reversal_mV={ri}]];\n"
        f"O[pv_pv] := [probability = {p}; sampling = bernoulli; delay = {d}; "
        f"$L > $R [mech=gaba_caminos, weight={caminos_api.Q_INH}, tau_ms={ti}, reversal_mV={ri}]];\n"
        f"O[som_e] := [probability = {p}; sampling = bernoulli; delay = {d}; "
        f"$L > $R [mech=gaba_caminos, weight={caminos_api.Q_INH}, tau_ms={ti}, reversal_mV={ri}]];\n"
        f"O[som_pv] := [probability = {p}; sampling = bernoulli; delay = {d}; "
        f"$L > $R [mech=gaba_caminos, weight={caminos_api.Q_INH}, tau_ms={ti}, reversal_mV={ri}]];\n"
        f"E := [C = {{E}}; N = {n_e}; model = adex];\n"
        f"PV := [C = {{PV}}; N = {n_pv}; model = adex];\n"
        f"SOM := [C = {{SOM}}; N = {n_som}; model = adex];\n"
        "Inh := PV O SOM;\n"
        "Net := E O Inh;\n"
        "x : Net "
        "O (Net.E[E] O[e_e] Net.E[E]) "
        "O (Net.E[E] O[e_pv] Net.Inh.PV[PV]) "
        "O (Net.E[E] O[e_som] Net.Inh.SOM[SOM]) "
        "O (Net.Inh.PV[PV] O[pv_e] Net.E[E]) "
        "O (Net.Inh.PV[PV] O[pv_pv] Net.Inh.PV[PV]) "
        "O (Net.Inh.SOM[SOM] O[som_e] Net.E[E]) "
        "O (Net.Inh.SOM[SOM] O[som_pv] Net.Inh.PV[PV]) : y\n"
    )


def _caminos_tfne_s14_exclusion(*, n_e: int = 800, n_pv: int = 75, n_som: int = 75, p: float = 0.05) -> str:
    d = caminos_api.DELAY_MS
    ti = caminos_api.TAU_I_MS
    ri = caminos_api.REV_I_MV
    return (
        f"O[e_e] := [probability = {p}; sampling = bernoulli; delay = {d}; "
        f"$L > $R [mech=AMPA, weight={caminos_api.Q_E_E}]];\n"
        f"O[e_pv] := [probability = {p}; sampling = bernoulli; delay = {d}; "
        f"$L > $R [mech=AMPA, weight={caminos_api.Q_E_INH}]];\n"
        f"O[e_som] := [probability = {p}; sampling = bernoulli; delay = {d}; "
        f"$L > $R [mech=AMPA, weight={caminos_api.Q_E_INH}]];\n"
        f"O[pv_e] := [probability = {p}; sampling = bernoulli; delay = {d}; "
        f"$L > $R [mech=gaba_caminos, weight={caminos_api.Q_INH}, tau_ms={ti}, reversal_mV={ri}]];\n"
        f"O[pv_pv] := [probability = {p}; sampling = bernoulli; delay = {d}; "
        f"$L > $R [mech=gaba_caminos, weight={caminos_api.Q_INH}, tau_ms={ti}, reversal_mV={ri}]];\n"
        f"O[inh_cross] := [probability = {p}; sampling = bernoulli; delay = {d}; "
        f"$L <> $R [mech=gaba_caminos, weight={caminos_api.Q_INH}, tau_ms={ti}, reversal_mV={ri}]];\n"
        f"O[som_e] := [probability = {p}; sampling = bernoulli; delay = {d}; "
        f"$L > $R [mech=gaba_caminos, weight={caminos_api.Q_INH}, tau_ms={ti}, reversal_mV={ri}]];\n"
        f"O[som_som] := [probability = {p}; sampling = bernoulli; delay = {d}; "
        f"$L > $R [mech=gaba_caminos, weight={caminos_api.Q_INH}, tau_ms={ti}, reversal_mV={ri}]];\n"
        f"E := [C = {{E}}; N = {n_e}; model = adex];\n"
        f"PV := [C = {{PV}}; N = {n_pv}; model = adex];\n"
        f"SOM := [C = {{SOM}}; N = {n_som}; model = adex];\n"
        "Inh := PV O SOM;\n"
        "Net := E O Inh;\n"
        "x : Net "
        "O (Net.E[E] O[e_e] Net.E[E]) "
        "O (Net.E[E] O[e_pv] Net.Inh.PV[PV]) "
        "O (Net.E[E] O[e_som] Net.Inh.SOM[SOM]) "
        "O (Net.Inh.PV[PV] O[pv_e] Net.E[E]) "
        "O (Net.Inh.PV[PV] O[pv_pv] Net.Inh.PV[PV]) "
        "O (Net.Inh.SOM[SOM] O[som_e] Net.E[E]) "
        "O (Net.Inh.PV[PV] O[inh_cross] Net.Inh.SOM[SOM]) "
        "O (Net.Inh.SOM[SOM] O[som_som] Net.Inh.SOM[SOM]) "
        "O (Net.Inh.PV[PV] !> Net.Inh.SOM[SOM]) "
        "O (Net.Inh.SOM[SOM] !> Net.Inh.SOM[SOM]) : y\n"
    )


def _caminos_ref_cfg(*, n_e: int, n_pv: int, n_som: int, p: float, seed: int):
    n = n_e + n_pv + n_som
    cfg = (
        jaxfne.Configuration()
        .network(
            name="caminos",
            n=n,
            cell_types={"E": n_e / n, "PV": n_pv / n, "SOM": n_som / n},
        )
        .emitter(family="adex", adex_decay="euler", adex_step_order="default")
        .mechanisms(
            name="AMPA",
            kind="receptor",
            params={"tau_ms": caminos_api.TAU_E_MS, "reversal_mV": caminos_api.REV_E_MV},
        )
        .mechanisms(
            name="gaba_caminos",
            kind="receptor",
            params={"tau_ms": caminos_api.TAU_I_MS, "reversal_mV": caminos_api.REV_I_MV},
        )
    )
    for name, pre, post, weight, mech in caminos_api.RULES:
        rec = "AMPA" if mech == "ampa" else "gaba_caminos"
        cfg = cfg.connections(
            name=name,
            source={"cell_type": pre},
            target={"cell_type": post},
            probability=float(p),
            weight=weight,
            mechanism=rec,
            delay_ms=caminos_api.DELAY_MS,
            sampling="bernoulli",
        )
    return cfg.connectivity(edge_seed=int(seed))


def _edge_multiset(model, dt_ms: float) -> Counter:
    ka = adex_kernel_args(model, dt_ms)
    tau = ka["receptor_tau_ms"]
    rev = ka["receptor_reversal_mV"]
    return Counter(
        (
            int(pre),
            int(post),
            float(w),
            float(tau[int(rec)]),
            float(rev[int(rec)]),
            int(dly),
        )
        for pre, post, w, rec, dly in zip(
            np.asarray(ka["edge_pre"]).tolist(),
            np.asarray(ka["edge_post"]).tolist(),
            np.asarray(ka["edge_weight_nS"]).tolist(),
            np.asarray(ka["edge_receptor"]).tolist(),
            np.asarray(ka["edge_delay_steps"]).tolist(),
        )
    )


def _caminos_drive(*, n_sources: int, seed: int, rate_hz: float = caminos_api.EXT_RATE_HZ) -> dict:
    return {
        "n_sources": int(n_sources),
        "rate_hz": float(rate_hz),
        "weight_nS": caminos_api.Q_EXT,
        "mechanism": "AMPA",
        "target_cell_types": ["E", "PV"],
        "delay_ms": caminos_api.DELAY_MS,
        "seed": int(seed),
    }


def test_statement_options_normalize_idempotent_and_fail_closed():
    spec = (
        "O[r] := [probability = 1.0; delay = 0.2; "
        "$L > $R [mech=gaba_c, delay=0.5, weight=3.25, tau_ms=8.0, reversal_mV=-80.0]];\n"
        f"{AB}\n"
        "x : A O[r] B : y\n"
    )
    norm = normalize(parse(spec))
    assert normalize(parse(norm)) == norm
    assert "[mech=gaba_c, delay=0.5, weight=3.25, tau_ms=8.0, reversal_mV=-80.0]" in norm

    for bad in (
        "[weight=0.5, weight=0.6]",
        "[tau_ms=8.0, tau_ms=9.0]",
        "[reversal_mV=0.0, reversal_mV=-80.0]",
        "[weight=true]",
        "[weight=abc]",
        "[reversal_mV=nan]",
    ):
        with pytest.raises(TFNEError):
            parse(f"O[r] := [$L > $R {bad}];\n{AB}\nx : A O[r] B : y\n")

    for bad_tau in ("[tau_ms=0.0]", "[tau_ms=-2.0]"):
        with pytest.raises(TFNEMechanismNotPermitted):
            parse(f"O[r] := [$L > $R {bad_tau}];\n{AB}\nx : A O[r] B : y\n")

    # Different per-statement custom mechanism must NOT inherit rule-level tau_ms/reversal_mV.
    leak_spec = (
        "O[r] := [mechanism = custom_a; tau_ms = 2.0; reversal_mV = 0.0; delay = 0.5; "
        "$L > $R [mech=custom_b, weight=1.0]];\n"
        f"{AB}\n"
        "x : A O[r] B : y\n"
    )
    prog = parse(leak_spec)
    r_leak = realize(resolve(prog), prog, seed=1)
    with pytest.raises(TFNEMechanismUnresolved):
        to_configuration(r_leak, duration_ms=5.0, dt_ms=0.1, emitter="adex", adex_decay="exp")

    # Unsupported sampling fails closed.
    bad_samp = f"O[r] := [direction = >; mechanism = AMPA; sampling = bogus; delay = 0.5];\n{AB}\nx : A O[r] B : y\n"
    with pytest.raises(TFNEError, match="E_SAMPLING_UNSUPPORTED"):
        realize(resolve(parse(bad_samp)), parse(bad_samp), seed=1)


def test_adex_to_configuration_refusals():
    valid = (
        "O[r] := [direction = >; mechanism = AMPA; weight = 1.0; delay = 0.5];\n"
        f"{AB}\n"
        "x : A O[r] B : y\n"
    )
    p = parse(valid)
    r = realize(resolve(p), p, seed=1)

    with pytest.raises(TFNEError):
        to_configuration(r, duration_ms=5.0, dt_ms=0.1, emitter="adex", adex_decay=None)
    with pytest.raises(TFNEError):
        to_configuration(r, duration_ms=5.0, dt_ms=0.1, emitter="adex", adex_decay="rk4")
    with pytest.raises(TFNEError):
        to_configuration(r, duration_ms=5.0, dt_ms=0.1, emitter="izhikevich", adex_decay="exp")
    with pytest.raises(TFNEError):
        to_configuration(
            r, duration_ms=5.0, dt_ms=0.1, emitter="izhikevich", adex_step_order="default"
        )

    # Custom mechanism missing reversal_mV fails closed on adex.
    no_rev = (
        "O[r] := [direction = >; mechanism = custom_a; tau_ms = 5.0; weight = 1.0; delay = 0.5];\n"
        f"{AB}\n"
        "x : A O[r] B : y\n"
    )
    r_norev = realize(resolve(parse(no_rev)), parse(no_rev), seed=1)
    with pytest.raises(TFNEMechanismUnresolved):
        to_configuration(r_norev, duration_ms=5.0, dt_ms=0.1, emitter="adex", adex_decay="exp")

    # Missing delay fails closed on adex.
    no_delay = (
        "O[r] := [direction = >; mechanism = AMPA; weight = 1.0];\n"
        f"{AB}\n"
        "x : A O[r] B : y\n"
    )
    r_nodly = realize(resolve(parse(no_delay)), parse(no_delay), seed=1)
    with pytest.raises(TFNEError, match="E_DELAY_MISSING"):
        to_configuration(r_nodly, duration_ms=5.0, dt_ms=0.1, emitter="adex", adex_decay="exp")

    # Sub-step delay fails closed with E_DELAY_ROUNDS_TO_ZERO.
    sub_delay = (
        "O[r] := [direction = >; mechanism = AMPA; weight = 1.0; delay = 0.01];\n"
        f"{AB}\n"
        "x : A O[r] B : y\n"
    )
    r_sub = realize(resolve(parse(sub_delay)), parse(sub_delay), seed=1)
    with pytest.raises(TFNEError, match="E_DELAY_ROUNDS_TO_ZERO"):
        to_configuration(r_sub, duration_ms=5.0, dt_ms=0.1, emitter="adex", adex_decay="exp")

    # Contradictory canonical AMPA tau_ms / reversal_mV fails closed.
    bad_tau = (
        "O[r] := [direction = >; mechanism = AMPA; tau_ms = 5.0; weight = 1.0; delay = 0.5];\n"
        f"{AB}\n"
        "x : A O[r] B : y\n"
    )
    r_bt = realize(resolve(parse(bad_tau)), parse(bad_tau), seed=1)
    with pytest.raises(TFNEMechanismNotPermitted):
        to_configuration(r_bt, duration_ms=5.0, dt_ms=0.1, emitter="adex", adex_decay="exp")

    bad_rev = (
        "O[r] := [direction = >; mechanism = AMPA; reversal_mV = -70.0; weight = 1.0; delay = 0.5];\n"
        f"{AB}\n"
        "x : A O[r] B : y\n"
    )
    r_br = realize(resolve(parse(bad_rev)), parse(bad_rev), seed=1)
    with pytest.raises(TFNEMechanismNotPermitted):
        to_configuration(r_br, duration_ms=5.0, dt_ms=0.1, emitter="adex", adex_decay="exp")

    # Non-contiguous multi-layer cell types refused.
    non_contig = (
        "O[r] := [direction = >; mechanism = AMPA; weight = 1.0; delay = 0.5];\n"
        "L4 := [C = {E, PV}; P = {E: 0.5, PV: 0.5}; N = 4];\n"
        "L2 := [C = {E, PV}; P = {E: 0.5, PV: 0.5}; N = 4];\n"
        "x : L4 O[r] L2 : y\n"
    )
    r_nc = realize(resolve(parse(non_contig)), parse(non_contig), seed=1)
    with pytest.raises(TFNEError, match="contiguous"):
        to_configuration(r_nc, duration_ms=5.0, dt_ms=0.1, emitter="adex", adex_decay="exp")


def test_destexhe2009_tfne_parity_and_refusals():
    spec = _destexhe_tfne(n_rs=160, n_fs=40, p=destexhe_api.P)
    program = parse(spec)
    explicit = resolve(program)
    r = realize(explicit, program, seed=1)

    assert r.path_to_slice("Net.E") == (0, 160)
    assert r.path_to_slice("Net.PV") == (160, 200)
    assert len(r.I["rule_slices"]) == 4
    for key in r.I["rule_slices"]:
        assert key in r.I["rule_origins"]
    summary = realization_summary(r)
    assert len(summary["realization_sha256"]) == 64
    assert summary["realization_sha256"] == realization_summary(realize(explicit, program, seed=1))["realization_sha256"]

    cfg = to_configuration(
        r,
        duration_ms=destexhe_api.KICK_MS,
        dt_ms=destexhe_api.DT_MS,
        emitter="adex",
        adex_decay="exp",
    )
    tfne_model = apply_destexhe_params(jaxfne.construct(cfg), destexhe_api.S2_MAPPING)
    ref_model = destexhe_api.build_spec(n_rs=160, n_fs=40, seed=1)

    tfne_ka = adex_kernel_args(tfne_model, destexhe_api.DT_MS)
    ref_ka = adex_kernel_args(ref_model, destexhe_api.DT_MS)
    assert np.array_equal(tfne_ka["edge_pre"], ref_ka["edge_pre"])
    assert np.array_equal(tfne_ka["edge_post"], ref_ka["edge_post"])
    assert np.array_equal(tfne_ka["edge_weight_nS"], ref_ka["edge_weight_nS"])
    assert np.array_equal(tfne_ka["edge_delay_steps"], ref_ka["edge_delay_steps"])
    assert tuple(
        float(tfne_ka["receptor_tau_ms"][i]) for i in np.asarray(tfne_ka["edge_receptor"]).tolist()
    ) == tuple(
        float(ref_ka["receptor_tau_ms"][i]) for i in np.asarray(ref_ka["edge_receptor"]).tolist()
    )
    assert tuple(
        float(tfne_ka["receptor_reversal_mV"][i]) for i in np.asarray(tfne_ka["edge_receptor"]).tolist()
    ) == tuple(
        float(ref_ka["receptor_reversal_mV"][i]) for i in np.asarray(ref_ka["edge_receptor"]).tolist()
    )

    sim = jaxfne.Simulation(
        duration_ms=destexhe_api.KICK_MS,
        dt_ms=destexhe_api.DT_MS,
        poisson_drive=destexhe_api.kick_drive(seed=1),
    )
    tfne_sig = tfne_model.simulate(sim)
    ref_sig = ref_model.simulate(sim)
    tfne_spikes = np.asarray(tfne_sig.spikes)
    ref_spikes = np.asarray(ref_sig.spikes)
    assert int(tfne_spikes.sum()) > 0
    assert np.array_equal(tfne_spikes, ref_spikes)
    assert np.array_equal(np.asarray(tfne_sig.V_m), np.asarray(ref_sig.V_m))

    # Planted illegal mutations:
    bad_prop = spec.replace("P = {E: 1.0}", "P = {E: 0.8}")
    with pytest.raises(TFNEInvalidProportion):
        resolve(parse(bad_prop))

    bad_canon = spec.replace("mech=ampa, weight=6.0, tau_ms=5.0", "mech=AMPA, weight=6.0, tau_ms=5.0")
    r_bad_canon = realize(resolve(parse(bad_canon)), parse(bad_canon), seed=1)
    with pytest.raises(TFNEMechanismNotPermitted):
        to_configuration(
            r_bad_canon,
            duration_ms=destexhe_api.KICK_MS,
            dt_ms=destexhe_api.DT_MS,
            emitter="adex",
            adex_decay="exp",
        )

    redundant_bare = (
        "O[bare] := [direction = >];\n"
        "E := [C = {E}; N = 4];\n"
        "PV := [C = {PV}; N = 4];\n"
        "V := {E O[bare] PV; E > PV};\n"
        "x : V : y\n"
    )
    with pytest.raises(TFNEProjectionRedundant):
        resolve(parse(redundant_bare))


def test_caminos_tfne_provenance_s14_and_parity():
    # 1. Small p=1.0 bit-exact parity (16 E, 2 PV, 2 SOM) for BOTH explicit 7-rule and S14 forms.
    small_kw = dict(n_e=16, n_pv=2, n_som=2, p=1.0)
    small_explicit = _caminos_tfne_explicit(**small_kw)
    small_s14 = _caminos_tfne_s14_exclusion(**small_kw)

    r_exp_s = realize(resolve(parse(small_explicit)), parse(small_explicit), seed=1)
    r_s14_s = realize(resolve(parse(small_s14)), parse(small_s14), seed=1)
    assert len(r_s14_s.I["exclusions"]) == 2

    cfg_exp_s = to_configuration(
        r_exp_s, duration_ms=50.0, dt_ms=caminos_api.DT_MS, emitter="adex", adex_decay="euler"
    )
    cfg_s14_s = to_configuration(
        r_s14_s, duration_ms=50.0, dt_ms=caminos_api.DT_MS, emitter="adex", adex_decay="euler"
    )
    ref_cfg_s = _caminos_ref_cfg(**small_kw, seed=1)

    m_exp_s = jaxfne.construct(cfg_exp_s)
    m_s14_s = jaxfne.construct(cfg_s14_s)
    m_ref_s = jaxfne.construct(ref_cfg_s)

    e_ref = _edge_multiset(m_ref_s, caminos_api.DT_MS)
    e_exp = _edge_multiset(m_exp_s, caminos_api.DT_MS)
    e_s14 = _edge_multiset(m_s14_s, caminos_api.DT_MS)
    assert e_exp == e_ref
    assert e_s14 == e_ref

    # Zero PV->SOM (16..17 -> 18..19) and SOM->SOM (18..19 -> 18..19) edges.
    for pre, post, _, _, _, _ in e_s14:
        assert not (16 <= pre < 18 and 18 <= post < 20)
        assert not (18 <= pre < 20 and 18 <= post < 20)

    sim_s = jaxfne.Simulation(
        duration_ms=50.0,
        dt_ms=caminos_api.DT_MS,
        poisson_drive=_caminos_drive(n_sources=400, seed=1),
    )
    sig_ref_s = m_ref_s.simulate(sim_s)
    sig_exp_s = m_exp_s.simulate(sim_s)
    sig_s14_s = m_s14_s.simulate(sim_s)
    assert int(np.asarray(sig_ref_s.spikes).sum()) > 0
    assert np.array_equal(np.asarray(sig_exp_s.spikes), np.asarray(sig_ref_s.spikes))
    assert np.array_equal(np.asarray(sig_exp_s.V_m), np.asarray(sig_ref_s.V_m))
    assert np.array_equal(np.asarray(sig_s14_s.spikes), np.asarray(sig_ref_s.spikes))
    assert np.array_equal(np.asarray(sig_s14_s.V_m), np.asarray(sig_ref_s.V_m))

    # 2. Scaled N=950 (800:75:75, p=0.05, 100 ms) provenance + structural/receptor/delay & spikes_to_counts parity.
    scaled_kw = dict(n_e=800, n_pv=75, n_som=75, p=0.05)
    scaled_explicit_src = _caminos_tfne_explicit(**scaled_kw)
    scaled_s14_src = _caminos_tfne_s14_exclusion(**scaled_kw)

    exp_scaled = resolve(parse(scaled_explicit_src))
    r_exp = realize(exp_scaled, parse(scaled_explicit_src), seed=1)
    r_s14 = realize(resolve(parse(scaled_s14_src)), parse(scaled_s14_src), seed=1)

    for realized_obj in (r_exp, r_s14):
        assert realized_obj.path_to_slice("Net.E") == (0, 800)
        assert realized_obj.path_to_slice("Net.Inh.PV") == (800, 875)
        assert realized_obj.path_to_slice("Net.Inh.SOM") == (875, 950)
        assert realized_obj.I["rule_slices"]
        assert set(realized_obj.I["rule_slices"]) <= set(realized_obj.I["rule_origins"])

    assert len(r_s14.I["exclusions"]) == 2
    sum_a = realization_summary(r_exp)["realization_sha256"]
    sum_b = realization_summary(realize(exp_scaled, parse(scaled_explicit_src), seed=1))["realization_sha256"]
    assert len(sum_a) == 64 and sum_a == sum_b

    ka_s14 = adex_kernel_args(
        jaxfne.construct(
            to_configuration(r_s14, duration_ms=100.0, dt_ms=caminos_api.DT_MS, emitter="adex", adex_decay="euler")
        ),
        caminos_api.DT_MS,
    )
    for pre, post in zip(np.asarray(ka_s14["edge_pre"]).tolist(), np.asarray(ka_s14["edge_post"]).tolist()):
        assert not (800 <= pre < 875 and 875 <= post < 950)
        assert not (875 <= pre < 950 and 875 <= post < 950)

    m_exp = jaxfne.construct(
        to_configuration(r_exp, duration_ms=100.0, dt_ms=caminos_api.DT_MS, emitter="adex", adex_decay="euler")
    )
    m_ref = jaxfne.construct(_caminos_ref_cfg(**scaled_kw, seed=1))
    assert _edge_multiset(m_exp, caminos_api.DT_MS) == _edge_multiset(m_ref, caminos_api.DT_MS)

    sim_scaled = jaxfne.Simulation(
        duration_ms=100.0,
        dt_ms=caminos_api.DT_MS,
        poisson_drive=_caminos_drive(
            n_sources=round(0.05 * 800), seed=1, rate_hz=caminos_api.EXT_RATE_HZ * 10.0
        ),
    )
    sig_exp = m_exp.simulate(sim_scaled)
    sig_ref = m_ref.simulate(sim_scaled)
    sp_exp = np.asarray(sig_exp.spikes)
    sp_ref = np.asarray(sig_ref.spikes)
    assert int(sp_exp.sum()) > 0
    sizes = {"E": 800, "PV": 75, "SOM": 75}
    counts_exp = caminos_api.spikes_to_counts(sp_exp, sizes)
    counts_ref = caminos_api.spikes_to_counts(sp_ref, sizes)
    assert np.array_equal(counts_exp, counts_ref)
    assert np.array_equal(np.asarray(sig_exp.V_m), np.asarray(sig_ref.V_m))

    # Planted illegal mutations:
    stale_excl = scaled_explicit_src.replace(
        "O (Net.Inh.SOM[SOM] O[som_pv] Net.Inh.PV[PV]) : y",
        "O (Net.Inh.SOM[SOM] O[som_pv] Net.Inh.PV[PV]) "
        "O (Net.Inh.PV[PV] !> Net.Inh.SOM[SOM]) : y",
    )
    with pytest.raises(TFNEExclusionUnknown):
        realize(resolve(parse(stale_excl)), parse(stale_excl), seed=1)

    unresolved_mech = scaled_explicit_src.replace(
        f"tau_ms={caminos_api.TAU_I_MS}, reversal_mV={caminos_api.REV_I_MV}",
        f"reversal_mV={caminos_api.REV_I_MV}",
    )
    r_unres = realize(resolve(parse(unresolved_mech)), parse(unresolved_mech), seed=1)
    with pytest.raises(TFNEMechanismUnresolved):
        to_configuration(
            r_unres, duration_ms=100.0, dt_ms=caminos_api.DT_MS, emitter="adex", adex_decay="euler"
        )

    missing_rev = scaled_explicit_src.replace(
        f", reversal_mV={caminos_api.REV_I_MV}",
        "",
    )
    r_norev = realize(resolve(parse(missing_rev)), parse(missing_rev), seed=1)
    with pytest.raises(TFNEError):
        to_configuration(
            r_norev, duration_ms=100.0, dt_ms=caminos_api.DT_MS, emitter="adex", adex_decay="euler"
        )

    sub_delay = scaled_explicit_src.replace(f"delay = {caminos_api.DELAY_MS}", "delay = 0.01")
    r_subd = realize(resolve(parse(sub_delay)), parse(sub_delay), seed=1)
    with pytest.raises(TFNEError, match="E_DELAY_ROUNDS_TO_ZERO"):
        to_configuration(
            r_subd, duration_ms=100.0, dt_ms=caminos_api.DT_MS, emitter="adex", adex_decay="euler"
        )
