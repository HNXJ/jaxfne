"""0.5.4 item 1 (E1b): ensemble structural aspects, one by one.

Cross-area edges (explicit, with realized delays), geometry (offset_x keeps
depth, separates x), probes/fields (run + finite), continuation (chunked ==
continuous on the ensemble, and equal to the members' solo trajectories),
HDP engagement, batch determinism. Batch draws one global stream per
replicate by design (statistics utility); member solo-equivalence is
claimed for simulate(), not for batch.
"""

import sys

import numpy as np
import pytest

import jaxfne as jtfne

D_MS, DT_MS, SEED = 40.0, 0.5, 7
N1, N2 = 12, 8
# O-NUM (Hamm 2026-11-22): bit-exact identity is shown on Windows and Linux only; on macOS V_m
# differs by up to 1.5e-3 mV (artifacts/assurance/o_num_ruling_packet.md).
DARWIN_SKIP = pytest.mark.skipif(sys.platform == "darwin", reason="O-NUM: macOS V_m not bit-exact (ruling packet)")


def _col(name, n, seed, probes=("spikes", "V_m"), **runtime_kw):
    cfg = (
        jtfne.Configuration()
        .runtime(
            duration_ms=40, dt_ms=DT_MS, seed=seed, recurrent_backend="edge_list", **runtime_kw
        )
        .column(name, layers=["L2/3", "L4"], n=n)
        .cell_types({"E": 0.8, "PV": 0.2})
        .connectivity()
        .set_emitter(family="izhikevich")
        .probes(list(probes), n_contacts=8)
    )
    return jtfne.construct(cfg)


def _field_col(name, n, seed):
    cfg = (
        jtfne.Configuration()
        .runtime(duration_ms=40, dt_ms=DT_MS, seed=seed, recurrent_backend="edge_list")
        .column(name, layers=["L2/3", "L4"], n=n)
        .cell_types({"E": 0.8, "PV": 0.2})
        .connectivity()
        .set_emitter(family="izhikevich")
        .probes(["spikes", "V_m", "LFP", "CSD"], n_contacts=8)
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann")
    )
    return jtfne.construct(cfg)


def _sim(model, seed):
    return jtfne.simulate(model, duration_ms=D_MS, dt_ms=DT_MS, seed=seed)


def test_cross_edges_explicit_with_realized_delay():
    m1, m2 = _col("V1", N1, 0), _col("V2", N2, 1)
    ens = jtfne.connect(
        m1,
        m2,
        namespace=("A", "B"),
        edges=[
            dict(
                source={"model": 0, "area": "V1", "cell_type": "E"},
                target={"model": 1, "area": "V2"},
                probability=0.5,
                weight=0.5,
                sign="excitatory",
                delay_ms=2.0,
            )
        ],
    )
    el = ens.params["edge_list"]
    pre = np.asarray(el.pre)
    post = np.asarray(el.post)
    cross = (pre < N1) & (post >= N1)
    assert int(cross.sum()) > 0
    assert int((~cross).sum()) > 0  # member-internal edges preserved
    assert sorted(set(np.asarray(el.delay_steps)[cross].tolist())) == [4]
    md = ens.cfg.metadata["ensemble"]
    assert md["cross_model_edges"] == int(cross.sum())
    assert md["dt_ms"] == DT_MS


def test_member_internal_delays_preserved():
    m1, m2 = _col("V1", N1, 0), _col("V2", N2, 1)
    ens = jtfne.connect(m1, m2, namespace=("A", "B"))
    el = ens.params["edge_list"]
    assert list(np.asarray(el.delay_steps)) == (
        list(np.asarray(m1.params["edge_list"].delay_steps))
        + list(np.asarray(m2.params["edge_list"].delay_steps))
    )


def test_geometry_offset_x_preserves_depth():
    m1, m2 = _col("V1", N1, 0), _col("V2", N2, 1)
    ens = jtfne.connect(m1, m2, namespace=("A", "B"))
    pos = np.asarray(ens.params["positions"])
    solo = np.concatenate(
        [np.asarray(m1.params["positions"]), np.asarray(m2.params["positions"])],
        axis=0,
    )
    assert np.array_equal(pos[:, 1:], solo[:, 1:])  # y/z untouched
    assert float(pos[:N1, 0].max()) < float(pos[N1:, 0].min())  # x disjoint


def test_field_probes_run_finite_on_ensemble():
    ens = jtfne.connect(_field_col("V1", N1, 0), _field_col("V2", N2, 1), namespace=("A", "B"))
    sig = _sim(ens, SEED)
    assert sig.field is not None
    assert bool(np.isfinite(np.asarray(sig.field.lfp_proxy)).all())


@DARWIN_SKIP
@pytest.mark.recorded_on("cpu")
def test_continuation_matches_continuous_and_solo():
    m1, m2 = _col("V1", N1, 0), _col("V2", N2, 1)
    ens = jtfne.connect(m1, m2, namespace=("A", "B"))
    full = _sim(ens, SEED)
    seg1, st = jtfne.simulate(ens, duration_ms=20.0, dt_ms=DT_MS, seed=SEED, return_state=True)
    seg2 = jtfne.simulate(ens, duration_ms=20.0, dt_ms=DT_MS, seed=SEED, continuation=st)
    cat = np.concatenate([np.asarray(seg1.V_m), np.asarray(seg2.V_m)], axis=0)
    assert np.array_equal(np.asarray(full.V_m), cat)
    solo0 = _sim(m1, jtfne.ensemble_member_seed(SEED, 0, 2))
    assert np.array_equal(np.asarray(full.V_m)[:, :N1], np.asarray(solo0.V_m))


@DARWIN_SKIP
def test_continuation_matches_continuous_and_solo_within_fma_bound():
    """Cross-backend FMA bound between multi-step scan and single-step continuation HLOs."""
    m1, m2 = _col("V1", N1, 0), _col("V2", N2, 1)
    ens = jtfne.connect(m1, m2, namespace=("A", "B"))
    full = _sim(ens, SEED)
    seg1, st = jtfne.simulate(ens, duration_ms=20.0, dt_ms=DT_MS, seed=SEED, return_state=True)
    seg2 = jtfne.simulate(ens, duration_ms=20.0, dt_ms=DT_MS, seed=SEED, continuation=st)
    cat_v = np.concatenate([np.asarray(seg1.V_m), np.asarray(seg2.V_m)], axis=0)
    cat_s = np.concatenate([np.asarray(seg1.spikes), np.asarray(seg2.spikes)], axis=0)
    assert np.array_equal(np.asarray(full.spikes), cat_s)
    np.testing.assert_allclose(np.asarray(full.V_m), cat_v, rtol=1e-5, atol=1e-5)
    solo0 = _sim(m1, jtfne.ensemble_member_seed(SEED, 0, 2))
    assert np.array_equal(np.asarray(full.spikes)[:, :N1], np.asarray(solo0.spikes))
    np.testing.assert_allclose(np.asarray(full.V_m)[:, :N1], np.asarray(solo0.V_m), rtol=1e-5, atol=1e-5)


def test_hdp_engages_on_ensemble():
    ens = jtfne.connect(
        _col("V1", N1, 0, enable_hdp=True), _col("V2", N2, 1, enable_hdp=True), namespace=("A", "B")
    )
    sig = _sim(ens, SEED)
    assert bool(np.isfinite(np.asarray(sig.V_m)).all())
    assert sig.metadata.get("hdp", {}).get("enabled") is True


def test_batch_deterministic_on_ensemble():
    m1, m2 = _col("V1", N1, 0), _col("V2", N2, 1)
    ens = jtfne.connect(m1, m2, namespace=("A", "B"))
    kw = dict(duration_ms=D_MS, dt_ms=DT_MS, seed=SEED)
    b1 = ens.simulate_batch(jtfne.Simulation(**kw), n_seeds=2)
    b2 = ens.simulate_batch(jtfne.Simulation(**kw), n_seeds=2)
    assert np.array_equal(np.asarray(b1["V_m"]), np.asarray(b2["V_m"]))


def test_three_area_chain_runs_with_owned_ranges():
    m = [_col(f"V{i}", n, i) for i, n in enumerate((10, 8, 6))]
    ens = jtfne.connect(
        *m,
        namespace=("A", "B", "C"),
        edges=[
            dict(
                source={"model": 0, "area": "V0", "cell_type": "E"},
                target={"model": 1, "area": "V1"},
                probability=0.3,
                weight=0.5,
                sign="excitatory",
            ),
            dict(
                source={"model": 1, "area": "V1", "cell_type": "E"},
                target={"model": 2, "area": "V2"},
                probability=0.3,
                weight=0.5,
                sign="excitatory",
            ),
        ],
    )
    own = jtfne.ensemble_edge_ownership(ens)
    assert len(own["member_ranges"]) == 3 and len(own["cross_ranges"]) == 2
    sig = _sim(ens, SEED)
    assert bool(np.isfinite(np.asarray(sig.V_m)).all())


@DARWIN_SKIP
def test_three_area_no_cross_middle_member_identity():
    # Solo-identity needs zero cross edges (cross current would couple);
    # the middle member exercises a non-edge block position.
    m = [_col(f"V{i}", n, i) for i, n in enumerate((10, 8, 6))]
    ens = jtfne.connect(*m, namespace=("A", "B", "C"))
    sig = _sim(ens, SEED)
    s1 = jtfne.ensemble_member_seed(SEED, 1, 3)
    solo = _sim(m[1], s1)
    assert np.array_equal(np.asarray(sig.V_m)[:, 10:18], np.asarray(solo.V_m))
    assert np.array_equal(np.asarray(sig.spikes)[:, 10:18], np.asarray(solo.spikes))


def test_ensemble_survives_edge_list_serialization_roundtrip():
    """H4: the composed recurrence (member + cross edges with delays)
    persists through JSON text bit-exactly; reconnecting the same members
    reproduces the ensemble and its run."""
    import json

    m1, m2 = _col("V1", N1, 0), _col("V2", N2, 1)
    ens = jtfne.connect(
        m1,
        m2,
        namespace=("A", "B"),
        edges=[
            dict(
                source={"model": 0, "area": "V1", "cell_type": "E"},
                target={"model": 1, "area": "V2"},
                probability=0.5,
                weight=0.5,
                sign="excitatory",
                delay_ms=2.0,
            )
        ],
    )
    el = ens.params["edge_list"]
    payload = json.loads(json.dumps(el.to_dict(), allow_nan=False))
    restored = type(el).from_dict(payload)
    for name in ("pre", "post", "weight", "delay_steps"):
        assert np.array_equal(np.asarray(getattr(restored, name)), np.asarray(getattr(el, name))), (
            name
        )
    # ensemble metadata itself is JSON-safe (H11/H4: no local artifacts).
    json.dumps(ens.cfg.metadata["ensemble"], allow_nan=False)
    # reconnecting the same members reproduces edges and run bit-exactly.
    ens2 = jtfne.connect(
        m1,
        m2,
        namespace=("A", "B"),
        edges=[
            dict(
                source={"model": 0, "area": "V1", "cell_type": "E"},
                target={"model": 1, "area": "V2"},
                probability=0.5,
                weight=0.5,
                sign="excitatory",
                delay_ms=2.0,
            )
        ],
    )
    el2 = ens2.params["edge_list"]
    assert np.array_equal(np.asarray(el2.pre), np.asarray(el.pre))
    assert np.array_equal(np.asarray(el2.post), np.asarray(el.post))
    assert np.array_equal(np.asarray(_sim(ens, SEED).V_m), np.asarray(_sim(ens2, SEED).V_m))
