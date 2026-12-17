"""For all of the context, do a quick check to see that we are able to search a field (i.e. can
build the dependencies in the context correctly) See issue #233 and PR #236."""

import unittest
import numpy as np
import straxen
from straxen.contexts import xenonnt, xenonnt_online, xenonnt_led


##
# XENONnT
##


def test_xenonnt():
    st = xenonnt(_database_init=False)
    st.search_field("time")


def test_sr3_peak_split_threshold(monkeypatch):
    base = xenonnt(_database_init=False)
    base.set_config({"gain_model": (1.0,) * straxen.n_tpc_pmts, "hit_min_amplitude": 1})
    original = (None, ((0.5, 1.0), (6.0, 0.4)), ((2.5, 1.0), (5.625, 0.4)))
    linear = (None, original[1], ((2.65625, 0.97), (5.625, 0.24)))

    monkeypatch.delitem(straxen.URLConfig._LOOKUP, "science_run", raising=False)
    standalone = base.get_single_plugin("000001", "peaklets")
    assert standalone.peak_split_gof_threshold == original

    # Stand in for cutax, which is optional in straxen. Use the same context across SRs.
    def science_run(run_id, phase=True):
        assert phase is False
        return {"000001": "sr3", "000002": "sr2"}[run_id]

    monkeypatch.setitem(straxen.URLConfig._LOOKUP, "science_run", science_run)
    base = base.new_context()
    assert base.get_single_plugin("000001", "peaklets").lineage != standalone.lineage
    for run_id, expected in (("000001", linear), ("000002", original), ("000001", linear)):
        assert base.get_single_plugin(run_id, "peaklets").peak_split_gof_threshold == expected

    # FUSE substitutes the corrections run in the URL and keeps a dummy simulation ID.
    sim = base.new_context(config={"sr": "science_run://000001?phase=False"})
    assert sim.get_single_plugin("000002", "peaklets").peak_split_gof_threshold == linear

    run_id = "000002"
    sr2 = base.new_context(config={"sr": "sr2"})
    sr3 = base.new_context(config={"sr": "sr3"})
    default = sr2.get_single_plugin(run_id, "peaklets")
    candidate = sr3.get_single_plugin(run_id, "peaklets")
    assert default.peak_split_gof_threshold == original
    assert candidate.peak_split_gof_threshold == linear
    assert default.lineage != candidate.lineage
    control = sr3.new_context(config={"peak_split_gof_threshold": original})
    assert control.get_single_plugin(run_id, "peaklets").peak_split_gof_threshold == original

    # At 100 ns rise time the plugin gives equal weight to the S1 and S2 curves.
    # Sample below, at, between and above the S2 anchors.
    log_area = np.array([2, 2.65625, 4.140625, 5.625, 6])
    peaks = np.zeros(
        len(log_area), dtype=[("area", float), ("area_decile_from_midpoint", float, 11)]
    )
    peaks["area"] = 10**log_area
    peaks["area_decile_from_midpoint"][:, 1] = -100
    s1 = np.interp(log_area, [0.5, 6.0], [1.0, 0.4])
    expected_s2 = np.array([0.97, 0.97, 0.605, 0.24, 0.24])
    actual = candidate.natural_breaks_threshold(peaks)
    np.testing.assert_allclose(actual, (s1 + expected_s2) / 2)
    np.testing.assert_allclose(actual[1], default.natural_breaks_threshold(peaks)[1])


@unittest.skipIf(not straxen.utilix_is_configured(), "No db access, cannot test!")
def test_xenonnt_online_with_online_frontend():
    st = xenonnt_online(include_online_monitor=True)
    for sf in st.storage:
        if "OnlineMonitor" == sf.__class__.__name__:
            break
    else:
        raise ValueError(f"Online monitor not in {st.storage}")


@unittest.skipIf(not straxen.utilix_is_configured(), "No db access, cannot test!")
def test_xenonnt_online_rucio_local():
    st = xenonnt_online(include_rucio_local=True, _rucio_local_path="./test")
    for sf in st.storage:
        if "RucioLocalFrontend" == sf.__class__.__name__:
            break
    else:
        raise ValueError(f"Online monitor not in {st.storage}")


@unittest.skipIf(not straxen.utilix_is_configured(), "No db access, cannot test!")
def test_xennonnt_online():
    st = xenonnt_online(_database_init=False)
    st.search_field("time")


@unittest.skipIf(not straxen.utilix_is_configured(), "No db access, cannot test!")
def test_xenonnt_led():
    st = xenonnt_led(_database_init=False)
    st.search_field("time")
