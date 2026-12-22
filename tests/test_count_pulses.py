from hypothesis import given, settings, strategies
import strax.testutils
import straxen
import numpy as np
from straxen.plugins.records.records import find_hits_compact

@settings(deadline=None, max_examples=10)
@given(strax.testutils.several_fake_records)
def test_count_pulses(records):
    _check_pulse_count(records)


@settings(deadline=None, max_examples=10)
@given(strax.testutils.several_fake_records_one_channel)
def test_count_pulses_2(records):
    _check_pulse_count(records)


def _check_pulse_count(records):
    # numba starts complaining if n_channels == 1, maybe file bug?
    n_ch = records["channel"].max() + 2 if len(records) else 0
    counts = straxen.plugins.records.count_pulses(records, n_channels=n_ch)

    assert counts.dtype == straxen.pulse_count_dtype(n_ch)

    if not len(records):
        assert len(counts) == 0
        return

    assert len(counts) == 1
    count = counts[0]

    # Check total pulse count and area
    for ch, n in enumerate(counts[0]["pulse_count"]):
        rc = records[records["channel"] == ch]
        rc0 = rc[rc["record_i"] == 0]

        assert n == len(rc0)
        assert count["pulse_area"][ch] == rc["area"].sum()

        # Not sure how to check lone pulses other than duplicating logic
        # already in count_pulses, so just do a basic check:
        assert count["lone_pulse_area"][ch] <= count["pulse_area"][ch]

        # Check baseline values:
        # nan does not exist for integer:
        if len(rc0):
            mean = (
                straxen.NO_PULSE_COUNTS
                if np.isnan(np.mean(rc0["baseline"]))
                else int(np.mean(rc0["baseline"]))
            )
            assert count["baseline_mean"][ch] == mean
            if not np.isnan(count["baseline_rms_mean"][ch]):
                assert count["baseline_rms_mean"][ch] == np.mean(rc0["baseline_rms"])
            else:
                assert np.isnan(np.mean(rc0["baseline_rms"]))


@settings(deadline=None)
@given(
    records=strategies.one_of(
        strax.testutils.several_fake_records,
        strax.testutils.several_fake_records_one_channel,
    ),
    min_amplitude=strategies.integers(1, 20),
    buffer_size=strategies.integers(1, 20),
)
def test_find_hits_compact(records, min_amplitude, buffer_size):
    expected = strax.find_hits(
        records,
        min_amplitude=min_amplitude,
    )

    actual = find_hits_compact(
        records,
        min_amplitude=min_amplitude,
        buffer_size=buffer_size,
    )

    assert actual.dtype.names == ("record_i", "left", "right")
    assert len(actual) == len(expected)

    for field in actual.dtype.names:
        assert actual.dtype[field] == expected.dtype[field]

        np.testing.assert_array_equal(
            actual[field], expected[field]
        )


def test_find_hits_compact_buffer_reuse():
    records = np.zeros(3, dtype=strax.record_dtype(10))

    records["dt"] = 10
    records["length"] = 10
    records["pulse_length"] = 10
    records["time"] = [0, 100, 200]
    records["channel"] = [0, 1, 2]

    records["data"][:] = [0, 10, 0, 10, 0, 10, 0, 10, 0, 0]

    expected = strax.find_hits(
        records,
        min_amplitude=5,
    )

    assert len(expected) == 12

    actual = find_hits_compact(
        records,
        min_amplitude=5,
        buffer_size=2,
    )

    assert len(actual) == len(expected)

    for field in actual.dtype.names:
        np.testing.assert_array_equal(
            actual[field], expected[field]
        )
