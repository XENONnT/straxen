import numpy as np
import hypothesis
import strax.testutils
import straxen
from straxen.plugins.raw_records.daqreader import (
    _make_channel_to_detector,
    split_channel_ranges_from_parts,
)

def channel_split_naive(r, channel_ranges):
    """Slower but simpler implementation of straxen.split_channel_ranges."""
    results = []
    for left, right in channel_ranges:
        results.append(r[np.isin(r["channel"], np.arange(left, right + 1))])
    return results


@hypothesis.settings(deadline=None)
@hypothesis.given(strax.testutils.several_fake_records)
def test_channel_split(records):
    channel_range = np.asarray([[0, 0], [1, 2], [3, 3], [4, 999]])
    result = list(straxen.split_channel_ranges(records, channel_range))
    result_2 = channel_split_naive(records, channel_range)

    assert len(result) == len(result_2)
    for i, _ in enumerate(result):
        np.testing.assert_array_equal(
            np.unique(result[i]["channel"]), np.unique(result_2[i]["channel"])
        )
        np.testing.assert_array_equal(result[i], result_2[i])


@hypothesis.settings(deadline=None)
@hypothesis.given(
    records=strax.testutils.several_fake_records,
    data=hypothesis.strategies.data(),
)
def test_channel_split_from_parts(records, data):
    channel_map = {
        "detector_0": (0, 0),
        "detector_1": (1, 2),
        "detector_2": (3, 3),
        "detector_3": (4, 999),
    }

    channel_ranges = np.asarray(list(channel_map.values()))
    channel_to_detector = _make_channel_to_detector(channel_map)

    records = strax.sort_by_time(records)

    # Use different sampling intervals for different detectors.
    for detector_i, (left, right) in enumerate(channel_ranges):
        mask = (
            (records["channel"] >= left)
            & (records["channel"] <= right)
        )
        records["dt"][mask] = 10 * (detector_i + 1)

    # Divide records into pre, central and post parts.
    first_split = data.draw(
        hypothesis.strategies.integers(0, len(records))
    )
    second_split = data.draw(
        hypothesis.strategies.integers(first_split, len(records))
    )

    parts = [
        records[:first_split].copy(),
        records[first_split:second_split].copy(),
        records[second_split:].copy(),
    ]

    # Deliberately use an offset not aligned to the sampling intervals.
    t0 = np.int64(1_700_000_000_000_000_037)

    # Original implementation.
    expected = list(
        straxen.split_channel_ranges(
            np.concatenate(parts),
            channel_ranges,
        )
    )

    for output in expected:
        if len(output):
            dt = output["dt"][0]
            output["time"] += dt * (t0 // dt)

    # Optimized implementation.
    actual, output_sorted = split_channel_ranges_from_parts(
        parts,
        channel_map,
        channel_to_detector,
        records.dtype,
        t0,
    )

    assert len(actual) == len(expected)
    assert np.all(output_sorted)
    assert all(part is None for part in parts)

    for actual_output, expected_output in zip(actual, expected):
        np.testing.assert_array_equal(
            actual_output, expected_output
        )


def test_channel_split_from_parts_unsorted():
    channel_map = {
        "detector_0": (0, 1),
        "detector_1": (2, 3),
    }
    channel_to_detector = _make_channel_to_detector(channel_map)

    records = np.zeros(6, dtype=strax.raw_record_dtype())
    records["dt"] = 10
    records["time"] = [20, 20, 30, 10, 20, 40]
    records["channel"] = [1, 2, 3, 0, 0, 2]

    parts = [
        records[:3].copy(),
        None,
        records[3:].copy(),
    ]

    actual, output_sorted = split_channel_ranges_from_parts(
        parts,
        channel_map,
        channel_to_detector,
        records.dtype,
        np.int64(0),
    )

    np.testing.assert_array_equal(
        output_sorted, [False, True]
    )

    assert all(part is None for part in parts)

    expected = straxen.split_channel_ranges(
        records,
        np.asarray(list(channel_map.values())),
    )

    for actual_output, expected_output in zip(actual, expected):
        np.testing.assert_array_equal(
            strax.sort_by_time(actual_output),
            strax.sort_by_time(expected_output),
        )
