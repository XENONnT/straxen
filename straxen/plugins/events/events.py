import strax
import numpy as np
import straxen

export, __all__ = strax.exporter()


@export
class Events(strax.OverlapWindowPlugin):
    """Plugin which defines an "event" in our TPC.

    An event is defined by peak(s) in fixed range of time around a peak
    which satisfies certain conditions:
        1. The triggering peak must have a certain area.
        2. The triggering peak must have less than "trigger_max_proximity".

    Note:
        The time range which defines an event gets chopped at the chunk
        boundaries. This happens at invalid boundaries of the

    """

    __version__ = "0.2.0"

    depends_on = ("peak_basics", "peak_proximity")
    provides = "events"
    data_kind = "events"

    save_when = strax.SaveWhen.EXPLICIT

    dtype = [
        ("event_number", np.int64, "Event number in this dataset"),
        ("time", np.int64, "Event start time in ns since the unix epoch"),
        ("endtime", np.int64, "Event end time in ns since the unix epoch"),
    ]

    events_seen = 0

    use_s1_based_event_extension = straxen.URLConfig(
        default=False,
        type=bool,
        help=("Extend individual event windows to recover additional S2s within the maximum drift time from the provisional S1, or from the triggering S2 if no S1 is found."),
    )

    electron_drift_velocity = straxen.URLConfig(
        default="xedocs://electron_drift_velocities?attr=value&run_id=plugin.run_id&version=ONLINE",
        cache=True,
        help="Vertical electron drift velocity in cm/ns (1e4 m/ms)",
    )

    trigger_min_area = straxen.URLConfig(
        default=240,
        type=(int, float),
        help="Peaks must have more area (PE) than this to cause events",
    )

    trigger_feature = straxen.URLConfig(
        default="proximity_score",
        type=str,
        help="Feature as event building criterion",
    )

    trigger_max_proximity = straxen.URLConfig(
        default=1.5e-2,
        type=(int, float),
        help="Peaks must have less proximity score to cause events",
    )

    # TODO: extand the padding to cover all multiple scattering
    left_event_extension = straxen.URLConfig(
        default=int(0.1e6),
        type=(int, float),
        help=(
            "Extend events this many ns to the left from each "
            "triggering peak. This extension is added to the maximum "
            "drift time."
        ),
    )

    right_event_extension = straxen.URLConfig(
        default=int(0.1e6),
        type=(int, float),
        help="Extend events this many ns to the right from each triggering peak.",
    )

    max_drift_length = straxen.URLConfig(
        default=straxen.tpc_z,
        type=(int, float),
        help="Total length of the TPC from the bottom of gate to the top of cathode wires [cm]",
    )

    event_s1_min_coincidence = straxen.URLConfig(
        default=2,
        infer_type=False,
        help=(
            "Event level S1 min coincidence. Should be >= "
            "s1_min_coincidence in the peaklet classification"
        ),
    )

    s1_min_coincidence = straxen.URLConfig(
        default=2, type=int, help="Minimum tight coincidence necessary to make an S1"
    )

    event_exclude_s3 = straxen.URLConfig(
        default=True,
        type=bool,
        help="Event will not be built if S3 is present in the window",
    )

    diagnose_overlapping = straxen.URLConfig(
        track=False, default=True, infer_type=False, help="Enable runtime checks for disjointness"
    )

    def setup(self):
        if self.s1_min_coincidence > self.event_s1_min_coincidence:
            raise ValueError(
                "Peak s1 coincidence requirement should be smaller "
                "or equal to event_s1_min_coincidence"
            )
        self.drift_time_max = int(self.max_drift_length / self.electron_drift_velocity)
        # Left_extension and right_extension should be computed in setup to be
        # reflected in cutax too.
        self.left_extension = self.left_event_extension + self.drift_time_max
        self.right_extension = self.right_event_extension

    def get_window_size(self):
        # Take a large window for safety, events can have long tails
        window = 10 * (self.left_event_extension + self.drift_time_max + self.right_event_extension)

        if self.use_s1_based_event_extension:
            window += self.drift_time_max

        return window

    def _is_triggering(self, peaks):
        _is_triggering = peaks["area"] > self.trigger_min_area
        _is_triggering &= peaks["type"] == 2
        _is_triggering &= peaks[self.trigger_feature] <= self.trigger_max_proximity
        return _is_triggering

    def extend_event_windows(self, peaks, triggers, t0, t1, end):
        """Extend individual event windows to recover additional S2s.
        Use the largest S1 before each triggering S2 as a provisional S1. If no S1 is found, use the triggering S2 instead.
        The provisional S1 is only used to determine the event window. Main and alternative peaks are selected in EventBasicsVanilla.
        """

        t1 = t1.copy()

        peak_times = peaks["time"]
        peak_endtimes = strax.endtime(peaks)

        for event_i, trigger in enumerate(triggers):
            trigger_ct = trigger["center_time"]
            # Find S1 candidates before the triggering S2
            p0, p1 = np.searchsorted( peak_times, [t0[event_i], trigger["time"]], )
            sp = peaks[p0:p1]
            dt = trigger_ct - sp["center_time"]
            s1_mask = (
                (sp["type"] == 1)
                & ( sp["tight_coincidence"] >= self.event_s1_min_coincidence )
                & (peak_endtimes[p0:p1] <= trigger["time"])
                & (dt > 0)
                & (dt <= self.drift_time_max)
                & np.isfinite(sp["area"])
                & (sp["area"] > 0)
            )

            s1_candidates = sp[s1_mask]
            if len(s1_candidates):
                # Select the largest S1
                s1_order = strax.stable_argsort( s1_candidates["area"] )
                provisional_s1 = s1_candidates[s1_order[-1]]
                search_end = ( provisional_s1["center_time"] + self.drift_time_max)

            else:
                # S2-only event
                search_end = ( trigger_ct + self.drift_time_max)

            # Find S2 candidates after the triggering S2
            p2 = np.searchsorted( peak_times, min(search_end, end), side="right",)
            sp = peaks[p1:p2]
            sp_endtimes = peak_endtimes[p1:p2]

            s2_mask = (
                (sp["type"] == 2)
                & np.isfinite(sp["area"])
                & (sp["area"] > self.trigger_min_area)
                & (sp["center_time"] > trigger_ct)
                & (sp["center_time"] <= search_end)
                & (sp_endtimes > t1[event_i])
                & (sp_endtimes <= end)
            )

            if not np.any(s2_mask):
                continue

            # Extend the event window to include additional S2s
            new_endtime = ( int(np.max(sp_endtimes[s2_mask])) + int(self.right_extension) )
            t1[event_i] = min(new_endtime, end)

        return t1

    @staticmethod
    def merge_event_windows(t0, t1):
        """Merge overlapping event windows.
        The input windows must be sorted by their start times.
        """
        if not len(t0):
            return t0, t1

        starts = [t0[0]]
        ends = [t1[0]]

        for start, end in zip(t0[1:], t1[1:]):
            if start <= ends[-1]:
                ends[-1] = max(ends[-1], end)
            else:
                starts.append(start)
                ends.append(end)

        return ( np.asarray(starts, dtype=np.int64), np.asarray(ends, dtype=np.int64),)

    def compute(self, peaks, start, end):
        _is_triggering = self._is_triggering(peaks)

        triggers = peaks[_is_triggering]
        if self.use_s1_based_event_extension:

            # Create an individual window for each triggering S2
            t0 = triggers["time"] - int(self.left_extension)
            t1 = strax.endtime(triggers) + int(self.right_extension)

            # Don't extend beyond the chunk boundaries
            t0 = np.clip(t0, start, end)
            t1 = np.clip(t1, start, end)

            # Extend each event window independently
            t1 = self.extend_event_windows(
                peaks,
                triggers,
                t0,
                t1,
                end,
            )

            # Merge overlapping event windows
            t0, t1 = self.merge_event_windows(t0, t1)

        else:

            # Join nearby triggers
            t0, t1 = strax.find_peak_groups(
                triggers,
                gap_threshold=self.left_extension + self.right_extension + 1,
                left_extension=self.left_extension,
                right_extension=self.right_extension,
            )

            # Don't extend beyond the chunk boundaries
            # This will often happen for events near the invalid boundary of the
            # overlap processing (which should be thrown away)
            # The different chunking causes different results, but this is
            # NOT tracked by lineage
            t0 = np.clip(t0, start, end)
            t1 = np.clip(t1, start, end)

        result = np.zeros(len(t0), self.dtype)
        result["time"] = t0
        result["endtime"] = t1

        if self.event_exclude_s3:
            # type 3 high energy gas scintillation xenon:xenonnt:lsanchez:som_sr1b_summary_note
            split_peaks = strax.split_by_containment(peaks, result)
            has_s3 = np.array([np.any(sp["type"] == 3) for sp in split_peaks]).astype(bool)
            result = result[~has_s3]

        # because this is an overlap window plugin, event_number is not continuous
        result["event_number"] = np.arange(len(result)) + self.events_seen
        self.events_seen += len(result)

        if not result.size > 0:
            print("Found chunk without events?!")

        if self.diagnose_overlapping and len(result):
            # Check if the event windows overlap
            _event_window_do_not_overlap = (strax.endtime(result)[:-1] - result["time"][1:]) <= 0
            assert np.all(_event_window_do_not_overlap), "Events not disjoint"

        return result
