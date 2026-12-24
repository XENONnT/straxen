import strax
import numpy as np
import straxen
import numba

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
        """Extend individual event windows to recover additional S2s."""
    
        peak_times = np.ascontiguousarray( peaks["time"], dtype=np.int64 )
        peak_endtimes = np.ascontiguousarray( strax.endtime(peaks), dtype=np.int64 )
        trigger_times = np.ascontiguousarray( triggers["time"], dtype=np.int64 )
        trigger_ct = np.ascontiguousarray( triggers["center_time"], dtype=np.int64 )
    
        # Preselect all S1 candidates
        s1_mask = (
            (peaks["type"] == 1)
            & ( peaks["tight_coincidence"] >= self.event_s1_min_coincidence )
            & np.isfinite(peaks["area"])
            & (peaks["area"] > 0)
        )
    
        s1_times = peak_times[s1_mask]
        s1_endtimes = peak_endtimes[s1_mask]
        s1_ct = peaks["center_time"][s1_mask]
        s1_areas = peaks["area"][s1_mask]
    
        # Find S1 search ranges for all triggers
        s1_p0 = np.searchsorted(s1_times, t0)
        s1_p1 = np.searchsorted(s1_times, trigger_times)
    
        # Determine the S2 search limit for each trigger
        search_end = self.get_s2_search_end(
            s1_p0,
            s1_p1,
            trigger_times,
            trigger_ct,
            s1_endtimes,
            s1_ct,
            s1_areas,
            self.drift_time_max,
        )
    
        # Preselect all S2 candidates
        s2_mask = (
            (peaks["type"] == 2)
            & np.isfinite(peaks["area"])
            & (peaks["area"] > self.trigger_min_area)
            & (peak_endtimes <= end)
        )
    
        s2_times = peak_times[s2_mask]
        s2_endtimes = peak_endtimes[s2_mask]
        s2_ct = peaks["center_time"][s2_mask]
    
        # Find S2 search ranges for all triggers
        s2_p0 = np.searchsorted( s2_times, trigger_times )
        s2_p1 = np.searchsorted( s2_times, np.minimum(search_end, int(end)), side="right",)
    
        # Extend event windows
        return self.get_extended_endtimes(
            t1,
            s2_p0,
            s2_p1,
            trigger_ct,
            search_end,
            s2_ct,
            s2_endtimes,
            int(self.right_extension),
            int(end),
        )

    @staticmethod
    @numba.njit
    def get_s2_search_end(
        s1_p0,
        s1_p1,
        trigger_times,
        trigger_ct,
        s1_endtimes,
        s1_ct,
        s1_areas,
        drift_time_max,
    ):
        """Determine the S2 search limit for each trigger."""
    
        # Default: S2-only event
        search_end = trigger_ct + drift_time_max
    
        for i in range(len(trigger_ct)):
            best_area = 0.0
            for j in range(s1_p0[i], s1_p1[i]):
                dt = trigger_ct[i] - s1_ct[j]
                if ( (s1_endtimes[j] <= trigger_times[i]) and (dt > 0) and (dt <= drift_time_max) and (s1_areas[j] >= best_area) ):
                    best_area = s1_areas[j]
                    search_end[i] = ( s1_ct[j] + drift_time_max )
    
        return search_end

    @staticmethod
    @numba.njit
    def get_extended_endtimes(
        t1,
        s2_p0,
        s2_p1,
        trigger_ct,
        search_end,
        s2_ct,
        s2_endtimes,
        right_extension,
        end,
    ):
        """Extend event windows using additional S2 candidates."""
        result = t1.copy()
        for i in range(len(t1)):
            max_endtime = t1[i]
            for j in range(s2_p0[i], s2_p1[i]):
                if ( (s2_ct[j] > trigger_ct[i]) and (s2_ct[j] <= search_end[i]) and (s2_endtimes[j] > max_endtime) ):
                    max_endtime = s2_endtimes[j]
            if max_endtime > t1[i]:
                result[i] = min( max_endtime + right_extension, end, )
        return result

    @staticmethod
    def merge_event_windows(t0, t1):
        """Merge overlapping event windows sorted by start time."""
        if not len(t0):
            return t0, t1
    
        cumulative_endtime = np.maximum.accumulate(t1)
        new_event = np.concatenate(( np.array([True]), t0[1:] > cumulative_endtime[:-1], ))
        event_start_indices = np.flatnonzero(new_event)
        return ( t0[event_start_indices], np.maximum.reduceat(t1, event_start_indices),)
    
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
