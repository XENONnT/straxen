import numpy as np
import strax
import straxen
from straxen.plugins.defaults import DEFAULT_POSREC_ALGO
from straxen.plugins.peaklets.peaklet_positions_cnf import PeakletPositionsCNF


export, __all__ = strax.exporter()


@export
class EventPositionContour(strax.Plugin):
    """A strax plugin that computes event position contours and applies field distortion corrections
    using the conditional normalising flow model. For information on the model, see note_.

    .. _note: https://xe1t-wiki.lngs.infn.it/doku.php?id=xenon:xenonnt:juehang:flow_posrec_proposal_sr2 # noqa: E501

    This plugin calculates position contours for S2 and alternative S2 signals, and applies
    field distortion corrections to improve the accuracy of position reconstruction.

    Attributes:
        __version__ (str): Version of the plugin.
        depends_on (tuple): Input data types required for this plugin.
        provides (str): Output data type provided by this plugin.
        compressor (str): Compression algorithm used for data storage.
        data_kind (str): Kind of data this plugin processes.

    Configuration options:
        n_poly (int): Number of points in the uncertainty contour.
        electron_drift_velocity (float): Electron drift velocity in cm/ns.
        fdc_map (str): Path to the 3D field distortion correction map.
        use_fdc_for_contour (bool): Whether to use full FDC for
        position reconstruction uncertainty contours.

    """

    __version__ = "0.2.0"

    depends_on = ("event_basics", "event_positions", "event_area_per_channel")

    provides = "event_position_contour"
    compressor = "zstd"
    data_kind = "events"

    default_reconstruction_algorithm = straxen.URLConfig(
        default=DEFAULT_POSREC_ALGO, help="default reconstruction algorithm that provides (x,y)"
    )

    n_poly = straxen.URLConfig(
        default=16,
        infer_type=False,
        help="Size of uncertainty contour",
    )

    N_chunk_max = straxen.URLConfig(
        default=4096,
        infer_type=False,
        help="Maximum size of chunk for vectorised JAX function",
    )
    
    sig = straxen.URLConfig(
        default=0.393,
        infer_type=False,
        help="Confidence level of contour",
    )
    
    log_area_scale = straxen.URLConfig(
        default=10,
        infer_type=False,
        help="Scaling parameter for log area",
    )
    
    cnf_pred_function = straxen.URLConfig(
        default=(
            "jax://resource://xedocs://posrec_models"
            "?kind=cnf&attr=value&n_poly=plugin.n_poly&sig=plugin.sig&fmt=abs_path"
            "&version=ONLINE&run_id=plugin.run_id"
        ),
        help="Compiled JAX function",
    )
    
    n_top_pmts = straxen.URLConfig(
        default=straxen.n_top_pmts,
        infer_type=False,
        help="Number of top PMTs",
    )
    
    min_reconstruction_area = straxen.URLConfig(
        help="Skip reconstruction if area (PE) is less than this",
        default=0,
        infer_type=False,
    )

    electron_drift_velocity = straxen.URLConfig(
        default="xedocs://electron_drift_velocities?attr=value&run_id=plugin.run_id&version=ONLINE",
        cache=True,
        help="Vertical electron drift velocity in cm/ns (1e4 m/ms)",
    )

    fdc_map = straxen.URLConfig(
        default="xedocs://fdc_maps"
        "?algorithm=plugin.default_reconstruction_algorithm&run_id=plugin.run_id"
        "&attr=map&scale_coordinates=plugin.coordinate_scale&version=ONLINE",
        infer_type=False,
        help="3D field distortion correction map path",
    )

    use_fdc_for_contour = straxen.URLConfig(
        infer_type=False,
        help=(
            "Whether to use full FDC for position reconstruction uncertainty contours. "
            "Uses the FDC of the central point if false."
        ),
        default=False,
    )

    def infer_dtype(self):
        """Infer the data type for the output array.

        Returns:
            list: A list of tuples defining the structure of the output array.

        """
        # Define information lines for different signal types
        infoline = {
            "s1": "main S1",
            "s2": "main S2",
            "alt_s1": "alternative S1",
            "alt_s2": "alternative S2",
        }
        dtype = []

        # Add fields for position contours
        ptypes = ["s2", "alt_s2"]
        for type_ in ptypes:
            dtype += [
                (
                    (
                        f"Position uncertainty contour for {infoline[type_]}",
                        f"{type_}_position_contour_cnf",
                    ),
                    np.float32,
                    (self.n_poly + 1, 2),
                ),
                (
                    (
                        f"Area in position uncertainty contour for {infoline[type_]}",
                        f"{type_}_position_contour_area_cnf",
                    ),
                    np.float32,
                ),
                (
                    (
                        f"Re-reconstructed CNF X position for {infoline[type_]} (cm)",
                        f"{type_}_x_cnf_reconstructed",
                    ),
                    np.float32,
                ),
                (
                    (
                        f"Re-reconstructed CNF Y position for {infoline[type_]} (cm)",
                        f"{type_}_y_cnf_reconstructed",
                    ),
                    np.float32,
                ),
            ]

        # Add fields for flow position contour and corrected positions
        dtype += [
            (
                (
                    "Position uncertainty contour, field-distortion corrected (cm)",
                    "position_contour_cnf_fdc",
                ),
                np.float32,
                (self.n_poly + 1, 2),
            ),
            (
                ("Reconstructed cnf S2 X position, field-distortion corrected (cm)", "x_cnf_fdc"),
                np.float32,
            ),
            (
                ("Reconstructed cnf S2 Y position, field-distortion corrected (cm)", "y_cnf_fdc"),
                np.float32,
            ),
        ]
        dtype += strax.time_fields
        return dtype

    def setup(self):
        """Set up the plugin by initializing coordinate scales and loading the FDC map."""
        self.coordinate_scales = [1.0, 1.0, -self.electron_drift_velocity]
        self.map = self.fdc_map

    def compute(self, events):
        """Compute event position contours and apply field distortion corrections.

        Args:
            events (np.ndarray): Input events array.

        Returns:
            np.ndarray: Array containing computed position contours and corrected positions.

        """

        # Initialize the result array
        result = np.zeros(len(events), dtype=self.dtype)
        strax.set_nan_defaults(result)
        result["time"] = events["time"]
        result["endtime"] = strax.endtime(events)

        # Reconstruct contours for main and alt S2s in batches
        for type_ in ["s2", "alt_s2"]:
            mask = (
                (events[f"{type_}_index"] != -1)
                & (events[f"{type_}_area"] > self.min_reconstruction_area)
            )

            if not np.any(mask):
                continue

            xy, contours = PeakletPositionsCNF.reconstruct_positions(
                events[f"{type_}_area_per_channel"][mask],
                self.cnf_pred_function,
                self.n_top_pmts,
                self.log_area_scale,
                self.N_chunk_max,
            )
            # Store reconstructed XY positions for comparison
            result[f"{type_}_x_cnf_reconstructed"][mask] = xy[:, 0]
            result[f"{type_}_y_cnf_reconstructed"][mask] = xy[:, 1]

            result[f"{type_}_position_contour_cnf"][mask] = contours
            result[f"{type_}_position_contour_area_cnf"][mask] = (
                PeakletPositionsCNF.polygon_area(
                    result[f"{type_}_position_contour_cnf"][mask]
                )
            )

        # Apply field distortion correction to main S2 contours
        s2_mask = (
            (events["s2_index"] != -1)
            & (events["s2_area"] > self.min_reconstruction_area)
        )

        if self.use_fdc_for_contour:
            for event_i in np.flatnonzero(s2_mask):
                event = events[event_i]
        
                contour = result["s2_position_contour_cnf"][event_i]
                x = event["s2_x_cnf"]
                y = event["s2_y_cnf"]
        
                # Apply full field distortion correction
                contour_plus_xy = np.concatenate(
                    [
                        contour,
                        np.array([[x, y]]),
                    ],
                    axis=0,
                )

                contour_with_z = np.concatenate(
                    [
                        contour_plus_xy,
                        np.repeat(
                            event["z_dv_corr"],
                            self.n_poly + 2,
                        )[:, np.newaxis],
                    ],
                    axis=1,
                )

                delta_r = self.map(contour_with_z)

                scale = (
                    delta_r
                    / np.linalg.norm(contour_with_z[:, :2], axis=1)
                    + 1
                )

                scaled_2d_contour = (
                    contour_with_z[:, :2] * scale[:, np.newaxis]
                )

                result["position_contour_cnf_fdc"][event_i] = (
                    scaled_2d_contour[:-1]
                )
                result["x_cnf_fdc"][event_i] = scaled_2d_contour[-1, 0]
                result["y_cnf_fdc"][event_i] = scaled_2d_contour[-1, 1]

        else:
            scale = (
                events["r_field_distortion_correction"][s2_mask]
                / events["r_naive"][s2_mask]
                + 1
            )
        
            result["position_contour_cnf_fdc"][s2_mask] = (
                result["s2_position_contour_cnf"][s2_mask]
                * scale[:, np.newaxis, np.newaxis]
            )
        
            result["x_cnf_fdc"][s2_mask] = (
                events["s2_x_cnf"][s2_mask] * scale
            )
        
            result["y_cnf_fdc"][s2_mask] = (
                events["s2_y_cnf"][s2_mask] * scale
            )

        return result

@export
class EventPositionUncertainty(strax.Plugin):
    """Plugin to calculate position uncertainties for events using the conditional normalising flow
    model. For information on the model, see note_.

    .. _note: https://xe1t-wiki.lngs.infn.it/doku.php?id=xenon:xenonnt:juehang:flow_posrec_proposal_sr2 # noqa: E501

    This plugin computes uncertainties in radial (r) and angular (theta) positions
    for both main and alternative S2 signals. It uses the position contours
    calculated by a flow-based algorithm to estimate these uncertainties.

    The plugin provides:
    - Naive flow position uncertainties for main and alternative S2 signals
    - Corrected flow position uncertainties accounting for field distortions

    Depends on:
    - 'events': Basic event information
    - 'event_info': Additional event information
    - 'event_position_contour': Position contours for events

    Provides:
    - 'event_position_uncertainty': Calculated position uncertainties

    """

    __version__ = "0.0.2"

    depends_on = ("event_info", "event_positions", "event_position_contour")
    provides = "event_position_uncertainty"

    def infer_dtype(self):
        # Define the data types for the output
        infoline = {
            "s1": "main S1",
            "s2": "main S2",
            "alt_s1": "alternative S1",
            "alt_s2": "alternative S2",
        }
        dtype = []
        # Add fields for position uncertainties
        ptypes = ["s2", "alt_s2"]
        for type_ in ptypes:
            dtype += [
                (
                    (
                        f"Naive flow position uncertainty in r for {infoline[type_]}",
                        f"{type_}_r_position_uncertainty",
                    ),
                    np.float32,
                ),
                (
                    (
                        f"Naive flow position uncertainty in theta for {infoline[type_]}",
                        f"{type_}_theta_position_uncertainty",
                    ),
                    np.float32,
                ),
            ]

        # Add fields for corrected position uncertainties
        dtype += [
            (
                ("Position uncertainty in r (cm)", "r_position_uncertainty"),
                np.float32,
            ),
            (
                ("Position uncertainty in theta (rad)", "theta_position_uncertainty"),
                np.float32,
            ),
        ]
        # Add time fields
        dtype += strax.time_fields
        return dtype

    def compute(self, events):
        # Initialize the result array
        result = np.zeros(len(events), dtype=self.dtype)
        result["time"] = events["time"]
        result["endtime"] = strax.endtime(events)

        # Initialize uncertainty fields with NaN
        for type_ in ["s2", "alt_s2"]:
            result[f"{type_}_r_position_uncertainty"] *= np.nan
            result[f"{type_}_theta_position_uncertainty"] *= np.nan
        result["r_position_uncertainty"] *= np.nan
        result["theta_position_uncertainty"] *= np.nan

        # Calculate uncertainties for main and alternative S2 signals
        for type_ in ["s2", "alt_s2"]:
            # Calculate radial uncertainties
            r_array = np.linalg.norm(events[f"{type_}_position_contour_cnf"], axis=2)
            r_min = np.min(r_array, axis=1)
            r_max = np.max(r_array, axis=1)

            # Calculate angular uncertainties
            theta_array = np.arctan2(
                events[f"{type_}_position_contour_cnf"][..., 1],
                events[f"{type_}_position_contour_cnf"][..., 0],
            )

            avg_theta = np.arctan2(events[f"{type_}_y_cnf"], events[f"{type_}_x_cnf"])

            theta_diff = PeakletPositionsCNF.calculate_theta_diff(theta_array, avg_theta)

            # Store uncertainties
            result[f"{type_}_r_position_uncertainty"] = (r_max - r_min) / 2
            result[f"{type_}_theta_position_uncertainty"] = np.abs(theta_diff) / 2

        # Apply field distortion correction to uncertainties
        scale = events["r_field_distortion_correction"] / events["r_naive"] + 1
        result["r_position_uncertainty"] = result["s2_r_position_uncertainty"] * scale
        result["theta_position_uncertainty"] = result["s2_theta_position_uncertainty"] * scale

        return result
