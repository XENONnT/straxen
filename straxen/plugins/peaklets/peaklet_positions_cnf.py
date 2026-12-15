import numpy as np
import numba
import strax
import straxen
from ._peaklet_positions_base import PeakletPositionsBase

export, __all__ = strax.exporter()


@export
class PeakletPositionsCNF(PeakletPositionsBase):
    """Conditional Normalizing Flow for position reconstruction.

    This plugin reconstructs the position of peaklets using a conditional normalizing flow model.
    It provides x and y coordinates of the reconstructed position, the area of the uncertainty contour,
    and uncertainty estimates in r and theta. The full uncertainty contours are computed internally but are not stored.
    For information on the model, see note_.

    .. _note: https://xe1t-wiki.lngs.infn.it/doku.php?id=xenon:xenonnt:juehang:flow_posrec_proposal_sr2  # noqa: E501

    Configuration options:
    - min_reconstruction_area: Minimum area (PE) required for reconstruction
    - n_poly: Size of the uncertainty contour
    - sig: Confidence level of the contour
    - log_area_scale: Scaling parameter for log area
    - n_top_pmts: Number of top PMTs
    - cnf_pred_function: Path to the compiled JAX function for predictions

    """

    __version__ = "0.1.0"
    child_plugin = True
    algorithm = "cnf"
    provides = "peaklet_positions_cnf"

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

    @staticmethod
    def calculate_theta_diff(theta_array, avg_theta):
        """Calculate the difference between maximum and minimum angles from an array of angles by
        normalizing the angular difference into the range [0, 2π).

        Parameters:
            theta_array : np.ndarray
            A 2D numpy array where each row represents a set of angles in radians.
            avg_theta : np.ndarray
            A 1D numpy array representing the average angle in radians for each
            row in `theta_array`.

        Returns:
            theta_diff : np.ndarray
            A 1D numpy array with the difference between the maximum and minimum angles in radians
            for each row in `theta_array`

        """
        # Correction to handle circular nature of angles
        theta_array_shift = (theta_array - avg_theta[..., np.newaxis] + np.pi) % (2 * np.pi)
        theta_min = np.min(theta_array_shift, axis=1)
        theta_max = np.max(theta_array_shift, axis=1)
        theta_diff = theta_max - theta_min

        return theta_diff

    @staticmethod
    def reconstruct_positions(
        area_per_channel,
        cnf_pred_function,
        n_top_pmts,
        log_area_scale,
        N_chunk_max,
    ):
        # Prepare input data for the flow model
        area_per_channel_top = area_per_channel[:, :n_top_pmts]
        total_top_areas = np.sum(area_per_channel_top, axis=1)

        with np.errstate(divide="ignore", invalid="ignore"):
            flow_data = np.concatenate(
                [
                    area_per_channel_top / total_top_areas[..., np.newaxis],
                    np.log(total_top_areas[..., np.newaxis]) / log_area_scale,
                ],
                axis=1,
            )

        # Get position reconstruction
        return PeakletPositionsCNF.prediction_loop(
            flow_data,
            cnf_pred_function,
            n_top_pmts,
            N_chunk_max,
            )

    def infer_dtype(self):
        """Define the data type for the output.

        Returns:
            dtype: Numpy dtype for the output array

        """
        dtype = [
            (
                (
                    f"Reconstructed {self.algorithm} S2 X position (cm), uncorrected",
                    f"x_{self.algorithm}",
                ),
                np.float32,
            ),
            (
                (
                    f"Reconstructed {self.algorithm} S2 Y position (cm), uncorrected",
                    f"y_{self.algorithm}",
                ),
                np.float32,
            ),
            (
                (
                    "Area in position uncertainty contour (cm^2)",
                    f"position_contour_area_{self.algorithm}",
                ),
                np.float32,
            ),
            (("Position uncertainty in r (cm)", f"r_uncertainty_{self.algorithm}"), np.float32),
            (
                ("Position uncertainty in theta (rad)", f"theta_uncertainty_{self.algorithm}"),
                np.float32,
            ),
        ]
        dtype += strax.time_fields
        return dtype

    @staticmethod
    def vectorized_prediction_chunk(
        flow_condition, cnf_pred_function, n_top_pmts, N_chunk_max
    ):
        """Compute predictions for a chunk of data.

        Args:
            flow_condition: Input data for the flow model

        Returns:
            xy: Predicted x and y coordinates
            contour: Uncertainty contours

        """
        N_entries = flow_condition.shape[0]
        if N_entries > N_chunk_max:
            raise ValueError("Chunk greater than max size")
        else:
            inputs = np.zeros((N_chunk_max, n_top_pmts + 1))
            inputs[:N_entries] = flow_condition
            xy, contour = cnf_pred_function(inputs)
            return xy[:N_entries], contour[:N_entries]

    @staticmethod
    def prediction_loop(
        flow_condition, cnf_pred_function, n_top_pmts, N_chunk_max
    ):
        """Compute predictions for arbitrary-size inputs using a loop.

        Args:
            flow_condition: Input data for the flow model

        Returns:
            xy: Predicted x and y coordinates
            contour: Uncertainty contours

        """
        N_entries = flow_condition.shape[0]
        if N_entries <= N_chunk_max:
            return PeakletPositionsCNF.vectorized_prediction_chunk(
                       flow_condition, cnf_pred_function, n_top_pmts, N_chunk_max
                   )
        N_chunks = N_entries // N_chunk_max

        xy_list = []
        contour_list = []
        for i in range(N_chunks):
            xy, contour = PeakletPositionsCNF.vectorized_prediction_chunk(
                flow_condition[i * N_chunk_max : (i + 1) * N_chunk_max],
                cnf_pred_function,
                n_top_pmts,
                N_chunk_max,
            )
            xy_list.append(xy)
            contour_list.append(contour)

        if N_chunks * N_chunk_max < N_entries:
            xy, contour = PeakletPositionsCNF.vectorized_prediction_chunk(
                flow_condition[(i + 1) * N_chunk_max :],
                cnf_pred_function,
                n_top_pmts,
                N_chunk_max,
            )
            xy_list.append(xy)
            contour_list.append(contour)
        return np.concatenate(xy_list, axis=0), np.concatenate(contour_list, axis=0)

    @staticmethod
    @numba.njit(cache=True, nogil=True)
    def polygon_area(polygon):
        """Calculate and return the area of a polygon.

        The input is a 3D numpy array where the first dimension represents individual polygons, the
        second dimension represents vertices of the polygon, and the third dimension represents x
        and y coordinates of each vertex.

        """
        x = polygon[..., 0]
        y = polygon[..., 1]
        result = np.zeros(polygon.shape[0], dtype=np.float32)
        for i in range(x.shape[-1]):
            result += (x[..., i] * y[..., i - 1]) - (y[..., i] * x[..., i - 1])
        return 0.5 * np.abs(result)

    def compute(self, peaklets):
        """Compute the position reconstruction for the given peaklets.

        Args:
            peaklets: Input peaklet data

        Returns:
            result: Array with reconstructed positions and uncertainties

        """
        # Initialize result array
        result = np.ones(len(peaklets), dtype=self.dtype)
        # Set default values to NaN
        strax.set_nan_defaults(result)
        result["time"], result["endtime"] = peaklets["time"], strax.endtime(peaklets)

        # Keep large peaklets only
        peaklet_mask = peaklets["area"] > self.min_reconstruction_area
        if not np.sum(peaklet_mask):
            # Nothing to do, and .predict crashes on empty arrays
            return result

        # Get position reconstruction
        xy, contours = self.reconstruct_positions(
            peaklets["area_per_channel"][peaklet_mask],
            self.cnf_pred_function,
            self.n_top_pmts,
            self.log_area_scale,
            self.N_chunk_max,
        )

        # Write output to the result array
        result[f"x_{self.algorithm}"][peaklet_mask] = xy[:, 0]
        result[f"y_{self.algorithm}"][peaklet_mask] = xy[:, 1]
        result[f"position_contour_area_{self.algorithm}"][peaklet_mask] = self.polygon_area(
            np.asarray(contours, dtype=np.float32)
        )

        # Calculate uncertainties in r and theta
        r_array = np.linalg.norm(contours, axis=2)
        r_min = np.min(r_array, axis=1)
        r_max = np.max(r_array, axis=1)

        theta_array = np.arctan2(contours[..., 1], contours[..., 0])

        avg_theta = np.arctan2(xy[:, 1], xy[:, 0])

        theta_diff = self.calculate_theta_diff(theta_array, avg_theta)

        result[f"r_uncertainty_{self.algorithm}"][peaklet_mask] = (r_max - r_min) / 2
        result[f"theta_uncertainty_{self.algorithm}"][peaklet_mask] = np.abs(theta_diff) / 2

        return result
