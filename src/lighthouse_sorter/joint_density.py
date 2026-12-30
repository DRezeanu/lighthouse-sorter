import numpy as np
from scipy.ndimage import (
    gaussian_filter,
    maximum_filter,
    label,
)
from lighthouse_sorter.records import LighthouseUnit

def run_2d_lighthouse(
    units: list[LighthouseUnit],
    noise_by_electrode: dict[int, float],
    neighbor_amplitudes: dict[int, dict[int, np.ndarray]],
    *,
    smoothing_bandwidth: float,
    min_relative_peak_height: float,
    split_min_fraction: float,
    split_min_spikes: int,
    saddle_ratio_cutoff: float,
    low_percentile: float = 0.1,
    high_percentile: float = 99.9,
    sigma_pad: float = 3.0,
    bin_width: float = 0.25,
    window_size: int = 7,
    saddle_iterations: int = 10,
) -> list[LighthouseUnit]:
    """Split each candidate at most once using its best qualifying neighbor.

    Primary amplitudes are in signal units. Neighbor amplitudes are already
    normalized by each neighbor's noise. Choose the lowest saddle ratio
    strictly below the cutoff, keeping the first neighbor in ID order on ties.
    Return unchanged candidates or two children with new IDs and the original
    primary electrode and amplitudes.
    """

    if not units:
        return []

    output_units = []
    max_id = max(u.unit_id for u in units)

    for unit in units:
        primary_noise = noise_by_electrode[unit.electrode_id]
        primary_amplitude = unit.spike_amplitudes / primary_noise
        neighbors = neighbor_amplitudes.get(unit.unit_id, {})

        best_ratio = saddle_ratio_cutoff
        best_mask = None
        for neighbor in sorted(neighbors):
            points = np.column_stack(
                (
                    primary_amplitude,
                    neighbors[neighbor]
                )
            )

            density, edges = _get_joint_density(
                points=points,
                low_percentile=low_percentile,
                high_percentile=high_percentile,
                sigma_pad=sigma_pad,
                bin_width=bin_width,
                smoothing_bandwidth=smoothing_bandwidth,
            )

            peaks, heights = _get_local_maxima(
                density=density,
                window_size=window_size,
                min_relative_peak_height=min_relative_peak_height,
            )

            proposed_split = _evaluate_split(
                points=points,
                density=density,
                bin_edges=edges,
                peaks=peaks,
                heights=heights,
                split_min_fraction=split_min_fraction,
                split_min_spikes=split_min_spikes,
                saddle_iterations=saddle_iterations,
            )

            if proposed_split is None:
                continue

            ratio, mask = proposed_split
            if ratio < best_ratio:
                best_ratio = ratio
                best_mask = mask

        if best_mask is None:
            output_units.append(unit)
            continue

        primary = LighthouseUnit(
            unit_id = max_id+1,
            electrode_id=unit.electrode_id,
            spike_times=unit.spike_times[best_mask],
            spike_amplitudes=unit.spike_amplitudes[best_mask],
        )
        split = LighthouseUnit(
            unit_id=max_id+2,
            electrode_id=unit.electrode_id,
            spike_times=unit.spike_times[~best_mask],
            spike_amplitudes=unit.spike_amplitudes[~best_mask],
        )

        max_id += 2

        output_units.append(primary)
        output_units.append(split)


    return output_units


def _evaluate_split(
    points: np.ndarray,
    density: np.ndarray,
    bin_edges: list[np.ndarray],
    peaks: np.ndarray,
    heights: np.ndarray,
    split_min_fraction: float,
    split_min_spikes: int,
    saddle_iterations: int,
) -> tuple[float, np.ndarray] | None:
    """Return the saddle ratio and a mask for spikes closer to the taller peak.

    Use bin centers in noise units. Return None if fewer than two peaks qualify
    or either proposed child falls below the spike count or fraction minimum.
    """

    if peaks.shape[0] < 2:
        return None

    sort_by_height = np.argsort(heights)
    second_tallest, tallest = tuple(peaks[sort_by_height[-2:]])

    primary_tallest, neighbor_tallest = tallest
    primary_second, neighbor_second = second_tallest

    tallest_center = np.array([
        np.mean(bin_edges[0][primary_tallest:primary_tallest+2]),
        np.mean(bin_edges[1][neighbor_tallest:neighbor_tallest+2])
    ])

    second_center = np.array([
        np.mean(bin_edges[0][primary_second:primary_second+2]),
        np.mean(bin_edges[1][neighbor_second:neighbor_second+2])
    ])

    direction = tallest_center - second_center
    midpoint = (tallest_center + second_center)/2
    relative_points = points - midpoint

    tallest_mask = (relative_points @ direction) > 0

    total_spikes = len(tallest_mask)
    c1_spikes = np.count_nonzero(tallest_mask)
    c2_spikes = np.count_nonzero(~tallest_mask)

    if (
        min(c1_spikes, c2_spikes)
        < max(split_min_spikes, total_spikes*split_min_fraction)
    ):
        return None

    saddle_ratio = _get_saddle_ratio(
        density=density,
        tallest=tallest,
        second_tallest=second_tallest,
        iterations=saddle_iterations,
    )

    return saddle_ratio, tallest_mask

def _get_saddle_ratio(
    density: np.ndarray,
    tallest: np.ndarray,
    second_tallest: np.ndarray,
    iterations: int,
) -> float:
    """Bound the saddle height relative to the lower peak by bisection.

    Return the upper bound after testing eight-connected regions at each level.
    """

    tallest_idx = tuple(tallest)
    second_idx = tuple(second_tallest)
    smaller_height = density[second_idx]

    lower_bound = 0
    upper_bound = 1
    labels = np.empty(density.shape, dtype=np.int32)
    structure = np.ones((3,3))
    for _ in range(iterations):
        midpoint = (lower_bound + upper_bound) / 2
        threshold = smaller_height*midpoint
        mask = density >= threshold
        label(mask, structure=structure, output=labels)

        if labels[tallest_idx] != labels[second_idx]:
            upper_bound = midpoint
        else:
            lower_bound = midpoint

    return upper_bound


def _get_local_maxima(
    density: np.ndarray,
    window_size: int,
    min_relative_peak_height: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return bin indices and heights of local maxima above the relative floor."""
    absolute_max = np.max(density)
    minimum_value = absolute_max * min_relative_peak_height

    local_maxima = maximum_filter(density, size=window_size)
    peak_max = local_maxima == density
    min_mask = density > minimum_value
    peak_mask = peak_max & min_mask

    peaks = np.argwhere(peak_mask)
    heights = density[peaks[:,0], peaks[:,1]]

    return peaks, heights


def _get_joint_density(
    points: np.ndarray,
    low_percentile: float,
    high_percentile: float,
    sigma_pad: float,
    bin_width: float,
    smoothing_bandwidth: float,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Return a Gaussian-smoothed histogram and the bin edges for each axis.

    Each row of points holds the primary and neighbor amplitudes for one
    spike, in that order. Both columns are in electrode noise units.
    """
    # Define the histogram grid
    low, high = np.percentile(
        points,
        [low_percentile, high_percentile],
        axis=0,
    )

    lower_bounds, upper_bounds = (
        low - sigma_pad,
        high + sigma_pad
    )


    primary_edges, neighbor_edges = (
        np.arange(lower_bounds[0], upper_bounds[0], bin_width),
        np.arange(lower_bounds[1], upper_bounds[1], bin_width),
    )

    histogram, edges = np.histogramdd(
        points, bins=[primary_edges, neighbor_edges],
    )

    # Note the sigma here. In order to scale the smoothing bandwidth with our
    # step size, we need to give gaussian_filter a sigma value that answers the
    # question: how many bins fit inside our requested smoothing bandwidth.
    density = gaussian_filter(
        input=histogram,
        sigma=smoothing_bandwidth / bin_width,
    )

    return density, list(edges)
