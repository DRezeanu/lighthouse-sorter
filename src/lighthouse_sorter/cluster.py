from itertools import combinations
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
from scipy.stats import gaussian_kde
from scipy.signal import find_peaks

from lighthouse_sorter.records import (
    ElectrodeData,
    AmplitudeDensity,
    LighthouseUnit,
)


def get_electrode_density(
    electrode_data: list[ElectrodeData],
    kde_grid_pts: int = 1000,
    method: str = 'silverman',
    valley_prominence: float = 0.002,
    max_threads: int = 1,
) -> None:

    estimate = partial(
        estimate_one,
        method=method,
        kde_grid_pts=kde_grid_pts,
        valley_prominence=valley_prominence,
    )

    if max_threads == 1:
        for electrode_peak_data in electrode_data:
            estimate(electrode_peak_data)
    else:
        with ThreadPoolExecutor(max_workers=max_threads) as executor:
            for _ in executor.map(estimate, electrode_data):
                pass


def estimate_one(
    electrode_data: ElectrodeData,
    method: str,
    kde_grid_pts: int,
    valley_prominence: float,
) -> None:
    amplitudes = electrode_data.spike_amplitudes
    if amplitudes.size < 2 or np.ptp(amplitudes) == 0:
        electrode_data.amplitude_density = None
        return

    kde = gaussian_kde(amplitudes, bw_method=method)
    grid = np.linspace(np.min(amplitudes), np.max(amplitudes), kde_grid_pts)
    density = kde(grid)

    # Scale the threshold to preserve the original KDE for diagnostics.
    valley_samples, _ = find_peaks(
        -density, prominence=valley_prominence * density.max()
    )
    valley_amplitudes = grid[valley_samples]
    valley_labels = np.digitize(amplitudes, valley_amplitudes)
    valley_ratios = _compute_valley_ratios(valley_samples, density)

    electrode_data.amplitude_density = AmplitudeDensity(
            kde_grid=grid,
            kde_density=density,
            valley_samples=valley_samples,
            valley_amplitudes=valley_amplitudes,
            valley_labels=valley_labels,
            valley_ratios=valley_ratios,
        )


def get_lighthouse_units(
    electrode_data: list[ElectrodeData],
    valley_ratio_cutoff: float = 0.25,
) -> list[LighthouseUnit]:

    current_id = 0
    units = []
    for electrode in electrode_data:
        if electrode.amplitude_density is None:
            continue

        spikes = electrode.spike_samples
        amplitudes = electrode.spike_amplitudes
        valley_ratios = electrode.amplitude_density.valley_ratios
        n_valleys = len(valley_ratios)
        labels = electrode.amplitude_density.valley_labels

        for mode_idx in range(1, n_valleys+1):
            if valley_ratios[mode_idx-1] >= valley_ratio_cutoff:
                continue

            if mode_idx < len(valley_ratios) and valley_ratios[mode_idx] >= valley_ratio_cutoff:
                continue

            spike_times = spikes[labels == mode_idx]
            spike_amplitudes = amplitudes[labels == mode_idx]
            units.append(
                LighthouseUnit(
                    unit_id = current_id,
                    electrode_id = electrode.electrode_id,
                    spike_times = spike_times,
                    spike_amplitudes = spike_amplitudes,
                )
            )
            current_id += 1

    return units


def deduplicate_clusters(
    detected_units: list[LighthouseUnit],
    sample_rate: int,
    jitter_ms: float = 0.4,
    lag_ms: float = 2,
    duplicate_cutoff: float = 0.8,
) -> None:
    """Mark duplicates in place by filling in the 'duplicate_of' field in LighthouseUnit

    Search lags from -lag_ms to +lag_ms with jitter_ms on either side.
    Jitter must be less than half the detection dead time. At the same lag,
    the matched fraction must exceed duplicate_cutoff in both trains. Each duplicate
    points to its largest-amplitude direct match, which may itself be excluded.
    """
    jitter_samples = int(jitter_ms * 1e-3 * sample_rate)
    lag_samples = int(lag_ms * 1e-3 * sample_rate)

    mean_amplitudes = {}
    for unit in detected_units:
        unit.duplicate_of = None
        mean_amplitudes[unit.unit_id] = np.mean(unit.spike_amplitudes)

    for first, second in combinations(detected_units, 2):
        shorter, longer = first.spike_times, second.spike_times
        if len(shorter) > len(longer):
            shorter, longer = longer, shorter

        lower_edge = shorter - (lag_samples + jitter_samples)
        upper_edge = shorter + (lag_samples + jitter_samples)

        lower_indices = np.searchsorted(longer, lower_edge, side='left')
        upper_indices = np.searchsorted(longer, upper_edge, side='right')

        # Number of partners is upper - lower indices from search sorted (makes sense)
        n_partners = upper_indices - lower_indices

        # Cumsum gives you where each partner 'group' ends. If 0 partners, no group.
        group_ends = np.cumsum(n_partners)

        # subtract off n_partners from each individual end and you get where each
        # partner group starts
        group_starts = group_ends - n_partners

        # repeat the starts by n_partners, so you assign every element the index of the
        # starting position of its group
        repeated_starts = np.repeat(group_starts, n_partners)

        # repeat lower indices to get the starting position of each partner within
        # the longer array... if two partners start at index 3, you need two copies of
        # 3, etc.
        repeated_lower = np.repeat(lower_indices, n_partners)

        # Create a range that gives the absolute position of each partner (basic range
        # from 0 to total number of partners
        absolute_position = np.arange(np.sum(n_partners))

        # subtract the repeated starts array from absolute positions to get a
        # within-group count (i.e. first index of a group = 0, second is 1,
        # third is 2, etc... resets for each group), then add that within-group counter
        # to each value. This means the first partner of a group stays unchanged,
        # the second partner has one added, the third has 2, etc.
        partner_indices = repeated_lower + (absolute_position - repeated_starts)

        # Subtract reference spike times from partner spike times to get relative offsets
        diffs = longer[partner_indices] - np.repeat(shorter, n_partners)

        # Maximum possible relative diff
        max_diff = lag_samples + jitter_samples

        # Use bincount instead of np.histogram ... if using histogram define
        # bin edges as np.arange(-max_diff-0.5, max_diff+1.5) so every value
        # sits in the middle of a bin.

        # index 0 = -max_diff lag | index max_diff = zero lag | index -1 = 2*max_diff
        histogram = np.bincount(
            diffs + max_diff,
            minlength=2 * max_diff + 1
        )

        # One full jitter window per candidate lag, including both endpoints.
        sliding_sum = np.convolve(
            histogram,
            np.ones(2 * jitter_samples + 1),
            mode='valid'
        )

        # The longer train has the smaller of the two matched fractions.
        max_corr = np.max(sliding_sum) / len(longer)
        if max_corr > duplicate_cutoff:
            if mean_amplitudes[first.unit_id] > mean_amplitudes[second.unit_id]:
                winner, duplicate = first, second
            else:
                winner, duplicate = second, first

            previous = duplicate.duplicate_of
            if previous is None or (
                mean_amplitudes[winner.unit_id] > mean_amplitudes[previous]
            ):
                duplicate.duplicate_of = winner.unit_id


def _coincidence_fraction(
    shorter_train: np.ndarray,
    longer_train: np.ndarray,
    window_samples: int,
    lag_samples: int,
):

    lower_edge = shorter_train + (lag_samples-window_samples)
    upper_edge = shorter_train + (lag_samples+window_samples) 

    lower_indices = np.searchsorted(longer_train, lower_edge, side = 'left')
    upper_indices = np.searchsorted(longer_train, upper_edge, side = 'right')

    counts = upper_indices - lower_indices

    return np.count_nonzero(counts > 0) / len(longer_train)


def _compute_valley_ratios(
    valleys: np.ndarray,
    density: np.ndarray,
) -> np.ndarray:

    boundary = 0
    n_valleys = len(valleys)
    valley_ratios = []
    for i, v in enumerate(valleys):
        left_peak =  np.max(density[boundary:v])
        if i < n_valleys-1:
            right_peak = np.max(density[v:valleys[i+1]])
        else:
            right_peak = np.max(density[v:])

        dip_ratio = density[v] / min(left_peak, right_peak)

        valley_ratios.append(float(dip_ratio))
        boundary = v

    return np.array(valley_ratios)

