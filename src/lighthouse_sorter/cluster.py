from lighthouse_sorter.records import (
    ElectrodeData,
    AmplitudeDensity,
    LighthouseUnit,
)
from itertools import combinations
import numpy as np
from scipy.stats import gaussian_kde
from scipy.signal import find_peaks


def get_electrode_density(
    electrode_data: list[ElectrodeData],
    kde_grid_pts: int = 1000,
    method: str = 'silverman',
) -> None:

    for electrode_peak_data in electrode_data:
        amplitudes = electrode_peak_data.spike_amplitudes

        kde = gaussian_kde(amplitudes, bw_method=method)
        grid = np.linspace(np.min(amplitudes), np.max(amplitudes), kde_grid_pts)
        density = kde(grid)

        valley_samples, _ = find_peaks(-density)
        valley_amplitudes = grid[valley_samples]
        valley_labels = np.digitize(amplitudes, valley_amplitudes)
        valley_ratios = _compute_valley_ratios(valley_samples, density)

        electrode_peak_data.amplitude_density = AmplitudeDensity(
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


def sparse_xcorr_dedup(
    detected_units: list[LighthouseUnit],
    sample_rate: int,
    window_ms: float = 0.4,
    lag_ms: float = 2,
    duplicate_cutoff = 0.2,
) -> list[LighthouseUnit]:

    window_samples = int(window_ms * 1e-3 * sample_rate)
    lag_samples = int(lag_ms * 1e-3 * sample_rate)

    excluded = []
    for u1, u2 in combinations(detected_units, 2):
        spikes_1 = u1.spike_times
        spikes_2 = u2.spike_times

        mean_amp_1 = np.mean(u1.spike_amplitudes)
        mean_amp_2 = np.mean(u2.spike_amplitudes)

        if len(spikes_1) > len(spikes_2):
            shorter = spikes_2
            longer = spikes_1
        else:
            shorter = spikes_1
            longer = spikes_2


        lower_edge = shorter - (lag_samples + window_samples)
        upper_edge = shorter + (lag_samples + window_samples)

        lower_indices = np.searchsorted(longer, lower_edge, side='left')
        upper_indices = np.searchsorted(longer, upper_edge, side='right')


        diffs = []
        # Define diffs REALATIVE to target spike. A single partner will append
        # a single lag value, multiple partners will append multiple lag values
        for spike, upper, lower in zip(shorter, upper_indices, lower_indices):
            diffs.append(longer[lower:upper]-spike)

        # Concatenate all partner lags together into a single array that is
        # n_partners long
        diffs = np.concatenate(diffs)

        # Maximum possible relative diff
        max_diff = lag_samples+window_samples

        # Use bincount instead of np.histogram ... if using histogram define
        # bin edges as np.arange(-max_diff-0.5, max_diff+1.5) so every value
        # sits in the middle of a bin.

        # index 0 = -max_diff lag | index max_diff = zero lag | index -1 = 2*max_diff
        histogram = np.bincount(
            diffs + max_diff,
            minlength=2 * max_diff + 1
        )

        # Do hisogram sliding sum using convolution with an array of ones...
        # What array length of ones and conv mode will give me 2*lag_samples+1 outputs?
        sliding_sum = np.convolve(
            histogram,
            np.ones((2* window_samples +1,)),
            mode='valid'
        )

        max_corr = np.max(sliding_sum) / len(shorter)

        if max_corr > duplicate_cutoff:
            if mean_amp_1 > mean_amp_2:
                excluded.append(u2)
            else:
                excluded.append(u1)

    return excluded


def searchsorted_dedup(
    detected_units: list[LighthouseUnit],
    sample_rate: int,
    window_ms: float = 0.4,
    lag_ms: float = 2,
    duplicate_cutoff: float = 0.2,
) -> list[LighthouseUnit]:

    window_samples = int(window_ms * 1e-3 * sample_rate)
    lag_samples = int(lag_ms * 1e-3 * sample_rate)

    excluded = []
    for u1, u2 in combinations(detected_units, 2):

        spikes_1 = u1.spike_times
        spikes_2 = u2.spike_times
        mean_amp_1 = np.mean(u1.spike_amplitudes)
        mean_amp_2 = np.mean(u2.spike_amplitudes)

        if len(spikes_1) > len(spikes_2):
            shorter = spikes_2
            longer = spikes_1
        else:
            shorter = spikes_1
            longer = spikes_2

        matches = []
        for lag in np.arange(-lag_samples, lag_samples+1):
            match_percentage = _coincidence_fraction(
                shorter_train=shorter,
                longer_train=longer,
                window_samples=window_samples,
                lag_samples=int(lag),
            )
            matches.append(match_percentage)

        if np.max(matches) > duplicate_cutoff:
            if mean_amp_1 > mean_amp_2:
                excluded.append(u2)
            else:
                excluded.append(u1)

    return excluded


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

    match_percentage = np.mean(counts > 0)

    return match_percentage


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
