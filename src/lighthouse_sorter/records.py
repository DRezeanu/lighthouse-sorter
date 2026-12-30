import json
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

import numpy as np


@dataclass(slots=True, frozen=True)
class SortParams:
    """Reusable sorting settings, independent of the recording and output paths.

    Frequencies are in Hz and times are in ms. Jitter is the half-width of
    the coincidence window around each candidate lag.
    valley_prominence is the minimum valley prominence as a fraction of the
    maximum KDE density on each electrode. Set it to zero to keep all valleys.
    Duplicate trains must each exceed duplicate_cutoff at the same lag.

    smoothing_bandwidth is the Gaussian standard deviation in electrode noise
    units. A joint density peak must exceed min_relative_peak_height times
    the tallest peak's height. Each child must contain at least split_min_spikes
    spikes and at least split_min_fraction of the parent's spikes. The saddle
    height divided by the lower peak's height must be below saddle_ratio_cutoff.
    """

    # detection.py
    high_pass_hz: float = 250.0
    filter_order: int = 2
    subtract_mean: bool = False
    dead_time_ms: float = 1.0
    threshold_multiplier: float = 3.0

    # cluster.py
    kde_grid_pts: int = 1000
    valley_ratio_cutoff: float = 0.25
    jitter_ms: float = 0.4
    lag_ms: float = 2.0
    duplicate_cutoff: float = 0.8
    valley_prominence: float = 0.002

    # joint_density.py
    smoothing_bandwidth: float = 0.65
    min_relative_peak_height: float = 0.05
    split_min_fraction: float = 0.10
    split_min_spikes: int = 100
    saddle_ratio_cutoff: float = 0.50

    def __post_init__(self) -> None:
        if not 0 <= self.valley_prominence <= 1:
            raise ValueError("valley_prominence must be between 0 and 1.")
        if self.jitter_ms >= self.dead_time_ms / 2:
            raise ValueError("jitter_ms must be less than half of dead_time_ms.")
        if not np.isfinite(self.smoothing_bandwidth) or self.smoothing_bandwidth <= 0:
            raise ValueError("smoothing_bandwidth must be finite and positive.")
        if not 0 <= self.min_relative_peak_height <= 1:
            raise ValueError("min_relative_peak_height must be between 0 and 1.")
        if not 0 <= self.split_min_fraction <= 0.5:
            raise ValueError("split_min_fraction must be between 0 and 0.5.")
        if (
            isinstance(self.split_min_spikes, bool)
            or not isinstance(self.split_min_spikes, Integral)
            or self.split_min_spikes < 1
        ):
            raise ValueError("split_min_spikes must be a positive integer.")
        if not 0 <= self.saddle_ratio_cutoff <= 1:
            raise ValueError("saddle_ratio_cutoff must be between 0 and 1.")

    @classmethod
    def from_json(cls, path: str | Path) -> "SortParams":
        """Load the sorting section of a run record, ignoring recording metadata."""
        with open(path, "r", encoding="utf-8") as file:
            record = json.load(file)
        return cls(**record["sorting"])

@dataclass(slots=True, frozen=True)
class SpikeData:
    spike_times: np.ndarray
    spike_clusters: np.ndarray
    spike_amplitudes: np.ndarray

    def for_segment(self, start: int, stop: int) -> "SpikeData":
        start_idx = np.searchsorted(self.spike_times, start)
        stop_idx = np.searchsorted(self.spike_times, stop)

        return SpikeData(
            spike_times=self.spike_times[start_idx:stop_idx] - start,
            spike_clusters=self.spike_clusters[start_idx:stop_idx],
            spike_amplitudes=self.spike_amplitudes[start_idx:stop_idx],
        )

@dataclass
class AmplitudeDensity:
    kde_grid: np.ndarray
    kde_density: np.ndarray
    valley_samples: np.ndarray
    valley_amplitudes: np.ndarray
    valley_labels: np.ndarray
    valley_ratios: np.ndarray

@dataclass
class ElectrodeData:
    electrode_id: int
    spike_samples: np.ndarray
    spike_amplitudes: np.ndarray
    noise_sigma: float
    amplitude_density: AmplitudeDensity | None = None


@dataclass
class LighthouseUnit:
    unit_id: int
    electrode_id: int
    spike_times: np.ndarray
    spike_amplitudes: np.ndarray
    duplicate_of: int | None = None
