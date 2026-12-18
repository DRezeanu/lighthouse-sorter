from dataclasses import dataclass
import numpy as np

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
