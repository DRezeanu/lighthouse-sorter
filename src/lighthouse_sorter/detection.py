from lighthouse_sorter.records import ElectrodeData
import numpy as np
from scipy.signal import (
    sosfiltfilt,
    butter,
    find_peaks,
)


def highpass_filter(
    raw_data: np.ndarray,
    sample_rate: int,
    high_pass_hz: float = 250,
    order: int = 2,
    subtract_mean: bool = False
) -> np.ndarray:

    sos = butter(
        N=order,
        Wn=high_pass_hz,
        btype='highpass',
        output='sos',
        fs=sample_rate,
    )

    assert isinstance(sos, np.ndarray)
    sos = sos.astype(np.float32)

    data = raw_data.astype(np.float32)

    if subtract_mean:
        data -= np.mean(data, axis=0)

    return sosfiltfilt(sos, data, axis = 0)


def detect_peaks(
    data_array: np.ndarray,
    sample_rate: int,
    electrode_ids: np.ndarray,
    dead_time_ms: float = 1,
    threshold_multiplier: float = 3.0,
) -> list[ElectrodeData]:

    if len(electrode_ids) != data_array.shape[1]:
        raise ValueError(
            'Raw data array contains more electrodes than electrode_ids. '
            f'Expected {len(electrode_ids)} but got {data_array.shape[1]}.'
        )


    dead_time_s = dead_time_ms*1e-3
    dead_time_samples = dead_time_s * sample_rate

    electrode_data = []
    for electrode in range(data_array.shape[1]):
        noise_sigma = np.median(np.abs(data_array[:, electrode])) / 0.6745
        threshold = noise_sigma * threshold_multiplier
            
        spikes, _ = find_peaks(
            x = -data_array[:, electrode],
            height=threshold,
            distance=dead_time_samples,
        )

        amplitudes = np.abs(data_array[spikes, electrode])

        electrode_data.append(
            ElectrodeData(
                electrode_id=electrode_ids[electrode],
                spike_samples=spikes,
                spike_amplitudes=amplitudes,
                noise_sigma=noise_sigma,
            )
        )

    return electrode_data
