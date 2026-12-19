from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import DTypeLike
from psutil import virtual_memory
from tqdm.auto import tqdm

from lighthouse_sorter.recording import MEARecording
from lighthouse_sorter.records import SortParams
from lighthouse_sorter.detection import highpass_filter, detect_peaks
from lighthouse_sorter.cluster import (
    get_electrode_density,
    get_lighthouse_units,
    deduplicate_clusters,
)


def run_lighthouse(
    data_path: str | Path | list[str] | list[Path],
    chunk_name: str,
    dataset_names: list[str],
    raw_data_type: Literal['Litke', 'Binary'],
    channels: list[int] | None = None,
    *,
    params: SortParams | None = None,
    sample_rate: int | None = None,
    n_channels: int | None = None,
    electrode_coordinates: np.ndarray | None = None,
    segment_starts: tuple[int, ...] = (0,),
    dtype: DTypeLike = np.int16,
    memory_fraction: float = 0.5,
    show_progress: bool = True,
) -> None:
    """Sort a recording using one set of parameters across all electrode chunks.

    Pass one dataset name per recording segment. Channels are zero-based.
    Binary input also requires sample_rate (Hz), n_channels and electrode_coordinates.

    Pass show_progress=False to hide the electrode processing progress bar.

    Omit params or pass None for the defaults defined by SortParams. To customize
    detection or reuse the sorting settings from an earlier run::

        from lighthouse_sorter import SortParams, run_lighthouse

        params = SortParams(threshold_multiplier=4.0)
        run_lighthouse(data_path, chunk_name, dataset_names, "Litke", params=params)

        saved = SortParams.from_json("params.json")
        run_lighthouse(data_path, chunk_name, dataset_names, "Litke", params=saved)
    """

    if params is None:
        params = SortParams()

    recording = _load_mea_recording(
        data_path=data_path,
        raw_data_type=raw_data_type,
        sample_rate=sample_rate,
        n_channels=n_channels,
        electrode_coordinates=electrode_coordinates,
        segment_starts=segment_starts,
        dtype=dtype,
    )

    if channels is None:
        channels = list(range(recording.n_electrodes))

    if not channels:
        raise ValueError(
            'The channels argument cannot be an empty list.'
        )

    if len(dataset_names) != len(recording.segment_starts):
        raise ValueError(
            'Number of dataset names must match the number of segment starts. '
            f'Got {len(dataset_names)} dataset names and {len(recording.segment_starts)} '
            'segment starts.'
        )

    channels_per_chunk = _get_channels_per_chunk(
        n_samples=recording.n_samples,
        n_channels=len(channels),
        memory_fraction=memory_fraction,
    )

    electrode_data = []
    with tqdm(
        total=len(channels),
        unit="electrode",
        disable=not show_progress,
    ) as progress:
        for start in range(0, len(channels), channels_per_chunk):
            chunk_channels = channels[start:start+channels_per_chunk]
            progress.set_description("Reading data")
            raw_data = recording.get_data(
                channels=chunk_channels,
            )

            progress.set_description("Filtering")
            filtered = highpass_filter(
                raw_data,
                sample_rate=recording.sample_rate,
                high_pass_hz=params.high_pass_hz,
                order=params.filter_order,
                subtract_mean=params.subtract_mean,
            )

            progress.set_description("Detecting peaks")
            e_data = detect_peaks(
                data_array=filtered,
                electrode_ids=recording.electrode_ids[chunk_channels],
                sample_rate=recording.sample_rate,
                dead_time_ms=params.dead_time_ms,
                threshold_multiplier=params.threshold_multiplier,
            )

            progress.set_description("Estimating densities")
            get_electrode_density(
                electrode_data=e_data,
                kde_grid_pts=params.kde_grid_pts,
            )

            electrode_data += e_data

            del raw_data, filtered
            progress.update(len(chunk_channels))

    units = get_lighthouse_units(
        electrode_data=electrode_data,
        valley_ratio_cutoff=params.valley_ratio_cutoff,
    )

    deduplicate_clusters(
        detected_units=units,
        sample_rate=recording.sample_rate,
        jitter_ms=params.jitter_ms,
        lag_ms=params.lag_ms,
        duplicate_cutoff=params.duplicate_cutoff,
    )

    final_units = [unit for unit in units if unit.duplicate_of is None]


def _get_channels_per_chunk(
    n_samples: int,
    n_channels: int,
    memory_fraction: float,
) -> int:

    if not 0 < memory_fraction <= 1:
        raise ValueError(
            f'memory_fraction must be between 0 and 1, got {memory_fraction}.'
        )

    working_memory_multiplier = 8

    bytes_per_electrode = (
        n_samples
        * np.dtype(np.float32).itemsize
        * working_memory_multiplier
    )

    available_ram = virtual_memory().available * memory_fraction
    max_channels = int(available_ram // bytes_per_electrode)

    if max_channels == 0:
        raise MemoryError(
            f"Estimated memory per electrode is {bytes_per_electrode / 2**30:.2f} GiB, "
            f"but the memory budget is {available_ram / 2**30:.2f} GiB. "
            f"Current memory_fraction is {memory_fraction}."
        )

    return min(max_channels, n_channels)


def _load_mea_recording(
    data_path: str | Path | list[str] | list[Path],
    raw_data_type: Literal['Litke', 'Binary'],
    sample_rate: int | None,
    n_channels: int | None,
    electrode_coordinates: np.ndarray | None,
    segment_starts: tuple[int, ...],
    dtype: DTypeLike, 
) -> MEARecording:

    if raw_data_type == 'Litke':
        recording = MEARecording.from_litke(data_path)
    else:
        if isinstance(data_path, list):
            raise ValueError(
                'Binary data type expects data_path to be a single filepath, '
                f'not a list. Got: {data_path}'
            )

        for param in [sample_rate, n_channels, electrode_coordinates]:
            if param is None:
                raise ValueError(
                    'Binary data type requires that you provide sample_rate, n_channels, and '
                    f'electrode_coordinates. {param} is None.'
                )

        assert sample_rate is not None
        assert n_channels is not None
        assert electrode_coordinates is not None

        recording = MEARecording.from_binary(
            data_path,
            sample_rate=sample_rate,
            n_channels=n_channels,
            electrode_coordinates=electrode_coordinates,
            segment_starts=segment_starts,
            dtype=dtype,
        )

    return recording

