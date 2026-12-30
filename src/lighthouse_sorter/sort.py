import csv
from collections import defaultdict
from itertools import pairwise
from pathlib import Path
from shutil import disk_usage
from tempfile import TemporaryDirectory
from typing import Literal

import numpy as np
from litkeio import export_raw, LitkeReader
from litkeio.export import OUTPUT_DTYPE
from litkeio.unpack import validate_and_sort_channels
from numpy.typing import DTypeLike
from psutil import cpu_count, virtual_memory
from tqdm.auto import tqdm

from lighthouse_sorter.recording import MEARecording
from lighthouse_sorter.records import (
    SortParams,
    LighthouseUnit,
    ElectrodeData,
)
from lighthouse_sorter.detection import highpass_filter, detect_peaks
from lighthouse_sorter.export import (
    export_data,
    prepare_export,
    write_chunk_manifest,
    write_params,
)
from lighthouse_sorter.cluster import (
    get_electrode_density,
    get_lighthouse_units,
    deduplicate_clusters,
)
from lighthouse_sorter.joint_density import run_2d_lighthouse


def run_lighthouse(
    data_path: str | Path | list[str] | list[Path],
    chunk_name: str,
    dataset_names: list[str],
    raw_data_type: Literal['Litke', 'Binary'],
    out_path: str | Path,
    channels: list[int] | None = None,
    *,
    overwrite: bool = False,
    params: SortParams | None = None,
    sample_rate: int | None = None,
    n_channels: int | None = None,
    electrode_coordinates: np.ndarray | None = None,
    segment_starts: tuple[int, ...] = (0,),
    dtype: DTypeLike = np.int16,
    memory_fraction: float = 0.5,
    cache_dir: str | Path | None = None,
    max_threads: int | None = None,
    show_progress: bool = True,
) -> None:
    """Sort a recording using one set of parameters across all electrode chunks.

    Pass one dataset name per recording segment. The zero-based channels list
    limits 1D candidate detection. A second filtering pass reads first-ring
    neighbors, including channels outside the selection. Joint amplitude
    densities can split each candidate once before duplicate removal.

    Binary input requires sample_rate (Hz), n_channels and electrode_coordinates
    of shape (n_channels, 2) in file order, even for a subset. Neighbor selection
    assumes regular spacing. Litke input uses the array ID for geometry.

    Write results under out_path/<chunk or dataset name>/lighthouse/.
    Only the chunk gets params.json. Litke runs share out_path/<chunk_name>.csv
    across sorters. A conflicting CSV raises ValueError even with overwrite=True.
    Nonempty folders require overwrite=True. If no units survive, warn and
    leave all output folders untouched.

    For long Litke recordings, pass an existing cache_dir to unpack the selected
    electrodes and their immediate neighbors once into a temporary file (two
    bytes per sample per cached electrode).
    The default reads directly. Binary input ignores cache_dir.

    max_threads limits concurrent electrode KDEs. None uses the physical core
    count (or one if unknown). Pass 1 for serial estimation. This setting
    leaves BLAS threading unchanged.
    Pass show_progress=False to hide both cache and electrode progress bars.

    Omit params or pass None for the defaults defined by SortParams. To customize
    detection or reuse the sorting settings from an earlier run::

        from pathlib import Path
        from lighthouse_sorter import SortParams, run_lighthouse

        params = SortParams(threshold_multiplier=4.0)
        run_lighthouse(data_path, chunk_name, dataset_names, "Litke", out_path,
                       params=params)

        record = Path(out_path) / chunk_name / "lighthouse" / "params.json"
        saved = SortParams.from_json(record)
        run_lighthouse(data_path, chunk_name, dataset_names, "Litke",
                       Path(out_path) / "rerun", params=saved)
    """

    if params is None:
        params = SortParams()

    if max_threads is None:
        max_threads = cpu_count(logical=False) or 1
    if max_threads < 1:
        raise ValueError("max_threads must be at least 1.")

    recording = _load_mea_recording(
        data_path=data_path,
        raw_data_type=raw_data_type,
        sample_rate=sample_rate,
        n_channels=n_channels,
        electrode_coordinates=electrode_coordinates,
        segment_starts=segment_starts,
        dtype=dtype,
    )

    requested_channels = channels
    if channels is None:
        channels = list(range(recording.n_electrodes))
    else:
        # Match the sorted, unique columns returned by both Litke read paths.
        channels = validate_and_sort_channels(channels)

    if not channels:
        raise ValueError(
            'The channels argument cannot be an empty list.'
        )

    if channels[0] < 0:
        raise ValueError("Channel indices must be nonnegative.")

    if len(dataset_names) != len(recording.segment_starts):
        raise ValueError(
            'Number of dataset names must match the number of segment starts. '
            f'Got {len(dataset_names)} dataset names and {len(recording.segment_starts)} '
            'segment starts.'
        )

    sources = data_path if isinstance(data_path, list) else [data_path]
    data_paths = [Path(source) for source in sources]
    manifest_path = Path(out_path) / f"{chunk_name}.csv"
    manifest_rows = None
    if raw_data_type == "Litke":
        manifest_rows = _check_chunk_manifest(manifest_path, data_paths, recording)

    chunk_folder, *dataset_folders = _check_output_folders(
        out_path, chunk_name, dataset_names, overwrite=overwrite
    )

    channels_per_chunk = _get_channels_per_chunk(
        n_samples=recording.n_samples,
        n_channels=len(channels),
        memory_fraction=memory_fraction,
    )

    electrode_data = []
    cache = None
    cache_columns: dict[int, int] = {}
    scratch = None
    try:
        if raw_data_type == "Litke" and cache_dir is not None:
            cache_channels = _litke_cache_channels(recording, channels)
            cache_columns = {
                channel: column for column, channel in enumerate(cache_channels)
            }
            scratch = TemporaryDirectory(dir=cache_dir)
            cache_path = Path(scratch.name) / f"{Path(chunk_name).name}.bin"
            cache = _create_cache(
                recording, cache_channels, cache_path, show_progress=show_progress
            )

        with tqdm(
            total=len(channels),
            unit="electrode",
            disable=not show_progress,
        ) as progress:
            for start in range(0, len(channels), channels_per_chunk):
                chunk_channels = channels[start:start+channels_per_chunk]
                progress.set_description("Reading data")
                if cache is None:
                    raw_data = recording.get_data(channels=chunk_channels)
                else:
                    columns = [cache_columns[channel] for channel in chunk_channels]
                    if columns[-1] - columns[0] + 1 == len(columns):
                        # Keep a view when the requested columns are contiguous.
                        raw_data = cache[:, columns[0]:columns[-1] + 1]
                    else:
                        raw_data = cache[:, columns]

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
                    valley_prominence=params.valley_prominence,
                    max_threads=max_threads,
                )

                electrode_data += e_data

                del raw_data, filtered
                progress.update(len(chunk_channels))

        units = get_lighthouse_units(
            electrode_data=electrode_data,
            valley_ratio_cutoff=params.valley_ratio_cutoff,
        )

        noise_by_electrode = {
            data.electrode_id: data.noise_sigma
            for data in electrode_data
        }
        neighbor_amplitudes = _get_neighbor_amplitudes(
            recording=recording,
            units=units,
            cache=cache,
            cache_columns=cache_columns,
            noise_by_electrode=noise_by_electrode,
            params=params,
        )

    finally:
        if scratch is not None:
            # Release the last slice and mapping before removing the file.
            raw_data = None
            cache = None
            scratch.cleanup()

    units = run_2d_lighthouse(
        units=units,
        noise_by_electrode=noise_by_electrode,
        neighbor_amplitudes=neighbor_amplitudes,
        smoothing_bandwidth=params.smoothing_bandwidth,
        min_relative_peak_height=params.min_relative_peak_height,
        split_min_fraction=params.split_min_fraction,
        split_min_spikes=params.split_min_spikes,
        saddle_ratio_cutoff=params.saddle_ratio_cutoff,
    )

    deduplicate_clusters(
        detected_units=units,
        sample_rate=recording.sample_rate,
        jitter_ms=params.jitter_ms,
        lag_ms=params.lag_ms,
        duplicate_cutoff=params.duplicate_cutoff,
    )

    final_units = [unit for unit in units if unit.duplicate_of is None]
    spike_data = prepare_export(final_units)
    if spike_data is None:
        return

    export_data(
        spike_data=spike_data,
        chunk_folder=chunk_folder,
        dataset_folders=dataset_folders,
        segment_starts=recording.segment_starts,
        n_samples=recording.n_samples,
    )
    write_params(
        path=chunk_folder / "params.json",
        recording=recording,
        params=params,
        data_paths=data_paths,
        dataset_names=dataset_names,
        raw_data_type=raw_data_type,
        channels=requested_channels,
    )
    if manifest_rows is not None:
        write_chunk_manifest(manifest_path, manifest_rows)

def _get_neighbor_amplitudes(
    recording: MEARecording,
    units: list[LighthouseUnit],
    cache: np.memmap | None,
    cache_columns: dict[int, int],
    noise_by_electrode: dict[int, float],
    params: SortParams,
) -> dict[int, dict[int, np.ndarray]]:
    """Map unit ID and neighbor ID to noise-normalized negative signal values.

    Each array follows the primary unit's spike times. Estimate noise on this
    pass for neighbors outside the original channel selection.
    """

    electrode_requests = _build_neighbor_dict(
        recording=recording,
        units=units,
    )

    channel_by_electrode = {
        electrode: channel for channel, electrode in enumerate(recording.electrode_ids)
    }
    neighbor_amplitudes = defaultdict(dict)
    for electrode, requested_units in electrode_requests.items():
        channel = channel_by_electrode[electrode]
        if cache is None:
            raw_data = recording.get_data([channel])[:, 0]
        else:
            raw_data = cache[:, cache_columns[channel]]

        filtered = highpass_filter(
            raw_data=raw_data,
            sample_rate=recording.sample_rate,
            high_pass_hz=params.high_pass_hz,
            order=params.filter_order,
            subtract_mean=params.subtract_mean,
        )

        if electrode in noise_by_electrode:
            noise_sigma = noise_by_electrode[electrode]
        else:
            noise_sigma = np.median(np.abs(filtered)) / 0.6745

        if noise_sigma <= 0:
            continue

        for unit in requested_units:
            amplitudes = -filtered[unit.spike_times] / noise_sigma
            neighbor_amplitudes[unit.unit_id][electrode] = amplitudes

    return neighbor_amplitudes


def _build_neighbor_dict(
    recording: MEARecording,
    units: list[LighthouseUnit],
) -> dict[int, list[LighthouseUnit]]:
    """Build a dictionary that connects each electrode to every LighthouseUnit
    that needs it for joint 2d amplitude detection.
    """

    units_by_electrode = defaultdict(list)
    for unit in units:
        units_by_electrode[unit.electrode_id].append(unit)

    unit_electrodes = list(units_by_electrode)
    neighbors = recording.get_adjacent_electrodes(unit_electrodes)

    requests = defaultdict(list)
    for primary, group in zip(unit_electrodes, neighbors, strict=True):
        for electrode in group:
            requests[electrode].extend(units_by_electrode[primary])

    return requests


def _litke_cache_channels(recording: MEARecording, channels: list[int]) -> list[int]:
    """Include one ring of neighbors without expanding the detection list."""

    assert isinstance(recording.reader, LitkeReader), (
            'Using cached recordings requires a Litke recording'
    )

    if channels == list(range(recording.n_electrodes)):
        return channels

    electrodes = recording.electrode_ids[channels].tolist()
    neighbors = recording.get_adjacent_electrodes(electrodes)
    neighbor_ids = {electrode for group in neighbors for electrode in group}
    neighbor_channels = {
        channel for channel, electrode in enumerate(recording.electrode_ids)
        if electrode in neighbor_ids
    }
    return sorted(neighbor_channels.union(channels))


def _create_cache(
    recording: MEARecording,
    channels: list[int],
    path: Path,
    *,
    show_progress: bool,
) -> np.memmap:

    assert isinstance(recording.reader, LitkeReader), (
        'Using cached recordings requires a Litke recording'
    )

    bytes_per_sample = len(channels) * np.dtype(OUTPUT_DTYPE).itemsize
    required_bytes = recording.n_samples * bytes_per_sample
    free_bytes = disk_usage(path.parent).free
    if required_bytes > free_bytes:
        raise OSError(
            f"Cache requires {required_bytes:,} bytes, "
            f"but only {free_bytes:,} bytes are free in {path.parent}."
        )

    export_raw(
        recording.reader,
        path,
        channels=recording.electrode_ids[channels].tolist(),
        order="channels_first",
        write_sidecars=False,
        show_progress=show_progress,
    )

    # Each electrode is contiguous. Keep the usual (samples, channels) shape.
    return np.memmap(
        path, mode="r", dtype=OUTPUT_DTYPE, order="F",
        shape=(recording.n_samples, len(channels)),
    )


def _check_chunk_manifest(
    path: Path, data_paths: list[Path], recording: MEARecording
) -> list[list[str]] | None:
    """Return rows for a new CSV, skip a match and reject a conflict."""
    boundaries = (*recording.segment_starts, recording.n_samples)
    rows = [
        [source.name, str(stop - start)]
        for source, (start, stop) in zip(data_paths, pairwise(boundaries), strict=True)
    ]
    if not path.exists():
        return rows

    with open(path, "r", encoding="utf-8", newline="") as stream:
        if list(csv.reader(stream)) != rows:
            raise ValueError(
                f"{path} has different datafile names, order or sample counts."
            )
    return None


def _check_output_folders(
    out_path: str | Path,
    chunk_name: str,
    dataset_names: list[str],
    *,
    overwrite: bool = False,
    sorter_name: str = 'lighthouse',
) -> list[Path]:
    """Check all destinations without creating them. The chunk comes first."""
    names = [chunk_name, *dataset_names]
    folders = [Path(out_path) / name / sorter_name for name in names]
    if len(set(folders)) != len(folders):
        raise ValueError('Chunk and dataset output folders must be distinct.')

    for folder in folders:
        if not folder.exists():
            continue
        if not folder.is_dir():
            raise NotADirectoryError(folder)
        if not overwrite and any(folder.iterdir()):
            raise FileExistsError(
                f'{folder} is not empty. Pass overwrite=True to replace outputs.'
            )
    return folders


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
        return MEARecording.from_litke(data_path)
    elif raw_data_type == 'Binary':
        if isinstance(data_path, list):
            raise ValueError(
                'Binary data type expects data_path to be a single filepath, '
                f'not a list. Got: {data_path}'
            )

        if sample_rate is None:
            raise ValueError("Binary input requires sample_rate.")
        if n_channels is None:
            raise ValueError("Binary input requires n_channels.")
        if electrode_coordinates is None:
            raise ValueError("Binary input requires electrode_coordinates.")

        return MEARecording.from_binary(
            data_path,
            sample_rate=sample_rate,
            n_channels=n_channels,
            electrode_coordinates=electrode_coordinates,
            segment_starts=segment_starts,
            dtype=dtype,
        )

    raise ValueError(
        f"raw_data_type must be 'Litke' or 'Binary', got {raw_data_type!r}."
    )

