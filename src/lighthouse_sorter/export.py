import csv
import json
from dataclasses import asdict
from importlib.metadata import version
from itertools import pairwise
from pathlib import Path
from warnings import warn

import numpy as np

from lighthouse_sorter.recording import MEARecording
from lighthouse_sorter.records import LighthouseUnit, SortParams, SpikeData


def write_chunk_manifest(path: Path, rows: list[list[str]]) -> None:
    """Preserve the shared CSV even when overwriting sorter-specific files."""
    with open(path, "x", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows(rows)


def _json_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot encode {type(value).__name__} in params.json")


def write_params(
    path: Path,
    recording: MEARecording,
    params: SortParams,
    data_paths: list[Path],
    dataset_names: list[str],
    raw_data_type: str,
    channels: list[int] | None,
) -> None:
    record = {
        "software": {
            "lighthouse_sorter": version("lighthouse-sorter"),
            "litkeio": version("litkeio"),
            "numpy": np.__version__,
            "scipy": version("scipy"),
        },
        "recording": {
            "raw_data_type": raw_data_type,
            "data_path": [str(source.absolute()) for source in data_paths],
            "dataset_names": dataset_names,
            "sample_rate": recording.sample_rate,
            "n_channels": recording.n_electrodes,
            "n_samples": recording.n_samples,
            "segment_starts": recording.segment_starts,
            "dtype": str(np.dtype(recording.dtype)),
            "channels": channels,
        },
        "sorting": asdict(params),
    }
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(record, stream, indent=4, default=_json_scalar)
        stream.write("\n")


def prepare_export(
    units: list[LighthouseUnit],
) -> SpikeData | None:

    if not units:
        warn(
            'No lighthouse units found. Cannot generate export files.'
        )
        return None

    spike_times = np.concatenate([u.spike_times for u in units], dtype=np.int64)
    sort_order = np.argsort(spike_times, kind='stable')
    spike_counts = np.array([len(u.spike_times) for u in units])

    spike_clusters = [u.unit_id for u in units]
    spike_clusters = np.repeat(spike_clusters, spike_counts).astype(np.int32)

    spike_amplitudes = np.concatenate(
        [u.spike_amplitudes for u in units],
        dtype=np.float32,
    )

    return SpikeData(
        spike_times=spike_times[sort_order],
        spike_clusters=spike_clusters[sort_order],
        spike_amplitudes=spike_amplitudes[sort_order],
    )


def export_data(
    spike_data: SpikeData,
    chunk_folder: Path,
    dataset_folders: list[Path],
    segment_starts: tuple[int, ...],
    n_samples: int,
    *,
    spike_times_filename: str = 'spike_times.npy',
    spike_clusters_filename: str = 'spike_clusters.npy',
    spike_amplitudes_filename: str = 'amplitudes.npy',
    cluster_labels_filename: str = 'cluster_group.tsv',
) -> None:

    boundaries = (*segment_starts, n_samples)
    unique_clusters = np.unique(spike_data.spike_clusters)

    def write_folder(folder: Path, data: SpikeData) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / spike_times_filename, data.spike_times)
        np.save(folder / spike_clusters_filename, data.spike_clusters)
        np.save(folder / spike_amplitudes_filename, data.spike_amplitudes)

        with open(folder / cluster_labels_filename, 'w', newline='') as f:
            writer = csv.writer(f, delimiter='\t')
            writer.writerow(['cluster_id', 'KSLabel'])

            for cluster_id in unique_clusters:
                writer.writerow([cluster_id, 'good'])

    write_folder(chunk_folder, spike_data)

    for dataset_folder, (start, stop) in zip(dataset_folders, pairwise(boundaries)):
        write_folder(dataset_folder, spike_data.for_segment(start, stop))

