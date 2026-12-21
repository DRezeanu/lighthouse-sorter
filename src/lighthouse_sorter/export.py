from pathlib import Path
from itertools import pairwise
import csv
from warnings import warn

import numpy as np

from lighthouse_sorter.records import (
    SpikeData,
    LighthouseUnit,
)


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

