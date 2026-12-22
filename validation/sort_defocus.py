"""Run from the Lighthouse environment after the raw transfers finish."""

import argparse
import csv
from time import perf_counter
from unittest.mock import patch

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt
from scipy.stats import gaussian_kde
from tqdm.auto import tqdm

from lighthouse_sorter import run_lighthouse, sort
from lighthouse_sorter.recording import MEARecording
from lighthouse_sorter.records import LighthouseUnit
from defocus import CHUNK, OUTPUT, RAW, SORTER, segments


def legacy_units(raw, electrode):
    """Reproduce reference/lighthouse_core.py through selection, before EI matching."""
    trace = raw.copy()
    trace -= np.mean(trace).astype(np.int16)
    sos = butter(2, 300, "highpass", fs=20_000, output="sos")
    filtered = sosfiltfilt(sos.astype(np.float32), trace.astype(np.float32))
    filtered = filtered.astype(np.int16)
    sigma = np.median(abs(filtered)) / 0.6745
    peaks, _ = find_peaks(-filtered, height=3.5 * sigma, distance=20)
    amplitudes = abs(filtered[peaks])
    grid = np.linspace(amplitudes.min(), amplitudes.max(), 1000)
    density = gaussian_kde(amplitudes, bw_method="scott")(grid)
    density /= density.max()
    valleys, _ = find_peaks(-density, prominence=0.002)
    labels = np.digitize(amplitudes, grid[valleys])
    # Legacy selection tests only the lower valley and rounds before comparison.
    units = []
    edges = [0, *valleys, len(grid)]
    for index, valley in enumerate(valleys, start=1):
        left = density[edges[index - 1] : valley].max()
        right = density[valley : edges[index + 1]].max()
        if np.round(density[valley] / min(left, right), 4) < 0.3:
            mask = labels == index
            units.append(
                LighthouseUnit(index, electrode, peaks[mask], amplitudes[mask])
            )
    return units


def matched_peaks(raw, electrode):
    filtered = sort.highpass_filter(
        raw[:, None], 20_000, high_pass_hz=300, subtract_mean=True
    )
    return sort.detect_peaks(
        filtered, 20_000, np.array([electrode]), threshold_multiplier=3.5
    )[0]


def run_native(paths, names, root, folder):
    # Observe the real deduplication call without changing its inputs or outputs.
    with patch.object(
        sort, "deduplicate_clusters", wraps=sort.deduplicate_clusters
    ) as spy:
        run_lighthouse(paths, CHUNK, names, "Litke", root)
    units = spy.call_args.kwargs["detected_units"]
    if not any(unit.duplicate_of is None for unit in units):
        raise RuntimeError("No surviving units")
    with (folder / "units.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["cluster", "electrode", "duplicate_of", "mean_amplitude"])
        for unit in units:
            writer.writerow(
                [
                    unit.unit_id,
                    unit.electrode_id,
                    unit.duplicate_of,
                    unit.spike_amplitudes.mean(),
                ]
            )
    np.savez(
        folder / "candidates.npz",
        **{str(unit.unit_id): unit.spike_times for unit in units},
        **{f"amp_{unit.unit_id}": unit.spike_amplitudes for unit in units},
    )


def overlaps(writer, mode, electrode, legacy, current):
    # Keep both directions of splits and merges, including unmatched units.
    for old in legacy or [None]:
        for new in current or [None]:
            if old is None and new is None:
                continue
            shared = 0
            if old is not None and new is not None:
                shared = np.intersect1d(old.spike_times, new.spike_times).size
            writer.writerow(
                [
                    mode,
                    electrode,
                    old.unit_id if old else None,
                    new.unit_id if new else None,
                    new.duplicate_of if new else None,
                    len(old.spike_times) if old else 0,
                    len(new.spike_times) if new else 0,
                    shared,
                ]
            )


def compare(recording, folder):
    native = {}
    with (
        (folder / "units.csv").open() as stream,
        np.load(folder / "candidates.npz") as saved,
    ):
        for row in csv.DictReader(stream):
            unit = LighthouseUnit(
                int(row["cluster"]),
                int(row["electrode"]),
                saved[row["cluster"]],
                saved["amp_" + row["cluster"]],
                int(row["duplicate_of"]) if row["duplicate_of"] else None,
            )
            native.setdefault(unit.electrode_id, []).append(unit)

    old_by_electrode = {}
    matched_data = []
    legacy_seconds = matched_seconds = 0.0
    # Limit memory while sharing disk reads between the two processing paths.
    batch = sort._get_channels_per_chunk(
        recording.n_samples, recording.n_electrodes, memory_fraction=0.5
    )
    for start in tqdm(range(0, recording.n_electrodes, batch)):
        channels = list(range(start, min(start + batch, recording.n_electrodes)))
        traces = recording.get_data(channels)
        for channel, trace in zip(channels, traces.T):
            electrode = int(recording.electrode_ids[channel])
            before = perf_counter()
            old_by_electrode[electrode] = legacy_units(trace, electrode)
            legacy_seconds += perf_counter() - before
            before = perf_counter()
            peaks = matched_peaks(trace, electrode)
            sort.get_electrode_density([peaks], method="scott")
            matched_data.append(peaks)
            matched_seconds += perf_counter() - before

    before = perf_counter()
    matched = sort.get_lighthouse_units(matched_data, valley_ratio_cutoff=0.3)
    matched_seconds += perf_counter() - before
    sort.deduplicate_clusters(matched, recording.sample_rate)
    print(f"Filter through KDE/selection (legacy): {legacy_seconds:.1f}s")
    print(f"Filter through KDE/selection (matched): {matched_seconds:.1f}s")
    with (folder / "overlap.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "mode",
                "electrode",
                "legacy_mode",
                "cluster",
                "duplicate_of",
                "legacy_count",
                "current_count",
                "exact_shared",
            ]
        )
        for electrode, old in old_by_electrode.items():
            overlaps(writer, "native", electrode, old, native.get(electrode, []))
            same = [unit for unit in matched if unit.electrode_id == electrode]
            overlaps(writer, "matched", electrode, old, same)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment")
    parser.add_argument("stage", choices=["sort", "compare"])
    args = parser.parse_args()
    names, lengths = zip(*segments(args.experiment))
    paths = [RAW / args.experiment / name for name in names]
    recording = MEARecording.from_litke(paths)
    actual = np.diff([*recording.segment_starts, recording.n_samples])
    np.testing.assert_array_equal(actual, lengths)
    if recording.sample_rate != 20_000:
        raise ValueError("Legacy comparison assumes 20 kHz")
    root = OUTPUT / args.experiment
    folder = root / CHUNK / SORTER
    before = perf_counter()
    if args.stage == "sort":
        run_native(paths, list(names), root, folder)
    else:
        compare(recording, folder)
    print(f"{args.stage} elapsed: {perf_counter() - before:.1f}s")


if __name__ == "__main__":
    main()
