"""Use the ra_testing environment for defocus conversion and EI comparisons."""

import argparse
import csv

import numpy as np
import visionloader as vl
from retinanalysis._database import schema
from retinanalysis.preprocessing.ks_to_vision import (
    get_block_id_from_datafile,
    get_chunk_datafiles,
    ks_chunk_to_vision,
    load_ks_data,
)

from defocus import CHUNK, KS, OUTPUT, RAW, SORTER, segments


def metadata(experiment):
    files = segments(experiment)
    names = get_chunk_datafiles(experiment, CHUNK)
    if names != [name for name, _ in files]:
        raise ValueError(f"DataJoint order {names} differs from defocus.csv")
    offset = 0
    epochs = []
    blocks = {}
    for name, length in files:
        block = get_block_id_from_datafile(experiment, name)
        props = (schema.EpochBlock() & {"id": int(block)}).fetch1("properties")
        if props["n_samples"] != length or props["array_id"] != 504:
            raise ValueError(f"{name}: check length and merge_eis array ID")
        starts = np.asarray(props["epochStarts"])
        blocks[name] = (length, starts)
        epochs.append(starts + offset)
        offset += length
    blocks[CHUNK] = (offset, np.concatenate(epochs))
    return blocks


def check_vision(folder, stem, length, starts):
    for extension in ("globals", "neurons", "ei"):
        if not (folder / f"{stem}.{extension}").is_file():
            raise FileNotFoundError(folder / f"{stem}.{extension}")
    if list(folder.glob("*.sta")) or list(folder.glob("*.params")):
        raise ValueError(f"Unexpected noise products in {folder}")

    expected = load_ks_data(str(folder))
    with vl.NeuronsReader(str(folder), stem) as reader:
        if reader.n_samples != length or reader.sample_freq != 20_000:
            raise ValueError(f"Incorrect recording metadata in {folder}")
        np.testing.assert_array_equal(reader.get_TTL_times(), starts)
        actual = reader.get_spike_sample_nums_for_all_real_neurons()
    if actual.keys() != expected.keys():
        raise ValueError(f"Cell IDs differ in {folder}")
    for cell, times in actual.items():
        np.testing.assert_array_equal(times, expected[cell])
        if len(times) and (times.min() < 0 or times.max() >= length):
            raise ValueError(f"Out-of-range sample in {folder}, cell {cell}")

    with vl.EIReader(str(folder), stem) as reader:
        images = reader.get_all_eis_by_cell_id()
    active = {cell for cell, times in actual.items() if len(times)}
    missing = active - images.keys()
    extra = images.keys() - actual.keys()
    if missing or extra:
        raise ValueError(f"{folder}: missing EIs {missing}, unexpected IDs {extra}")
    print(stem, len(actual), "cells,", len(images), "EIs,", len(starts), "epochs")
    return actual


def check_chunk(root, blocks):
    combined = {}
    offset = 0
    for name, (length, starts) in blocks.items():
        stem = SORTER if name == CHUNK else name
        spikes = check_vision(root / name / SORTER, stem, length, starts)
        if name == CHUNK:
            if combined.keys() != spikes.keys():
                raise ValueError("Segment and chunk IDs differ")
            for cell, parts in combined.items():
                np.testing.assert_array_equal(np.concatenate(parts), spikes[cell])
        else:
            for cell, times in spikes.items():
                combined.setdefault(cell, []).append(times.astype(np.int64) + offset)
            offset += length


def normalized_images(folder, name):
    with vl.EIReader(str(folder), name) as reader:
        images = reader.get_all_eis_by_cell_id()
    matrix = np.stack([image.ei.ravel() for image in images.values()]).astype(float)
    matrix -= matrix.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    with np.errstate(invalid="ignore"):
        return np.array(list(images)), matrix / norms


def compare_eis(experiment):
    root = OUTPUT / experiment
    rows = []
    for name, _ in segments(experiment):
        cells, current = normalized_images(root / name / SORTER, name)
        reference = KS / experiment / name / "kilosort2.5"
        ks_cells, kilosort = normalized_images(reference, name)
        # Pearson correlation of flattened EIs, as in legacy get_matches.
        correlations = current @ kilosort.T
        for cell, scores in zip(cells, correlations):
            valid = np.flatnonzero(np.isfinite(scores))
            best = valid[np.argsort(scores[valid])[::-1][:2]]
            row = [name, cell]
            for index in best:
                row.extend([ks_cells[index], scores[index]])
            rows.append(row + [None] * (6 - len(row)))
    with (root / CHUNK / SORTER / "ei_candidates.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["dataset", "cell", "ks_first", "r_first", "ks_second", "r_second"]
        )
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment")
    parser.add_argument("stage", choices=["convert", "check", "ei"])
    args = parser.parse_args()
    if args.stage == "ei":
        compare_eis(args.experiment)
        return
    blocks = metadata(args.experiment)
    root = OUTPUT / args.experiment
    if args.stage == "convert":
        for name in blocks:
            folder = root / name / SORTER
            load_ks_data(str(folder))
            if any(folder.glob("*.neurons")):
                raise FileExistsError(f"Existing Vision output in {folder}")
        ks_chunk_to_vision(
            exp_name=args.experiment,
            chunk_name=CHUNK,
            output_dir=str(OUTPUT),
            raw_data_dir=str(RAW),
            ks_data_dir=str(OUTPUT),
            ks_version=SORTER,
            compute_datafile_stas=True,
        )
    check_chunk(root, blocks)


if __name__ == "__main__":
    main()
