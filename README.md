# Lighthouse sorter

Lighthouse selects units whose negative spike amplitudes form distinct groups on a single MEA electrode. It sorts Litke recordings or interleaved binary data, checks for duplicates across electrodes and writes Kilosort-style files for the full recording and each dataset.

## Install from a local checkout

Use Python 3.10 or newer. If you use Conda, activate your analysis environment first. Replace `my-analysis` with your environment name and run these commands from the repository root, where `pyproject.toml` lives.

```bash
conda activate my-analysis
python -m pip install .
python -c "from lighthouse_sorter import run_lighthouse, SortParams; print(SortParams())"
```

In an active virtual environment, skip the Conda step. For a uv-managed analysis project, run `uv add /path/to/lighthouse-sorter` from the analysis project instead.

The sorter requires neither Vision nor retinanalysis. The lab's Vision validation script and `notebooks/phase1_exploration.py` use a separate environment with `visionloader`, such as `ra_testing`.

## Sort Litke recordings

Pass the recording directories and dataset names in the same order. Lighthouse treats the recordings as one continuous chunk and uses the same cluster IDs across datasets.

```python
from pathlib import Path

from lighthouse_sorter import run_lighthouse

raw = Path("/path/to/experiment")
datasets = ["data008", "data009"]

run_lighthouse(
    data_path=[raw / name for name in datasets],
    chunk_name="chunk2",
    dataset_names=datasets,
    raw_data_type="Litke",
    out_path=Path("sorted"),
)
```

For long Litke recordings that require several electrode batches, add `cache_dir=Path("/path/to/scratch")` to the call above. Choose an existing directory on a fast local drive with room for **2 bytes × total samples × selected electrodes**. Lighthouse unpacks the selected electrodes once and removes the temporary file when the sort finishes or raises an exception. By default it reads directly from the recordings. Binary input ignores `cache_dir`.

## Sort a binary file

This example reads a headerless, three-channel int16 file sampled at 20 kHz. Samples are rows and channels are columns in C order. Supply one pair of electrode coordinates per channel, in file order.

```python
import numpy as np

from lighthouse_sorter import SortParams, run_lighthouse

run_lighthouse(
    data_path="recording.bin",
    chunk_name="full_recording",
    dataset_names=["data001"],
    raw_data_type="Binary",
    out_path="sorted",
    sample_rate=20_000,
    n_channels=3,
    electrode_coordinates=np.array([[0, 0], [60, 0], [120, 0]]),
    params=SortParams(threshold_multiplier=4.0),
)
```

For a concatenated binary file, supply one name per segment and its starting sample index, for example `dataset_names=["first", "second"]` and `segment_starts=(0, 600_000)`. Set `dtype` if the file uses a type other than int16.

Both input types use `SortParams()` by default. The binary example changes the detection threshold from 3 to 4 times the estimated noise level. To sort a subset of electrodes, pass zero-based channel positions such as `channels=[0, 2]`.

Three optional arguments to `run_lighthouse` control how the sort runs.

- `memory_fraction=0.5` uses half the available RAM to estimate how many electrodes to process at once. This is an estimate, not a hard memory limit.
- `max_threads` limits concurrent density estimates within each batch. The default uses the physical core count when available. Set it to `1` for serial estimation.
- `show_progress=False` hides the electrode progress bar.

## Read the output

The Litke example writes to `sorted/chunk2/lighthouse/`, `sorted/data008/lighthouse/` and `sorted/data009/lighthouse/`. Each folder contains the following files.

| File | Contents |
| --- | --- |
| `spike_times.npy` | Sample indices in ascending order, relative to the start of the chunk or individual dataset |
| `spike_clusters.npy` | Cluster ID for each spike |
| `amplitudes.npy` | Absolute filtered peak amplitude for each spike |
| `cluster_group.tsv` | Chunk-wide list of retained cluster IDs and their initial `good` labels |

The three arrays align by spike. A spike at a dataset boundary belongs to the new dataset at sample zero. Cluster IDs can have gaps, and a retained cluster may have no spikes in a particular dataset.

Lighthouse refuses to write into nonempty output folders unless you pass `overwrite=True`. If no units survive, it warns and leaves the folders untouched.

Litke runs also share a headerless chunk manifest with other sorters. In this example, `sorted/chunk2.csv` lists each input directory name and its sample count in recording order. If an existing manifest differs in names, order or sample counts, Lighthouse stops before sorting, even with `overwrite=True`. Choose a new chunk name or output root for a different recording.

## Reuse sorting settings

For both input types, the chunk folder also contains `params.json` with software versions, recording metadata and sorting settings. To repeat the Litke example in a fresh output directory, load the settings and supply the recording details again.

```python
from lighthouse_sorter import SortParams

saved = SortParams.from_json("sorted/chunk2/lighthouse/params.json")
run_lighthouse(
    data_path=[raw / name for name in datasets],
    chunk_name="chunk2",
    dataset_names=datasets,
    raw_data_type="Litke",
    out_path=Path("rerun"),
    params=saved,
)
```

`SortParams.from_json()` reads only the sorting settings. If you selected a subset of channels, pass `channels` again.

## Review before analysis

Two cells with similar amplitudes can occupy a single amplitude group. A mixed train can also overlap a cleaner train without meeting the reciprocal duplicate threshold. Treat `good` as an initial label and review refractory violations and possible duplicates before classifying units.
