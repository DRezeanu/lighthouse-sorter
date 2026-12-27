# Lighthouse sorter

Lighthouse selects units whose negative spike amplitudes form distinct groups on a single MEA electrode. It sorts Litke recordings or interleaved binary data, checks for duplicates across electrodes and writes Kilosort-style files for the full recording and each dataset.

## Install from a local checkout

Use Python 3.10 or newer. If you use Conda, activate your analysis environment first. Replace `my-analysis` with your environment name and run these commands from the repository root, where `pyproject.toml` lives.

```bash
# Install package
conda activate my-analysis
python -m pip install .

# Test that the package installed correctly
python -c "from lighthouse_sorter import run_lighthouse, SortParams; print(SortParams())"
```

For a uv-managed analysis project, run `uv add /path/to/lighthouse-sorter` from the analysis project instead.

The sorter does not require Vision or retinanalysis. To create Vision files from the sorter output, you'll want to use an environment that also has retinanalysis and/or vision-utils installed.

## Sort Litke recordings

Pass the recording directories and dataset names in the same order. Lighthouse treats the recordings as one continuous chunk and uses the same cluster IDs across datasets.

```python
from pathlib import Path
from lighthouse_sorter import run_lighthouse

raw_data_path = Path(".../data/raw/experiment")
datasets = ["data008", "data009"]
data_paths = [raw_data_path / name for name in datasets]
output_path = Path('.../data/sorted/experiment')

run_lighthouse(
    data_path=data_paths,
    chunk_name="chunk2",
    dataset_names=datasets,
    raw_data_type="Litke",
    out_path=output_path,
)
```

For long Litke recordings that require several electrode batches, add `cache_dir=Path("/path/to/scratch")` to the function call above. Choose an existing directory on a fast local drive with room for **2 bytes × n_samples × n_electrodes** (that's approximately 12GB per 10 mins of Litke recording on a 512-electrode array). Lighthouse will create a temporary .bin file to use for sorting, and it will delete this file when the sort finishes or if the sort raises an exception. By default it reads directly from the recordings with no temporary 'cache' file. This ONLY works for Litke recordings. Binary file input ignores `cache_dir`.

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

For a binary file that was concatenated from multiple datasets, supply one name per dataset and its starting sample index. For example `dataset_names=["first", "second"]` and `segment_starts=(0, 600_000)` means that your chunk is made up of two datasets, with dataset two starting at sample 600_000. Set the `dtype` param manually if the file uses a type other than int16.

Both input types use the `SortParams()` dataclass by default, with default values. In the binary example above, we've changed the detection threshold from the default 3x to 4x the estimated noise level (`threshold_multiplier=4.0`). To sort a subset of electrodes, pass zero-based channel positions such as `channels=[0, 2, 7, 10]`, and only those electrodes will be sorted.

Three optional arguments to `run_lighthouse` control how the sort runs.

- `memory_fraction=0.5` (default) uses half the available RAM to estimate how many electrodes to process at once. This is an estimate, not a hard memory limit, but if you have very little RAM, you may want to increase this value.
- `max_threads` limits how many CPU threads will be used at once for the KDE step in the sorter. Multi-threaded execusion is much faster, and the default uses the physical core count of your machine when available, but you can set `max_threads=1` if you want serial execution.
- `show_progress=False` hides the electrode progress bar.

## Read the output

The Litke example writes to

- `.../data/sorted/experiment/chunk2/lighthouse/`
- ``.../data/sorted/experimet/data008/lighthouse/` 
- and 
- `.../data/sorted/experiment/data009/lighthouse/`. 

Each of these folders contains the following files:

| File | Contents |
| --- | --- |
| `spike_times.npy` | Sample indices of each detected spike in ascending order. In the chunk folder, these are relative to the start of the chunk. In the dataset folders, these times are relative to the individual dataset. |
| `spike_clusters.npy` | Cluster ID for each detected spike |
| `amplitudes.npy` | Absolute filtered peak amplitude for each spike |
| `cluster_group.tsv` | Chunk-wide list of retained cluster IDs and their initial `good` labels (for now there is no automated `mua` detection, so all the values in this file will read `good`. Future versions may use refractory errors to label `mua` units automatically.) |

The three arrays align by spike. A spike at a dataset boundary belongs to the new dataset at sample zero. Cluster IDs can have gaps, so it is possible that a given cluster ID has no spikes in `dataset1` and all its spikes in `dataset2`.

Lighthouse refuses to write into nonempty output folders unless you pass `overwrite=True`. If no units survive, it warns and leaves the folders untouched.

Litke sorting also creates a `.csv` file that specifies dataset boundaries at the output path root. In this example, `.../data/sorted/experiment/chunk2.csv` will list each input directory name and its sample count in recording order. If an existing `chunk2.csv` exists but uses different dataset names, dataset order or dataset sample counts, Lighthouse will stops before sorting, even if `overwrite=True`. Choose a new chunk name or a different output root for a different recording. 

In plain english: if you chunk 'data000, data001, data002' into 'chunk1' using kilosort2.5, you have to use the same datafiles if you want to create a 'lighthouse' sort for that same chunk name. In this example, you would end up with:

```bash
├── experiment
│   ├── chunk1.csv
│   ├── chunk1
│   |   ├── kilosort2.5
│   |   └── lighthouse
│   ├── data000
│   |   ├── kilosort2.5
│   |   └── lighthouse
│   ├── data001
│   |   ├── kilosort2.5
│   |   └── lighthouse
|   └── data002
│   |   ├── kilosort2.5
│   |   └── lighthouse
```

## Reuse sorting settings

For both input types, we also create a  chunk folder also contains a `params.json` file  that specifies the software versions, recording metadata and sorting settings. To repeat the Litke example in a new output directory, you can load the settings as a new `SortParams` object and supply the recording details again.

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

Two cells with similar amplitudes can occupy a single well-isolated amplitude group. A mixed train can also overlap a cleaner train without meeting the reciprocal duplicate threshold. I definitely suggest you examine the output for refractory violations and possible duplicates before accepting the output wholesale.
