# Lighthouse sorter

Lighthouse is a spike sorter for multielectrode array (MEA) recordings in
Litke or interleaved binary format. It finds candidate units from spike
amplitudes on individual electrodes, uses joint amplitude distributions with
neighboring electrodes to separate mixed units, then removes duplicates and
writes Kilosort-style files.
Use `run_lighthouse()` to sort a recording and `SortParams` to adjust the settings.

## Installation

Use Python 3.10 or newer. Activate your analysis environment before installing.

### From PyPI

To install the latest published release, use pip.

```bash
python -m pip install lighthouse-sorter
```

For a uv-managed project, run `uv add lighthouse-sorter` in the project directory.

### From a local checkout

From the Lighthouse repository root, run `python -m pip install .`. For a
uv-managed analysis project, run `uv add /path/to/lighthouse-sorter` from the
analysis project directory.

### Check the installation

The distribution name uses a hyphen and the Python import uses an underscore.
Run this in your analysis environment, or use `uv run python` in a uv project.

```bash
python -c "from lighthouse_sorter import SortParams, run_lighthouse; print(SortParams())"
```

Sorting requires neither Vision nor retinanalysis. Creating Vision files from
the output is a separate step that requires tools such as vision-utils.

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

For long recordings, add `cache_dir=Path("/path/to/scratch")` to the call above.
Choose an existing directory on a fast internal drive. Lighthouse unpacks the
selected channels and their first-ring neighbors into a temporary file. Allow
**2 bytes × samples × unique cached channels** (about 12.3 GB for 10 minutes
at 20 kHz across 512 channels). The cache is removed on completion or error.
By default Lighthouse reads directly from the recording. Binary input ignores
`cache_dir`.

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

Supply coordinates for **every channel in the file**, even when sorting a subset.
Use the same distance units on both axes. Lighthouse estimates the array pitch
as the median distance from each site to its nearest distinct site. Sites within
1.2 times that pitch count as neighbors, excluding zero distances. This assumes
a regular array. Missing sites or uneven spacing can change the inferred ring.
Litke recordings use the array ID and the first ring from `litkeio`.

## How a unit is split

1. Lighthouse filters each selected channel, detects negative peaks and estimates
   their amplitude distribution with a 1D kernel density estimate (KDE).
   Well-separated amplitude groups become candidate units.
2. A second pass filters each needed neighbor once. At each candidate spike time,
   Lighthouse pairs the primary peak amplitude with the negated neighbor signal
   at that same sample. Each axis uses its own electrode's noise estimate.
3. For each neighbor, Lighthouse smooths a 2D histogram and assigns each spike
   to the closer of the two tallest qualifying peaks. Both groups must meet the
   count and fraction thresholds. The saddle is the highest density level at
   which the two peaks remain connected, including diagonal connections.
4. Lighthouse chooses the lowest qualifying saddle ratio across neighbors.
   A candidate splits at most once. Both children receive new IDs and retain
   the primary electrode, spike times and original peak amplitudes. If no
   neighbor qualifies, the candidate stays intact. Deduplication follows.

For either input format, `channels=[0, 2]` limits candidate detection to the
first and third channels. In the binary example, channel 1 can still separate
spikes on either selected channel. It cannot seed a candidate of its own.

### Joint density settings

Pass overrides through `params=SortParams(...)`. The binary example changes
only the detection threshold from 3 to 4 times the noise estimate.

| Setting | Default | Effect |
| --- | ---: | --- |
| `smoothing_bandwidth` | 0.65 | Gaussian standard deviation in electrode noise units. |
| `min_relative_peak_height` | 0.05 | A peak must exceed 5% of the tallest peak's density. |
| `split_min_fraction` | 0.10 | Each child must contain at least 10% of the parent's spikes. |
| `split_min_spikes` | 100 | Each child must contain at least 100 spikes. |
| `saddle_ratio_cutoff` | 0.50 | Saddle density divided by the lower peak's density must be strictly below this value. |

For example, a child with 80 of 500 spikes passes the fraction threshold
(16%) but fails the count threshold. Lowering `split_min_spikes` to 80 would
let that pair proceed to the saddle check.

### Runtime options

- `memory_fraction=0.5` uses half the available RAM to estimate the channel
  batch size. Reduce it for smaller batches. Actual memory use can vary.
- `max_threads` limits concurrent 1D KDEs and defaults to the physical core
  count when available. Set it to 1 for serial estimation.
- `show_progress=False` hides cache and electrode progress bars.

## Read the output

The Litke example writes three folders under `output_path`.

- `chunk2/lighthouse/`
- `data008/lighthouse/`
- `data009/lighthouse/`

Each folder contains four files.

| File | Contents |
| --- | --- |
| `spike_times.npy` | Sample indices of each detected spike in ascending order. In the chunk folder, these are relative to the start of the chunk. In the dataset folders, these times are relative to the individual dataset. |
| `spike_clusters.npy` | Cluster ID for each detected spike |
| `amplitudes.npy` | Absolute filtered peak amplitude on the primary electrode, in original signal units |
| `cluster_group.tsv` | Chunk-wide list of retained cluster IDs and their initial `good` labels (for now there is no automated `mua` detection, so all the values in this file will read `good`. Future versions may use refractory errors to label `mua` units automatically.) |

The three arrays align by spike. A spike at a dataset boundary belongs to the new dataset at sample zero. Cluster IDs can have gaps, so it is possible that a given cluster ID has no spikes in `dataset1` and all its spikes in `dataset2`.

Lighthouse refuses to write into nonempty output folders unless you pass `overwrite=True`. If no units survive, it warns and leaves the folders untouched.

Litke sorting also writes `chunk2.csv` under `output_path`. Each row contains an
input directory name and sample count in recording order. Other sorters, such
as Kilosort 2.5, can share this manifest. If an existing manifest differs in
names, order or sample counts, Lighthouse stops before sorting, even with
`overwrite=True`. Choose a new chunk name or output directory for a different
recording.

## Reuse sorting settings

The chunk folder contains `params.json` with software versions, recording
metadata and sorting settings. To repeat the Litke example, reuse `data_paths`,
`datasets` and `output_path` from that example.

```python
from lighthouse_sorter import SortParams

saved = SortParams.from_json(output_path / "chunk2" / "lighthouse" / "params.json")
run_lighthouse(
    data_path=data_paths,
    chunk_name="chunk2",
    dataset_names=datasets,
    raw_data_type="Litke",
    out_path=Path("rerun"),
    params=saved,
)
```

`SortParams.from_json()` reads only the sorting settings. Supply the recording
details and any channel subset again. For binary input, retain the coordinate
map separately. Older settings files that omit the joint density fields use
the current defaults. Rerunning a historical 1D sort will include the joint
splitting step.

## Review before analysis

Two cells with similar amplitudes can occupy a single well-isolated amplitude group. A mixed train can also overlap a cleaner train without meeting the reciprocal duplicate threshold. I definitely suggest you examine the output for refractory violations and possible duplicates before accepting the output wholesale.
