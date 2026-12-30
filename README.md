# Lighthouse sorter

Lighthouse Sorter is a spike sorter for multielectrode array (MEA) recordings in Litke or interleaved binary format. It finds candidate units from spike amplitudes on individual electrodes, uses joint amplitude distributions with neighboring electrodes to separate mixed units, then removes duplicates and writes Kilosort-style files.

## Background

The sorter is designed to work primarily with Litke-style flat MEAs and has been tested exclusively on primate retina recordings, so your mileage may vary.

Credit for the term "lighthouse unit" and the whole concept of sorting out only those units that are extremely well-separated from all other units on a given electrode using only amplitude belongs to [Alexandra Kling](https://orcid.org/0000-0002-5718-9313) from the [Chichilnisky lab](https://med.stanford.edu/chichilnisky.html) at Stanford. Think of this as a 'back-to-basics' sorter that will find many fewer cells than something like Kilosort, but for the cells it does find, it won't be so easily tripped up by the variations in amplitude or waveform that sometimes accompany strong correlated activity and lead Kilosort to throw out whole bursts of spikes.

## Installation

Lighthouse Sorter requires Python 3.10 or newer. Activate your analysis environment before installing.

### From PyPI

To install the latest published release, use pip.

```bash
pip install lighthouse-sorter
```

For a uv-managed project, run `uv add` in the project directory:

````bash
uv add lighthouse-sorter
````

### From a local clone of the repo

From the Lighthouse Sorter repository root, run:

```bash
pip install .
```

or, for a uv project, go to your analysis project directory and run:

```bash
uv add /path/to/lighthouse-sorter
```

### Check the installation

The distribution name uses a hyphen (lighthouse-sorter) and the Python import uses an underscore (lighthouse_sorter). To check the installation, open a notebook or run a python script with:

```python
from lighthouse_sorter import run_lighthouse, SortParams
print(SortParams())
```

This should print the default parameters used for a standard sorting run. 

***Note**: Sorting does not require Vision. To create Vision files from the output, you'll need a separate package such as [vision-utils](https://github.com/drezeanu/artificial-retina-software-pipeline) or [retinanalysis](https:/github.com/drezeanu/retinanalysis).*

## Usage

Once you're up and running, use `run_lighthouse()` to sort a recording and `SortParams` to adjust the settings. These are the two primary entry points to the Lighthouse Sorter API.

### Sort Litke recordings

To sort a set of Litke recordings, pass the recording directories and dataset names in the same order. If you pass more than one file/folder, Lighthouse Sorter treats the recordings as one continuous chunk and uses the same cluster IDs across datasets.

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

For long recordings, add `cache_dir=Path("/path/to/temp_directory")` to the call above. Choose an existing directory on a fast internal drive. If you use `cache_dir`, Lighthouse Sorter unpacks the selected channels and their immediate neighbors into a temporary file. Allow **2 bytes × n_samples × unique cached channels** (about 12.3 GB for 10 minutes at 20 kHz across 512 channels). The cache is removed once sorting finishes successfully or if the whole thing throws an error partway through. In other words: unless your Python kernel crashes entirely midway through your sort, the massive cache file will always be deleted so you don't need to do any manual cleanup.

By default, Lighthouse Sorter reads directly from the recording with no cache file, and non-Litke binary input ignores the `cache_dir` param entirely.

### Sort a binary file

This example reads a headerless, three-channel `int16` file sampled at 20 kHz. Samples are rows and channels are columns in C order. Since binary files contain no array info, you need to supply `sample_rate`, `n_channels`, and `electrode_coordinates` manually. For `electrode_coordinates`, supply one pair of electrode coordinates per channel.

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

For a binary file that was concatenated from multiple datasets, supply one name per dataset and its starting sample index. For example `dataset_names=["first", "second"]` and `segment_starts=(0, 600_000)` means that your binary file 'chunk' is made up of two datasets, with dataset two starting at sample 600_000. Set the `dtype` param manually if the file uses a type other than `int16`.

Supply coordinates for **every channel in the file**, even when sorting a subset of channels, and use the same distance units (usually microns) on both axes. For headerless binary recordings, Lighthouse Sorter estimates the array pitch as the median distance from each channel coordinate to its nearest neighbors. Sites within 1.2 times that median pitch count as neighbors, excluding zero distances. 

Litke recordings use the array ID and the first ring of electrodes as derived from the `litkeio` function `get_adjacent_electrodes()`.

### Sorting a subset of channels

For either input format, `channels=[0, 2]` limits candidate detection to the first and third channels. In the binary example, channel 1 can still be used as a neighbor in splitting (see below), but only channels 0 and 2 will be used to seed  candidate units.

## The Sorting Pipeline

The general workflow used under the hood is:

### Candidate detection

1. Each selected channel is high-pass filtered, negative peaks are detected with a tunable `dead_time_ms` minimum spacing, and amplitudes are estimated with a 1D kernel density estimate (KDE). 

2. Well-separated amplitude groups (based on the tunable `valley_ratio_cutoff` param) become candidate units.

### Splitting

3. For each candidate unit, a second pass filters all neighboring electrodes and creates a 2D joint histogram of the Lighthouse unit's peak amplitude and the same sample on every neighboring electrode in turn, normalizing each electrode by its own noise estimate. For example, if an electrode has 6 immediate neighbors, we evaluate 6 joint histograms.

4. For each neighbor, the 2D histogram is smoothed using a gaussian kernel and each spike is assigned to the closer of the two tallest qualifying peaks. Both groups must meet spike count and fraction-of-total-spikes thresholds that are tunable in `SortParams()`. 

5. A 'saddle point' is determined using the highest density level at which the two peaks remain connected (sort of like the high point of a valley between two mountains).

6. After inspecting every neighbor pair for a given electrode, the lowest qualifying saddle ratio is chosen and, if that ratio is lower than `saddle_ratio_cutoff`, the unit is split. Both children receive new IDs and retain the primary electrode, spike times and original peak amplitudes. If no neighbor has a saddle point that is low enough, the candidate unit remains unchanged.

### Deduplication

7. Once splitting is complete, a sparse cross-correlation is calculated between the spike times on every candidate unit. Within a given `lag_ms` and `jitter_ms` (yes, also tunable in `SortParams()`), if any unit has a peak cross-corr greater than `duplicate_cutoff` (also tunable), we throw out the duplicate with the smaller mean amplitude.

### Export

8. Once sorting is complete,  the final split and deduplicated list of lighthouse units are used to export a set of files that should be familiar to anyone who has used kilosort: `spike_times.npy`, `amplitudes.npy`, `spike_clusters.npy`, `cluster_group.tsv`. 

9. The sorting params, software version, and other details about the run are also saved as `params.json`. See the "Output" section below for more details.

## Tunable Settings

To override any of the default sorting settings, pass your own `params=SortParams(...)`. The binary example above changed the detection threshold from 3 to 4 times the noise estimate.

### Tunable settings for raw data filtering:

- `high_pass_hz=250`: high-pass filter cutoff used with a Butterworth filter and scipy's `sosfiltfilt` to filter the raw data traces.

- `filter_order=2`: Butterworth filter order.

- `subtract_mean=False`: Whether or not to subtract the mean of each raw trace after filtering

### Tunable settings for peak detection:

- `dead_time_ms=1.0`: The amount of dead time required between candidate spikes/peaks on the raw trace. 

### Tunable settings for 1D KDE:

- `threshold_multiplier=3.0`: After calculating the noise sigma for each electrode, we set the noise floor by multiplying sigma by this value. The result sets the lowest amplitude considered for detection. So if sigma is 0.5, the 1d amplitude histogram begins at 1.5.

- `kde_grid_pts=1000`: How many points to use when fitting a KDE to the amplitude histogram.

### Tunable settings for candidate detection:

- `valley_ratio_cutoff=0.25`: An amplitude density is only considered a candidate lighthouse unit if it's separated from its neighboring amplitudes by a valley that is 25% or less of the height of the smaller peak. 

- `valley_prominence=0.002`: Determines the minimum amplitude density that can be considered a 'peak'. The more jagged your amplitude histogram, the higher this number should be so every tiny bump isn't considered a density peak.  This default value has worked well for all of my testing.

### Tunable settings for joint amplitude splitting:

- `smoothing_bandwidth=0.65`: Gaussian standard deviation (in electrode noise units) used to smooth the joint histogram between the primary electrode and each of its neighbors.

- `min_relative_peak_height=0.05`: A peak in the 2d density must exceed 5% of the tallest peak's height to be considered a true 'peak' for comparison.

- `split_min_fraction=0.10`: Each child unit must contain at least 10% of the parent's total spikes to quality for splitting.

- `split_min_spikes=100`: Each child must contain at least 100 spikes to qualify for splitting.

- `saddle_ratio_cutoff=0.5`: The detected saddle density divided by the lower peak's height must be strictly below this value for a parent unit to be split into two child units.

### Tunable settings for deduplication:

- `jitter_ms=0.4`: For a given lag, a spike is considered a match if it occurs within lag ± jitter. This value must be < `dead_time_ms / 2` or else the sorter throws a `ValueError`

- `lag_ms=2.0`: The ± lag used for deduplication cross-correlations.

- `duplicate_cutoff=0.8`: The peak of the sparse cross-corr must be at least this value for two units to be considered duplicates. In other words, 80% of their spike times must match at a given lag (± jitter)

### Tunable runtime settings:

- `memory_fraction=0.5`: By default, Lighthouse uses half the available RAM to decide how many electrodes it can process per 'batch'. Reduce this value for smaller batches or increase it if a single electrode's full trace still throws an `OutOfMemoryError`.
- `max_threads`: Determines how many CPU threads are used for concurrent 1D KDE estimation. This setting defaults to the physical core count when available, or you can set it to 1 for single-core benchmarking.
- `show_progress=True`: Set to `False` to hide the cache and electrode progress bars.

## Output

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

The three arrays align by spike. A spike at a dataset boundary belongs to the new dataset at sample zero. Cluster IDs can have gaps, so it is possible that a given cluster ID has no spikes in `data008` and all its spikes in `data009`. In that case, the unit id will show up in `chunk2/lighthouse/spike_clusters.npy` and `data009/lighthouse/spike_clusters.npy` but not in `data009/lighthouse/spike_clusters.npy`.

Lighthouse Sorter refuses to write into non-empty output folders unless you pass `overwrite=True`. If no units survive, it warns and leaves the folders untouched.

Litke sorting also writes a `chunk2.csv` manifest under `output_path`. Each row contains an input directory name (e.g. 'data008', 'data009') and a sample count, in recording order. Other sorters, such as Kilosort 2.5, can share this manifest. If an existing manifest differs in the names of the datasets, the order of the datasets or the sample counts of each dataset, Lighthouse stops before sorting, even if `overwrite=True`. 

In other words: you can't have a chunk labeled "chunk2" include ['data008', 'data009', and 'data010'] for kilosort and ['data007', 'data008'] for lighthouse. Choose a new chunk name or output directory for a different recording.

## Reusing previous settings

The chunk folder contains `params.json` with software versions, recording metadata and sorting settings. To repeat the Litke example above, reuse the same `data_paths`, `datasets` and `output_path` from that example and create a new SortParams object `from_json()` using the old `params.json`:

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

`SortParams.from_json()` reads only the sorting settings. To recreate the exact same sort, you'll need to supply the recording details and any channel subset again. For binary input, you also have to provide the same coordinate map. 

## Performance

This is a CPU-based sorter. I've used multi-threading and the optional `cache_dir` to speed things up as much as possible, but reading and filtering massive raw files and detecting spikes can only be optimized so much. At this point, using locally available raw data files, a 1-hour long Litke recording from a 512-electrode array takes approximately 40 minutes from start to finish, including creating and deleting the cache file. 

Sorting only a subset of electrodes will speed things up substantially. Currently, there is no option to sort only a subset of samples, but you can work around this by creating a binary file that only includes the samples you want to sort and using the `raw_data_type='Binary'` workflow described above.

## Review before analysis

This is a VERY basic sorter, and its biggest assumption is that an isolated amplitude density (in 2 dimensions) represents an isolated unit and all of its spikes. For some kinds of recordings and some cell types, this assumption is remarkably robust (especially in retina, where cell types tile in a single-layer 'mosaic'), but it's definitely fallible and your mileage will definitely vary.  For the most conservative sorting, decrease both `valley_ratio_cutoff` and `saddle_ratio_cutoff` until you're confident only truly isolated amplitude densities will be sorted out. 

However, two cells with similar amplitudes can occupy a single well-isolated amplitude group, and a mixed spike train can also overlap a cleaner train without meeting the reciprocal deduplication threshold that we use. I definitely suggest you examine the output for refractory violations and possible duplicates before accepting the output wholesale.