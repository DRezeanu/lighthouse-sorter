from dataclasses import dataclass
import pickle
from warnings import warn
from os import replace
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from scipy.stats import gaussian_kde
from scipy.signal import find_peaks

from retinanalysis._config import config
from retinanalysis.classes.mea_pipeline import create_mea_pipeline
from retinanalysis.classes.response import MEAResponseBlock
import bin2py as b2p

from utils.lighthouse_utils import (
    clean_raw_trace,
    get_matches,
    rank_valleys,
    write_ks_files,
)
from utils.defocus_utils import sort_defocus_datafiles


SAMPLE_RATE = 20_000
PEAK_PROMINENCE = 0.002
N_ELECTRODES = 512

@dataclass(slots=True, frozen=True)
class LH_Exp_Data:
    # Experiment name (i.e. 20260810C)
    exp_name: str

    # Datafile name (i.e. data000 or [data000, data001])
    datafile: str | list[str]

    # Unit Ids assigned by lighthouse analysis
    unit_ids: list[int]

    # Electrode dict, dictionary that tracks unit_id:source electrode
    electrode_dict: dict[int, int]

    # Protocol matches dict[unit_id, (protocol_id, correlation)]
    protocol_matches: dict[int, tuple[int, float]]

    # Noise matches dict[unit_id, (noise_id, correlation)]
    noise_matches: dict[int, tuple[int, float]]         

    # Cutoff dict dict[electrode_num, list[boundary_values]]
    boundaries: dict[int, list[float]]

    # Quality ranking for each boundary, dict[electrode_num, list[0-1 ranking]]
    quality: dict[int, list[float]]

    # Amplitude data for each electrode
    amplitudes: dict[int, np.ndarray]

    # Detected Peaks between noise threshold and max amplitude dict[electrod_num, peak_idx]
    peaks: dict[int, float]

    # KDE Density Fit
    density: dict[int, np.ndarray]

    # Unit Mean dict
    unit_means: dict[int, float]

    # Spike Dict:
    spike_dict: dict[int, np.ndarray]

    # Epoch Starts
    epoch_starts: np.ndarray

    # Epoch Ends
    epoch_ends: np.ndarray

    # Electrode map numpy array saved from VCD
    electrode_map: np.ndarray


def run_lighthouse_pipeline(
    exp_name: str,
    datafile: str,
    electrodes: list[int] | np.ndarray | None = None,
    boundary_cutoff: float = 0.3,
    highpass_hz: float = 300,
    overwrite_ks_files: bool = True,
):

    raw_data_path = Path(config.RAW_DIR) / exp_name / datafile

    # Get best chunk for exp and datafile
    home_dir = Path.home()
    group_idx = None 
    defocus_data = pd.read_parquet(
        home_dir / 'UW/core_repositories/Defocus-Analysis/data/defocus_data.parquet'
    )

    _mask = defocus_data['exp_name'] == exp_name
    defocus_data = defocus_data.loc[_mask]
    _df_list = [list(_df) for _df in defocus_data['datafiles']]
    _mask = [any(_df == datafile for _df in _lsdf) for _lsdf in _df_list]
    defocus_data = defocus_data.loc[_mask]
    if len(defocus_data) == 0:
        warn(
            f'Could not get a defocus group index for {exp_name} {datafile}.'
        )
    else:
        group_idx = defocus_data['group_idx'].item()

    if group_idx is None:
        best_chunk = None
    else:
        _best_chunks = pickle.load(
            open(home_dir / 'UW/core_repositories/Defocus-Analysis/data/best_chunks.pkl', 'rb')
        )
        best_chunk = _best_chunks[exp_name][group_idx]

    pipe = create_mea_pipeline(exp_name, datafile, analysis_chunk_name = best_chunk, verbose=False)
    resp = pipe.resp
    analysis_chunk = pipe.analysis_chunk

    assert isinstance(resp, MEAResponseBlock)

    resp_vcd = resp.vcd 
    resp_EIs = resp.d_EIs
    analysis_EIs = analysis_chunk.d_EIs
    electrode_map = resp_vcd.get_electrode_map()
    

    if not raw_data_path.is_dir():
        raise NotADirectoryError(
            f'{raw_data_path} not found.'
        )

    if electrodes is None:
        electrodes = np.arange(1, N_ELECTRODES+1)

    with b2p.PyBinFileReader(str(raw_data_path), chunk_samples = 100000) as pbfr:
        n_samples = pbfr.length
        array_id = pbfr.array_id
        ttl = pbfr.get_data_for_electrode(0, 0, n_samples)

    epoch_starts = np.array(
        [idx for idx , val in enumerate(np.diff(ttl)) if val < 0]
    )

    epoch_ends = np.array(
        [idx for idx , val in enumerate(np.diff(ttl)) if val > 0]
    )


    peaks_dict = dict()
    amplitude_dict = dict()
    density_dict = dict()
    cutoff_dict = dict()
    ranks_dict = dict()

    current_id = 1
    unit_ids = []
    spike_dict = dict()
    unit_mean_dict = dict()
    electrode_dict = dict()
    for e in tqdm(electrodes, desc='Processing electrode'):
        with b2p.PyBinFileReader(str(raw_data_path)) as pbfr:
            e_data = pbfr.get_data_for_electrode(e, 0, n_samples)
            e_data = clean_raw_trace(
                raw_data_trace=e_data,
                order=2,
                highpass_hz = highpass_hz,
            )

        noise_sigma = np.median(abs(e_data)) / 0.6745
        k = 3.5
        threshold = float(k * noise_sigma)

        dead_time_s = 0.001
        dead_time_samples = dead_time_s*SAMPLE_RATE
        peaks, _ = find_peaks(
            x=-e_data,
            height=threshold,
            distance=dead_time_samples,
        )

        amplitudes = np.abs(e_data[peaks])
        kde = gaussian_kde(amplitudes, bw_method='scott')
        grid = np.linspace(np.min(amplitudes), np.max(amplitudes), 1000)
        density = kde(grid)
        density_norm = density / density.max()

        valleys, _ = find_peaks(-density_norm, prominence=PEAK_PROMINENCE)

        cutoffs = grid[valleys]
        labels = np.digitize(amplitudes, cutoffs)
        ranks = rank_valleys(valleys, density_norm)

        if len(ranks) == 0:
            continue

        for r_idx, r in enumerate(ranks):
            if r < boundary_cutoff:
                unit_ids.append(current_id)

                spike_time_samples = peaks[labels == r_idx+1]
                unit_mean_dict[current_id] = np.mean(amplitudes[labels == r_idx+1])

                spike_dict[current_id] = spike_time_samples
                electrode_dict[current_id] = e
                current_id += 1

        if any(r < boundary_cutoff for r in ranks):
            ranks_dict[e] = ranks
            peaks_dict[e] = peaks
            amplitude_dict[e] = amplitudes
            density_dict[e] = density_norm
            cutoff_dict[e] = cutoffs
        else:
            continue

    output_path = Path('/media/drezeanu/MEA_SSD/lighthouse/data/sorted') / exp_name / datafile

    write_ks_files(
        spike_dict=spike_dict,
        raw_data_path=raw_data_path,
        array_id=array_id,
        output_path=output_path,
        n_samples=n_samples,
        datafile=datafile,
        epoch_starts=epoch_starts,
        overwrite=overwrite_ks_files,
    )

    noise_matches, protocol_matches = get_matches(
        unit_ids=unit_ids,
        noise_EIs=analysis_EIs,
        protocol_EIs=resp_EIs,
        ei_path=output_path,
        datafile=datafile,
    )

    ei_file_path = output_path / f'{datafile}.ei'
    neurons_file_path = output_path / f'{datafile}.neurons'
    globals_file_path = output_path / f'{datafile}.globals'

    if ei_file_path.is_file():
        ei_out_path = output_path / 'kilosort2.5' / f'{datafile}.ei'
        replace(ei_file_path, ei_out_path)

    if neurons_file_path.is_file():
        neurons_out_path = output_path / 'kilosort2.5' / f'{datafile}.neurons'
        replace(neurons_file_path, neurons_out_path)

    if globals_file_path.is_file():
        globals_out_path = output_path / 'kilosort2.5' / f'{datafile}.globals'
        replace(globals_file_path, globals_out_path)

    return LH_Exp_Data(
        exp_name=exp_name,
        datafile=datafile,
        unit_ids=unit_ids,
        protocol_matches=protocol_matches,
        noise_matches=noise_matches,
        amplitudes=amplitude_dict,
        boundaries=cutoff_dict,
        quality=ranks_dict,
        peaks=peaks_dict,
        density=density_dict,
        electrode_dict=electrode_dict,
        electrode_map=electrode_map,
        epoch_starts=epoch_starts,
        epoch_ends=epoch_ends,
        unit_means=unit_mean_dict,
        spike_dict=spike_dict,
    )

