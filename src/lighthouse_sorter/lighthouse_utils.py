from pathlib import Path
from warnings import warn
from multiprocessing import cpu_count
from subprocess import run as sp_run

from retinanalysis._config import config

import numpy as np
from scipy.signal import butter, sosfiltfilt
import visionwriter as vw
import visionloader as vl
import bin2py as b2p


def load_raw_metadata(
    exp_name: str,
    datafile: str,
):

    raw_dir = Path(config.RAW_DIR) / exp_name / datafile

    with b2p.PyBinFileReader(str(raw_dir)) as pbfr:
        array_id = pbfr.array_id
        n_electrodes = pbfr.num_electrodes
        n_samples = pbfr.length

    return {
        'array_id': array_id,
        'n_electrodes': n_electrodes,
        'n_samples': n_samples
    }


def load_ttl_data(
    exp_name: str,
    datafiles: str | list[str] | np.ndarray,
):
    raw_dir = Path(config.RAW_DIR) / exp_name

    if isinstance(datafiles, str):
        datafiles = [datafiles]

    datafile_dirs = [raw_dir / datafile for datafile in datafiles]
    total_length = 0
    datafile_starts = []
    datafile_ends = []
    for df_idx, df_dir in enumerate(datafile_dirs):
        datafile_starts.append(total_length)
        with b2p.PyBinFileReader(str(df_dir), datafiles[df_idx]) as pbfr:
            total_length += pbfr.length
        datafile_ends.append(total_length)

    full_ttl = np.ones((total_length,), dtype=np.int16)

    current_sample = 0
    for df_idx, df_dir in enumerate(datafile_dirs):
        with b2p.PyBinFileReader(str(df_dir), datafiles[df_idx]) as pbfr:
            n_samples = pbfr.length
            full_ttl[current_sample:n_samples] = pbfr.get_data_for_electrode(0, 0, n_samples)


    epoch_starts = np.ndarray(
        [idx for idx, val in enumerate(np.diff(full_ttl)) if val < 0]
    )
    epoch_ends = np.ndarray(
        [idx for idx, val in enumerate(np.diff(full_ttl)) if val > 0]
    )

    return {
        'ttl_trace': full_ttl,
        'epoch_starts': epoch_starts,
        'epoch_ends': epoch_ends,
        'datafile_starts': datafile_starts,
        'datafile_ends': datafile_ends,
    }


def load_raw_datafiles(
    exp_name: str,
    datafiles: str | list[str] | np.ndarray,
    electrodes: int | list[int] | np.ndarray,
):

    if isinstance(datafiles, str):
        datafiles = [datafiles]

    raw_dir = Path(config.RAW_DIR) / exp_name
    datafile_dirs = [raw_dir / datafile for datafile in datafiles]

    total_length = 0
    datafile_boundaries = []
    for df_idx, df_dir in enumerate(datafile_dirs):
        datafile_boundaries.append(total_length)
        with b2p.PyBinFileReader(str(df_dir), datafiles[df_idx]) as pbfr:
            total_length += pbfr.length

    if isinstance(electrodes, int):
        electrodes = [electrodes]

    raw_data = np.ones((total_length, len(electrodes)), dtype=np.int16)

    current_sample=0
    total_samples=0
    for e in electrodes:
        for df_idx, df_dir in enumerate(datafile_dirs):
            with b2p.PyBinFileReader(str(df_dir), datafiles[df_idx]) as pbfr:
                n_samples = pbfr.length
                total_samples += n_samples
                raw_data[current_sample:total_samples, e] = pbfr.get_data_for_electrode(e, 0, n_samples)
                current_sample += n_samples

    return raw_data


def get_matches(
    unit_ids: list[int],
    noise_EIs: dict[int, np.ndarray],
    protocol_EIs: dict[int, np.ndarray],
    ei_path: Path,
    datafile: str,
):

    noise_ids = [id for id in noise_EIs]
    protocol_ids = [id for id in protocol_EIs]

    noise_matches = dict()
    protocol_matches = dict()
    for id in unit_ids:
        with vl.EIReader(str(ei_path), datafile) as eir:
            ref_ei = eir.get_ei_for_cell_id(id).ei
            ei_flat = ref_ei.flatten()


        noise_corrs = []
        for _, test_ei in noise_EIs.items():
            noise_corrs.append(np.corrcoef(ei_flat, test_ei.flatten())[0,1])

        max_idx = np.argmax(noise_corrs)
        max_corr = noise_corrs[max_idx]
        match = noise_ids[max_idx]

        noise_matches[id] = (match, max_corr)

        protocol_corrs = []
        for _, test_ei in protocol_EIs.items():
            protocol_corrs.append(np.corrcoef(ei_flat, test_ei.flatten())[0,1])

        max_idx = np.argmax(protocol_corrs)
        max_corr = protocol_corrs[max_idx]
        match = protocol_ids[max_idx]

        protocol_matches[id] = (match, max_corr)


    return noise_matches, protocol_matches

def write_ks_files(
    spike_dict: dict[int, np.ndarray],
    raw_data_path: Path,
    output_path: Path,
    datafile: str,
    array_id: int,
    epoch_starts: np.ndarray,
    n_samples: int,
    overwrite: bool = True,
):

    n_cpus = cpu_count()
    available_cpus = int(n_cpus * 0.8)
    available_cpus = min(available_cpus, len(spike_dict))

    vision_path = config.VISION_PATH

    if not output_path.is_dir():
        output_path.mkdir(parents=True, exist_ok=True)
        (output_path / 'kilosort2.5').mkdir(parents=True, exist_ok=True)

    neurons_file_path = output_path / 'kilosort2.5' / f'{datafile}.neurons'
    ei_file_path = output_path / 'kilosort2.5'/ f'{datafile}.ei'
    globals_file_path = output_path / 'kilosort2.5'/ f'{datafile}.globals'

    if neurons_file_path.is_file() and not overwrite:
        warn(
            f'{neurons_file_path} already exists and overwrite == False'
        )
    else:
        if neurons_file_path.is_file():
            neurons_file_path.unlink()
        with vw.NeuronsFileWriter(str(output_path), datafile) as nfw:
            nfw.write_neuron_file(spike_dict, epoch_starts, n_samples)

    if ei_file_path.is_file() and not overwrite:
        warn(
            f'{ei_file_path} already exists and overwrite == False'
        )
    else:
        if ei_file_path.is_file():
            ei_file_path.unlink()
        sp_run(
            f'java -Xmx8G -cp {vision_path} edu.ucsc.neurobiology.vision.calculations.'
            f'CalculationManager "Electrophysiological Imaging Fast" {str(output_path)} '
            f'{str(raw_data_path)} 0.01 67 133 1000000 {available_cpus}',
            shell=True,
        )


    if globals_file_path.is_file() and not overwrite:
        warn(
            f'{globals_file_path} already exists and overwrite == False'
        )
    else:
        if globals_file_path.is_file():
            globals_file_path.unlink()
        with vw.GlobalsFileWriter(str(output_path), datafile) as gfw:
            gfw.write_simplified_litke_array_globals_file(
                array_id=array_id
                & 0xFFF,
                base_time=0,
                seconds_time=0,
                comment="Kilosort converted",
                dataset_identifier="",
                dformat=0,
                n_samples=n_samples,
            )


def rank_valleys(
    valleys: np.ndarray | list[int],
    density: np.ndarray,

):

    boundary = 0
    nvalleys = len(valleys)
    ranks = []
    for i, v in enumerate(valleys):
        left_peak = np.max(density[boundary:v])
        if i < nvalleys-1:
            right_peak = np.max(density[v:valleys[i+1]])
        else:
            right_peak = np.max(density[v:])

        ratio = density[v] / min(left_peak, right_peak)

        ranks.append(float(np.round(ratio, 4)))
        boundary = v

    return np.array(ranks)



def clean_raw_trace(
    raw_data_trace: np.ndarray,
    order: int = 2,
    highpass_hz: float = 300,
):
    if len(raw_data_trace.shape) == 1:
        mean_trace = np.mean(raw_data_trace).astype(np.int16)
        raw_data_trace -= mean_trace

    else:
        mean_trace = np.mean(raw_data_trace, axis=0).astype(np.int16)
        raw_data_trace -= mean_trace[None, :]

    sos = butter(order, highpass_hz, btype='highpass', fs=20000, output='sos').astype(np.float32) #type: ignore
    data = sosfiltfilt(sos, raw_data_trace.astype(np.float32), axis=0)

    return data.astype(np.int16)
