import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from lighthouse_sorter import SortParams, run_lighthouse, sort
from lighthouse_sorter.records import LighthouseUnit


@pytest.fixture
def recording(monkeypatch):
    recording = Mock(
        n_samples=3000,
        n_electrodes=1,
        dtype=np.int16,
        sample_rate=20_000,
        segment_starts=(0, 1000, 2000),
        electrode_ids=np.array([1]),
    )
    recording.get_data.return_value = np.zeros((3000, 1), dtype=np.int16)
    monkeypatch.setattr(sort, '_load_mea_recording', lambda **kwargs: recording)
    # Supply noise for the planted units and leave them unsplit for export.
    peaks = [Mock(electrode_id=number, noise_sigma=1.0) for number in (0, 1, 2)]
    monkeypatch.setattr(sort, 'detect_peaks', lambda **kwargs: peaks)
    monkeypatch.setattr(sort, '_get_neighbor_amplitudes', lambda **kwargs: {})
    monkeypatch.setattr(sort, 'get_electrode_density', lambda **kwargs: None)
    return recording


def test_segment_export_and_overwrite(tmp_path, recording, monkeypatch):
    units = [
        LighthouseUnit(4, 1, np.array([1000, 1900]), np.array([30., 40.])),
        LighthouseUnit(1, 2, np.array([0, 800]), np.array([10., 20.])),
    ]
    monkeypatch.setattr(sort, 'get_lighthouse_units', lambda **kwargs: units)
    paths = ['raw/data001', 'raw/data002', 'raw/data003']
    names = ['first', 'second', 'empty']
    args = (paths, 'chunk', names, 'Litke', tmp_path)
    last_folder = tmp_path / 'empty' / 'lighthouse'
    last_folder.mkdir(parents=True)
    marker = last_folder / 'notes.txt'
    marker.write_text('keep')

    with pytest.raises(FileExistsError, match='overwrite'):
        run_lighthouse(*args, show_progress=False)
    recording.get_data.assert_not_called()
    assert not (tmp_path / 'chunk').exists()

    params = SortParams(
        threshold_multiplier=4.0,
        smoothing_bandwidth=0.75,
        min_relative_peak_height=0.08,
        split_min_fraction=0.15,
        split_min_spikes=125,
        saddle_ratio_cutoff=0.4,
    )
    run_lighthouse(*args, params=params, overwrite=True, show_progress=False)
    manifest = tmp_path / 'chunk.csv'
    assert manifest.read_text() == 'data001,1000\ndata002,1000\ndata003,1000\n'
    path = tmp_path / 'chunk' / 'lighthouse' / 'params.json'
    assert SortParams.from_json(path) == params
    record = json.loads(path.read_text())
    assert record['recording']['channels'] is None
    expected_paths = [str(Path.cwd() / source) for source in paths]
    assert record['recording']['data_path'] == expected_paths
    assert record['recording']['dataset_names'] == names
    for name in names:
        assert not (tmp_path / name / 'lighthouse' / 'params.json').exists()
    assert marker.read_text() == 'keep'
    for name, times, clusters, amplitudes in [
        ('chunk', [0, 800, 1000, 1900], [1, 1, 4, 4], [10, 20, 30, 40]),
        ('first', [0, 800], [1, 1], [10, 20]),
        ('second', [0, 900], [4, 4], [30, 40]),
        ('empty', [], [], []),
    ]:
        folder = tmp_path / name / 'lighthouse'
        for filename, expected, dtype in [
            ('spike_times.npy', times, np.int64),
            ('spike_clusters.npy', clusters, np.int32),
            ('amplitudes.npy', amplitudes, np.float32),
        ]:
            values = np.load(folder / filename)
            assert values.dtype == dtype
            np.testing.assert_array_equal(values, expected)
        labels = (folder / 'cluster_group.tsv').read_text()
        assert labels == 'cluster_id\tKSLabel\n1\tgood\n4\tgood\n'

    # Quoting and line endings may differ between sorters.
    original = b'"data001",1000\ndata002,1000\ndata003,1000\n'
    manifest.write_bytes(original)
    run_lighthouse(*args, overwrite=True, show_progress=False)
    assert manifest.read_bytes() == original


@pytest.mark.parametrize('rows', [
    'a,1000\nb,1000\nd,1000\n',
    'b,1000\na,1000\nc,1000\n',
    'a,1000\nb,1001\nc,1000\n',
])
def test_conflicting_manifest_stops_before_sort(tmp_path, recording, rows):
    manifest = tmp_path / 'chunk.csv'
    manifest.write_text(rows)
    names = ['a', 'b', 'c']
    with pytest.raises(ValueError, match='chunk.csv'):
        run_lighthouse(names, 'chunk', names, 'Litke', tmp_path, overwrite=True)
    recording.get_data.assert_not_called()
    assert manifest.read_text() == rows
    assert not (tmp_path / 'chunk').exists()


def test_binary_params_only(tmp_path, recording, monkeypatch):
    unit = LighthouseUnit(0, 0, np.array([1000]), np.array([30.]))
    monkeypatch.setattr(sort, 'get_lighthouse_units', lambda **kwargs: [unit])
    run_lighthouse(
        'input.bin', 'chunk', ['a', 'b', 'c'], 'Binary', tmp_path,
        channels=[np.int64(0)], show_progress=False,
    )
    assert not (tmp_path / 'chunk.csv').exists()
    path = tmp_path / 'chunk' / 'lighthouse' / 'params.json'
    record = json.loads(path.read_text())
    assert record['recording']['channels'] == [0]
    assert record['recording']['segment_starts'] == [0, 1000, 2000]
    assert SortParams.from_json(path) == SortParams()


def test_no_units_skips_export(tmp_path, recording, monkeypatch):
    monkeypatch.setattr(sort, 'get_lighthouse_units', lambda **kwargs: [])
    with pytest.warns(UserWarning, match='No lighthouse units'):
        run_lighthouse(
            ['a', 'b', 'c'], 'chunk', ['first', 'second', 'third'], 'Litke', tmp_path,
            show_progress=False,
        )
    assert not any(tmp_path.iterdir())
