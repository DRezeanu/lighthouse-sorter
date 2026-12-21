from unittest.mock import Mock

import numpy as np
import pytest

from lighthouse_sorter import run_lighthouse, sort
from lighthouse_sorter.records import LighthouseUnit


@pytest.fixture
def recording(monkeypatch):
    recording = Mock(
        n_samples=3000,
        n_electrodes=1,
        sample_rate=20_000,
        segment_starts=(0, 1000, 2000),
        electrode_ids=np.array([1]),
    )
    recording.get_data.return_value = np.zeros((3000, 1), dtype=np.int16)
    monkeypatch.setattr(sort, '_load_mea_recording', lambda **kwargs: recording)
    monkeypatch.setattr(sort, 'get_electrode_density', lambda **kwargs: None)
    return recording


def test_segment_export_and_overwrite(tmp_path, recording, monkeypatch):
    units = [
        LighthouseUnit(4, 1, np.array([1000, 1900]), np.array([30., 40.])),
        LighthouseUnit(1, 2, np.array([0, 800]), np.array([10., 20.])),
    ]
    monkeypatch.setattr(sort, 'get_lighthouse_units', lambda **kwargs: units)
    args = ('synthetic', 'chunk', ['first', 'second', 'empty'], 'Litke', tmp_path)
    last_folder = tmp_path / 'empty' / 'lighthouse'
    last_folder.mkdir(parents=True)
    marker = last_folder / 'notes.txt'
    marker.write_text('keep')

    with pytest.raises(FileExistsError, match='overwrite'):
        run_lighthouse(*args, show_progress=False)
    recording.get_data.assert_not_called()
    assert not (tmp_path / 'chunk').exists()

    run_lighthouse(*args, overwrite=True, show_progress=False)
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


def test_no_units_skips_export(tmp_path, recording, monkeypatch):
    monkeypatch.setattr(sort, 'get_lighthouse_units', lambda **kwargs: [])
    with pytest.warns(UserWarning, match='No lighthouse units'):
        run_lighthouse(
            'synthetic', 'chunk', ['first', 'second', 'third'], 'Litke', tmp_path,
            show_progress=False,
        )
    assert not any(tmp_path.iterdir())
