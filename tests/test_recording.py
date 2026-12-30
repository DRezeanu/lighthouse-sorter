import numpy as np
import pytest

from lighthouse_sorter.recording import MEARecording


def test_binary_neighbors_use_full_map(tmp_path):
    # Median pitch is 10. Include the gap of 12 and exclude the gap of 13.
    coordinates = np.array([[0, 0], [10, 0], [20, 0], [32, 0], [45, 0]])
    path = tmp_path / 'synthetic.bin'
    np.zeros(5, dtype=np.int16).tofile(path)
    recording = MEARecording.from_binary(path, 20_000, 5, coordinates)

    assert recording.get_adjacent_electrodes([4, 2, 0, 2]) == [[], [1, 3], [1], [1, 3]]
    assert recording.get_adjacent_electrodes([]) == []
    with pytest.raises(ValueError, match='electrode ID'):
        recording.get_adjacent_electrodes([-1])


def test_single_binary_electrode_has_no_neighbors(tmp_path):
    path = tmp_path / 'synthetic.bin'
    np.zeros(1, dtype=np.int16).tofile(path)
    recording = MEARecording.from_binary(path, 20_000, 1, np.array([[0, 0]]))
    assert recording.get_adjacent_electrodes([0]) == [[]]
