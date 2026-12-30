import numpy as np

from lighthouse_sorter.joint_density import run_2d_lighthouse
from lighthouse_sorter.records import LighthouseUnit, SortParams


def test_split_preserves_primary_events_and_retires_parent_id():
    times = np.arange(300) * 25
    amplitudes = np.linspace(10, 10.5, len(times))
    parent = LighthouseUnit(4, 1, times, amplitudes)
    other = LighthouseUnit(9, 2, times[:3], amplitudes[:3])
    # Only the neighbor separates even and odd events.
    neighbor = np.tile([1.0, 8.0], 150)
    params = SortParams()
    units = run_2d_lighthouse(
        [parent, other],
        noise_by_electrode={1: 2.0, 2: 1.0},
        neighbor_amplitudes={4: {2: neighbor}},
        smoothing_bandwidth=params.smoothing_bandwidth,
        min_relative_peak_height=params.min_relative_peak_height,
        split_min_fraction=params.split_min_fraction,
        split_min_spikes=params.split_min_spikes,
        saddle_ratio_cutoff=params.saddle_ratio_cutoff,
    )

    assert sorted(unit.unit_id for unit in units) == [9, 10, 11]
    children = [unit for unit in units if unit.unit_id != 9]
    children.sort(key=lambda unit: unit.spike_times[0])
    for offset, child in enumerate(children):
        assert child.electrode_id == parent.electrode_id
        np.testing.assert_array_equal(child.spike_times, times[offset::2])
        np.testing.assert_array_equal(child.spike_amplitudes, amplitudes[offset::2])
