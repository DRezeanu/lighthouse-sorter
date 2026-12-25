import numpy as np

from lighthouse_sorter.cluster import get_electrode_density
from lighthouse_sorter.records import ElectrodeData


def test_density_skips_electrodes_without_amplitude_variation():
    amplitudes = [[], [5.0], [5.0, 5.0], [4.0, 5.0, 6.0]]
    electrodes = [
        ElectrodeData(index, np.arange(len(values)), np.array(values), 1.0)
        for index, values in enumerate(amplitudes)
    ]
    get_electrode_density(electrodes, max_threads=2)

    assert all(item.amplitude_density is None for item in electrodes[:3])
    assert electrodes[3].amplitude_density is not None


def test_valley_prominence_is_relative_to_each_electrode():
    # Two large populations and two isolated peaks, in different amplitude units.
    values = np.repeat([10., 30., 50., 70.], [2000, 1, 250, 1])
    electrodes = [
        ElectrodeData(index, np.arange(values.size), values * scale, scale)
        for index, scale in enumerate([1, 1000])
    ]
    get_electrode_density(electrodes, valley_prominence=0)
    original = [item.amplitude_density for item in electrodes]
    get_electrode_density(electrodes)

    for item, before in zip(electrodes, original):
        after = item.amplitude_density
        assert len(before.valley_samples) == 3
        np.testing.assert_array_equal(after.valley_samples, before.valley_samples[1:2])
        np.testing.assert_array_equal(after.kde_density, before.kde_density)
