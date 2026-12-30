from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.signal import periodogram

from lighthouse_sorter import SortParams, run_lighthouse, sort
from lighthouse_sorter.detection import highpass_filter


SAMPLE_RATE = 20_000
# A 20 s fixture gave too few peaks for the lower KDE valley to pass.
N_SAMPLES = 60 * SAMPLE_RATE
BOUNDARY = N_SAMPLES // 2


def synthetic_background(rng):
    """Match the pooled one-sided spectrum with independent random phases."""
    measured = np.loadtxt(Path(__file__).with_name('pooled_psd.txt'))
    frequencies = np.fft.rfftfreq(N_SAMPLES, 1 / SAMPLE_RATE)
    # Welch halves the endpoint bins relative to the interior bins.
    measured[[0, -1]] *= 2
    target = np.interp(frequencies, np.arange(len(measured)) * 5, measured)
    target[[0, -1]] = 0  # Omit DC and Nyquist.
    magnitude = np.sqrt(target * SAMPLE_RATE * N_SAMPLES / 2)
    phases = rng.uniform(0, 2 * np.pi, size=(len(target), 3))
    noise = np.fft.irfft(magnitude[:, None] * np.exp(1j * phases), axis=0)

    _, power = periodogram(noise, fs=SAMPLE_RATE, axis=0)
    for spectrum in power.T:
        np.testing.assert_allclose(spectrum, target, atol=1e-12)
    return noise


def planted_recording(rng):
    data = synthetic_background(rng)
    # Two distinct modes on electrode 0. Keep their spikes well separated.
    slots = np.arange(1000, N_SAMPLES, 1000)
    rng.shuffle(slots)
    weak, strong = map(np.sort, np.array_split(slots, 2))
    delayed = strong + 10 + rng.integers(-4, 5, size=len(strong))
    independent = np.arange(1000, N_SAMPLES, 2000)
    independent += rng.integers(-900, 901, len(independent))

    offsets = np.arange(-12, 13)
    waveform = -np.exp(-0.5 * (offsets / 1.5) ** 2)
    for channel, times, amplitude in [
        (0, weak, 500),
        (0, strong, 1050),
        (1, delayed, 600),
        (2, independent, 750),
    ]:
        data[times[:, None] + offsets, channel] += amplitude * waveform

    return np.rint(data).astype(np.int16), [weak, strong, delayed, independent]


def load_output(root, name):
    folder = root / name / 'lighthouse'
    return tuple(
        np.load(folder / filename)
        for filename in ('spike_times.npy', 'spike_clusters.npy', 'amplitudes.npy')
    )


def test_binary_subset_splits_using_unselected_channel_zero(tmp_path):
    data, trains = planted_recording(np.random.default_rng(42))
    times = trains[3]
    # Channel 1 has a single amplitude mode. Only channel 0 distinguishes
    # the two groups, and its own delayed spikes must never seed units.
    data[times[::2], 1] -= 600
    path = tmp_path / 'subset.bin'
    data[:, 1:].tofile(path)

    def run(output, params):
        run_lighthouse(
            path, 'chunk', ['first'], 'Binary', output, channels=[1],
            sample_rate=SAMPLE_RATE, n_channels=2,
            electrode_coordinates=np.array([[0, 0], [60, 0]]),
            params=params, show_progress=False,
        )
        return load_output(output, 'chunk')

    exported, clusters, _ = run(tmp_path / 'default', SortParams())
    np.testing.assert_array_equal(exported, times)
    assert len(np.unique(clusters)) == 2
    np.testing.assert_array_equal(exported[clusters == clusters[0]], times[::2])

    # Require one more spike than either planted child contains.
    params = SortParams(split_min_spikes=len(times) // 2 + 1)
    exported, clusters, _ = run(tmp_path / 'unsplit', params)
    np.testing.assert_array_equal(exported, times)
    assert len(np.unique(clusters)) == 1


def test_sort_planted_spikes(tmp_path, monkeypatch):
    data, trains = planted_recording(np.random.default_rng(42))
    path = tmp_path / 'synthetic.bin'
    data.tofile(path)

    def run(output, channels=None, max_threads=None):
        run_lighthouse(
            path, 'chunk', ['first', 'second'], 'Binary', output, channels,
            sample_rate=SAMPLE_RATE,
            n_channels=3,
            electrode_coordinates=np.array([[0, 0], [60, 0], [120, 0]]),
            segment_starts=(0, BOUNDARY),
            max_threads=max_threads,
            show_progress=False,
        )
        return load_output(output, 'chunk')

    # Confirm the delayed copy is detectable before testing its removal.
    copy_times, _, _ = run(tmp_path / 'copy', channels=[1])
    np.testing.assert_array_equal(copy_times, trains[2])

    # Control only the reported RAM. All processing uses the real pipeline.
    memory = SimpleNamespace(available=2**30)
    monkeypatch.setattr(sort, 'virtual_memory', lambda: memory)
    output = tmp_path / 'together'
    monkeypatch.setattr(sort, 'cpu_count', lambda logical: 2)
    chunk = run(output)
    serial = run(tmp_path / 'serial', max_threads=1)
    for threaded, reference in zip(chunk, serial):
        np.testing.assert_array_equal(threaded, reference)
    times, clusters, amplitudes = chunk
    assert np.all(np.diff(times) >= 0)
    np.testing.assert_array_equal(np.unique(clusters), [0, 1, 3])
    filtered = highpass_filter(data, SAMPLE_RATE)
    for unit_id, channel in [(0, 0), (1, 0), (3, 2)]:
        selected = clusters == unit_id
        expected = trains[unit_id]
        np.testing.assert_array_equal(times[selected], expected)
        expected_amplitudes = -filtered[expected, channel]
        np.testing.assert_array_equal(amplitudes[selected], expected_amplitudes)

    first = load_output(output, 'first')
    second = load_output(output, 'second')
    assert first[0][-1] < BOUNDARY
    assert second[0][0] == 0
    second = (second[0] + BOUNDARY, second[1], second[2])
    for combined, left, right in zip(chunk, first, second):
        np.testing.assert_array_equal(np.concatenate([left, right]), combined)

    # At the default 50% memory fraction this fits just one electrode.
    memory.available = 2 * 32 * N_SAMPLES
    separate = run(tmp_path / 'separate')
    for combined, individual in zip(chunk, separate):
        np.testing.assert_array_equal(individual, combined)
