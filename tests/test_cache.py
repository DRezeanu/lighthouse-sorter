from pathlib import Path

import numpy as np
import pytest
from litkeio import LitkeWriter, get_adjacent_electrodes
from litkeio.header import Header

from lighthouse_sorter import sort
from lighthouse_sorter.recording import MEARecording
from lighthouse_sorter.sort import _create_cache


@pytest.fixture
def litke_recording(tmp_path: Path):
    """Eight samples on 512 electrodes, with the second segment starting at 3."""
    # Each (sample, channel) has a unique value across the signed 12-bit range.
    electrodes = np.arange(-2048, 2048, dtype=np.int16).reshape(8, 512)
    frames = np.empty((8, 513), dtype=np.int16)
    frames[:, 0] = 12_000  # Distinct TTL channel, excluded from electrode reads.
    frames[:, 1:] = electrodes

    folders = []
    for index, segment in enumerate((frames[:3], frames[3:]), start=1):
        name = f"data{index:03}"
        header = Header(
            time_base=1,
            seconds=index,
            format=128,
            comment="test",
            num_electrodes=513,  # Litke headers count TTL.
            array_id=504,
            sample_rate=20_000,
            dataset_id=name,
            n_samples=len(segment),
            header_length=0,  # Recomputed by LitkeWriter.
            trigger_v2=bytes(16),
        )
        with LitkeWriter(header, tmp_path, name) as writer:
            writer.write_samples(segment)
        folders.append(tmp_path / name)

    return MEARecording.from_litke(folders)


@pytest.mark.parametrize(
    'channels',
    [
        list(range(512)),
        list(range(0, 512, 2)),
        list(range(1, 512, 2)),
        [2, 7, 12],
    ],
)
def test_cached_recording(
    litke_recording: MEARecording,
    channels: list[int],
    tmp_path: Path,
):
    litke_data = litke_recording.get_data(channels)
    cache = _create_cache(
        litke_recording, channels, tmp_path / "cache.bin", show_progress=False
    )
    np.testing.assert_array_equal(cache, litke_data, strict=True)
    assert cache.strides[0] == cache.itemsize


@pytest.mark.parametrize("show_progress", [True, False])
def test_cache_progress(litke_recording, tmp_path, capsys, show_progress):
    _create_cache(
        litke_recording, [2, 7], tmp_path / "cache.bin", show_progress=show_progress
    )
    assert ("Exporting cache" in capsys.readouterr().err) == show_progress


def test_subset_cache(litke_recording, tmp_path, monkeypatch):
    # First batch has gaps in the cache, second batch is contiguous.
    channels = [2, 7, 12, 13]
    electrodes = [3, 8, 13, 14]
    expected = set(electrodes)
    for group in get_adjacent_electrodes(504, electrodes, radius=1):
        expected.update(group)
    cached = sort._litke_cache_channels(litke_recording, channels)
    assert litke_recording.electrode_ids[cached].tolist() == sorted(expected)

    batches = []

    def capture_batch(raw_data, **kwargs):
        batches.append(raw_data.copy())
        if len(batches) == 2:
            raise RuntimeError("stop after second read")
        return raw_data

    monkeypatch.setattr(sort, "_get_channels_per_chunk", lambda **kwargs: 2)
    monkeypatch.setattr(sort, "highpass_filter", capture_batch)
    monkeypatch.setattr(sort, "detect_peaks", lambda **kwargs: [])
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    with pytest.raises(RuntimeError, match="stop after second read"):
        sort.run_lighthouse(
            [tmp_path / "data001", tmp_path / "data002"],
            "chunk", ["data001", "data002"], "Litke", tmp_path,
            channels=channels, cache_dir=scratch, show_progress=False,
        )
    assert not list(scratch.iterdir())
    np.testing.assert_array_equal(
        np.column_stack(batches), litke_recording.get_data(channels), strict=True
    )
