from itertools import pairwise
from pathlib import Path
import numbers

import numpy as np
from numpy.typing import DTypeLike

from litkeio import LitkeReader, get_electrode_coordinates
from litkeio import get_adjacent_electrodes as get_litke_neighbors
from litkeio.unpack import validate_and_sort_channels
from scipy.spatial.distance import cdist

class MEARecording:

    def __init__(
        self,
        reader: np.memmap | LitkeReader,
        sample_rate: int,
        n_samples: int,
        electrode_ids: np.ndarray,
        electrode_coordinates: np.ndarray,
        segment_starts: tuple[int, ...] = (0,),
        dtype: DTypeLike = np.int16,
    ):
        self.electrode_ids = electrode_ids
        self.n_electrodes = len(electrode_ids)
        self.reader = reader
        self.sample_rate = sample_rate
        self.n_samples = n_samples
        self.dtype = dtype

        if not segment_starts or segment_starts[0] != 0:
            raise ValueError('The first segment must start at sample zero.')

        boundaries = (*segment_starts, n_samples)
        if any(start >= stop for start, stop in pairwise(boundaries)):
            raise ValueError(
                'Segment starts must be strictly increasing and less than n_samples.'
            )
        self.segment_starts = segment_starts

        if electrode_coordinates.shape != (self.n_electrodes, 2):
            raise ValueError(
                'Expected electrode coordinates to have shape '
                f'({self.n_electrodes}, 2). Got {electrode_coordinates.shape} instead.'
            )

        self.electrode_coordinates = electrode_coordinates

    def get_adjacent_electrodes(self, electrodes: list[int]) -> list[list[int]]:
        """Return sorted first-ring electrode IDs in request order.

        IDs are one-based for Litke and zero-based for binary recordings.
        Binary maps assume a regular array. Estimate pitch from all recorded
        sites, including those outside the requested subset.
        """
        if len(electrodes) == 0:
            return []

        if isinstance(self.reader, LitkeReader):
            return get_litke_neighbors(
                array_id=self.reader.array_id, electrodes=electrodes, radius=1
            )

        for electrode in electrodes:
            if (
                isinstance(electrode, bool)
                or not isinstance(electrode, numbers.Integral)
                or not 0 <= electrode < self.n_electrodes
            ):
                raise ValueError(f'Invalid binary electrode ID: {electrode!r}.')

        coordinates = self.electrode_coordinates
        if not np.isfinite(coordinates).all():
            raise ValueError('Binary electrode coordinates must be finite.')

        distances = cdist(coordinates, coordinates)
        # Exclude self and coincident sites from both pitch and adjacency.
        distances[distances == 0] = np.inf
        pitch = np.median(distances.min(axis=1))
        if not np.isfinite(pitch):
            return [[] for _ in electrodes]

        cutoff = 1.2 * pitch
        return [
            np.flatnonzero(distances[electrode] <= cutoff).tolist()
            for electrode in electrodes
        ]

    def get_data(
        self,
        channels: list[int],
        start_sample_num: int = 0,
        num_samples: int | None = None
    ) -> np.ndarray:

        if num_samples is None:
            num_samples=self.n_samples - start_sample_num

        channels = validate_and_sort_channels(channels)

        self._validate_samples_and_channels(channels, start_sample_num, num_samples)
        channels = list(self.electrode_ids[channels])

        if isinstance(self.reader, LitkeReader):
            return self.reader.get_data(
                start_sample_num=start_sample_num,
                num_samples=num_samples,
                channels=channels,
            )
        else:
            end_sample_num = start_sample_num + num_samples
            if end_sample_num > self.n_samples:
                raise IndexError(
                    f'Binary file is only {self.n_samples} long. '
                    f'Requested read goes from {start_sample_num} to {end_sample_num}.'
                )

            return self.reader[start_sample_num:end_sample_num, channels]

    @classmethod
    def from_litke(
        cls,
        data_path: str | Path | list[str] | list[Path]
    ) -> "MEARecording":

        reader = LitkeReader(data_path)
        sample_rate = reader.header.sample_rate
        n_samples = reader.length
        electrode_coordinates = get_electrode_coordinates(
            reader.array_id,
            num_electrodes=reader.num_electrodes,
        )
        segment_starts = tuple(reader.segment_starts)
        n_electrodes = reader.num_electrodes
        electrode_ids = np.arange(1, n_electrodes+1)

        return cls(
            reader=reader,
            sample_rate=sample_rate,
            n_samples=n_samples,
            electrode_ids=electrode_ids,
            electrode_coordinates=electrode_coordinates,
            segment_starts=segment_starts,
            dtype=np.int16,
        )

    @classmethod
    def from_binary(
        cls,
        data_path: str | Path,
        sample_rate: int,
        n_channels: int,
        electrode_coordinates: np.ndarray,
        segment_starts: tuple[int, ...] = (0,),
        dtype: DTypeLike = np.int16,
    ) -> "MEARecording":

        # Cast to Path (in case user provided string)
        data_path = Path(data_path)

        if not data_path.is_file():
            raise FileNotFoundError(
                f'Could not find {data_path}.'
            )

        data_size = data_path.stat().st_size 
        bytes_per_frame = n_channels * np.dtype(dtype).itemsize
        n_samples, remainder = divmod(data_size, bytes_per_frame)

        if remainder != 0:
            raise ValueError(
                "File size, n_channels and dtype don't match. "
                "Expected file_size / (n_channels * bytes_per_sample_per_channel) to "
                f"equal an integer. Got {remainder} extra bytes."
            )

        n_samples = int(n_samples)
        reader = np.memmap(
            data_path,
            dtype=dtype,
            mode='r',
            shape=(n_samples, n_channels)
        )

        electrode_ids = np.arange(0, n_channels)

        return cls(
            reader=reader,
            sample_rate=sample_rate,
            n_samples=n_samples,
            electrode_ids=electrode_ids,
            electrode_coordinates=electrode_coordinates,
            segment_starts=segment_starts,
            dtype=dtype,
        )

    def _validate_samples_and_channels(
        self,
        channels: list[int],
        start_sample_num: int,
        num_samples: int,
    ):

        if any(c < 0 for c in channels):
            raise ValueError(
                'Channel list includes negative values.'
            )

        if not isinstance(start_sample_num, numbers.Integral) or start_sample_num < 0:
            raise ValueError(
                f'start_sample_num must be a non-negative integer. Got {start_sample_num}'
            )

        if not isinstance(num_samples, numbers.Integral) or num_samples < 0:
            raise ValueError(
                f'num_samples must be a non-negative integer. Got {num_samples}.'

            )

