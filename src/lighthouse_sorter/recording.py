from dataclasses import dataclass
from typing import Literal

import numpy as np

from litkeio import LitkeReader

@dataclass(slots=True, frozen=True)
class MEARecording:
    reader: np.memmap | LitkeReader
    data_type: Literal['Raw', 'Litke']
    n_samples: int
    sample_rate: int            # sample rate of recording
    chunk_name: str             # name of sorting chunk
    datasets: list[str]         # name of included datasets
    dataset_seams: list[int]    # list of dataset seams
    electrode_ids: list[int]    # column to electrode mapping

    
