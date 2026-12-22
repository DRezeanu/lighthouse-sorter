"""Shared paths and ordered segment lengths for local defocus validation."""

import csv
from pathlib import Path

SSD = Path("/media/drezeanu/MEA_SSD")
RAW = Path("/media/drezeanu/RawData/data/raw")
KS = SSD / "mea_ssd/data/sorted"
OUTPUT = SSD / "lighthouse/data/sorted"
CHUNK = "defocus"
SORTER = "lighthouse"


def segments(experiment):
    with (KS / experiment / "defocus.csv").open() as source:
        return [(Path(path).name, int(length)) for path, length in csv.reader(source)]
