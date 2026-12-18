import numpy as np

from lighthouse_sorter.cluster import _coincidence_fraction, deduplicate_clusters
from lighthouse_sorter.records import LighthouseUnit


def make_unit(unit_id, times, amplitude):
    return LighthouseUnit(unit_id, unit_id, times, np.full(len(times), amplitude))


def test_sparse_matches_repeated_searchsorted():
    times = np.arange(100, 2100, 200)
    # At 20 kHz the lag range is ±40 samples and the jitter is ±8.
    for offsets in (10, 48, 49, np.arange(-45, 55, 10)):
        partner = times + offsets
        reference = max(
            _coincidence_fraction(times, partner, 8, lag)
            for lag in range(-40, 41)
        )
        units = [make_unit(1, times, 2), make_unit(0, partner, 5)]
        for cutoff in (0.2, reference, np.nextafter(reference, -np.inf)):
            excluded = deduplicate_clusters(
                units, 20_000, jitter_ms=0.4, duplicate_cutoff=cutoff
            )
            expected = [1] if reference > cutoff else []
            assert [unit.unit_id for unit in excluded] == expected
            assert units[0].duplicate_of == (0 if expected else None)
            assert units[1].duplicate_of is None


def test_strongest_direct_match_and_rerun():
    times = np.arange(100, 2100, 200)
    units = [
        make_unit(4, times, 1),
        make_unit(7, times + 10, 5),
        make_unit(9, times + 20, 3),
    ]
    excluded = deduplicate_clusters(units, 20_000)
    assert [unit.unit_id for unit in excluded] == [4, 9]
    assert [unit.duplicate_of for unit in units] == [7, None, 7]

    assert deduplicate_clusters(units, 20_000, lag_ms=0) == []
    assert all(unit.duplicate_of is None for unit in units)
