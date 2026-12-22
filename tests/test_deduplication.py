import numpy as np

from lighthouse_sorter import SortParams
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
            deduplicate_clusters(
                units, 20_000, jitter_ms=0.4, duplicate_cutoff=cutoff
            )
            assert units[0].duplicate_of == (0 if reference > cutoff else None)
            assert units[1].duplicate_of is None


def test_duplicate_requires_reciprocal_overlap():
    times = np.arange(100, 2100, 200)
    assert SortParams().duplicate_cutoff == 0.8
    # The higher-amplitude train is fully contained at a lag of 10 samples.
    for count, expected in [(1, None), (8, None), (9, 7)]:
        subset = times[:count] + 10
        assert _coincidence_fraction(subset, times, 8, -10) == count / len(times)
        for reverse in (False, True):
            full = make_unit(4, times, 1)
            partial = make_unit(7, subset, 5)
            units = [partial, full] if reverse else [full, partial]
            deduplicate_clusters(units, 20_000)
            assert full.duplicate_of == expected
            assert partial.duplicate_of is None


def test_strongest_direct_match_and_rerun():
    times = np.arange(100, 2100, 200)
    units = [
        make_unit(4, times, 1),
        make_unit(7, times + 10, 5),
        make_unit(9, times + 20, 3),
    ]
    deduplicate_clusters(units, 20_000)
    assert [unit.duplicate_of for unit in units] == [7, None, 7]

    deduplicate_clusters(units, 20_000, lag_ms=0)
    assert all(unit.duplicate_of is None for unit in units)
