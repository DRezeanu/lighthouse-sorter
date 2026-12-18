import json
from dataclasses import asdict

import pytest

from lighthouse_sorter import SortParams


def test_sort_params_from_run_record(tmp_path):
    params = SortParams(threshold_multiplier=4.0, jitter_ms=0.25)
    record = {"recording": {"sample_rate": 20_000}, "sorting": asdict(params)}
    path = tmp_path / "params.json"
    path.write_text(json.dumps(record), encoding="utf-8")

    assert SortParams.from_json(path) == params


def test_loaded_params_validate_jitter(tmp_path):
    path = tmp_path / "params.json"
    path.write_text('{"sorting": {"dead_time_ms": 1, "jitter_ms": 0.5}}')

    with pytest.raises(ValueError, match="jitter_ms"):
        SortParams.from_json(path)
