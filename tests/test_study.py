import json
from pathlib import Path

from lab.study import run


def test_repeatable_and_matches_public_snapshot():
    result = run()
    assert result == run()
    assert json.loads(json.dumps(result, allow_nan=False)) == json.loads(
        (Path(__file__).resolve().parents[1] / "summary.json").read_text()
    )
    assert result["simulation_only"] is True
    assert result["clock"] == {"future": 3, "ready": 4, "waiting": 2}
    assert result["rank_ic"]["group_only"]["valid_slices"] == 72 * 4
