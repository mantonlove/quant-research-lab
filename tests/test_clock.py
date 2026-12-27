import numpy as np
import pandas as pd
import pytest

from lab.clock import audit, known_targets, label_events, toy_quotes


def test_calendar_gaps_and_publication_boundary():
    events = label_events(toy_quotes())
    blue = events.query("asset == 'Blue'").iloc[0]
    assert blue.end == 3 and blue.available == 4
    assert blue.target == pytest.approx(-0.1)
    assert len(known_targets(events, 4).query("asset == 'Blue'")) == 0
    assert len(known_targets(events, 5).query("asset == 'Blue'")) == 1
    assert audit(events, 4).state.value_counts().to_dict() == {"ready": 4, "waiting": 2, "future": 3}


def test_last_observations_never_gain_a_target():
    events = label_events(toy_quotes())
    assert audit(events, 99).state.eq("unknown").sum() == 3
    assert len(known_targets(events, 99)) == len(events) - 3


def test_future_prices_and_unreleased_targets_cannot_change_training():
    quotes = toy_quotes()
    for cut in range(1, 8):
        events = label_events(quotes)
        expected = known_targets(events, cut)
        changed = quotes.copy()
        changed.loc[changed.t >= cut, "price"] *= 7
        altered = label_events(changed)
        altered.loc[altered.available >= cut, "target"] = -42.0
        pd.testing.assert_frame_equal(expected, known_targets(altered, cut))
        truncated = label_events(quotes.loc[quotes.t < cut])
        pd.testing.assert_frame_equal(expected, known_targets(truncated, cut))


def test_clock_sorting_is_local_to_each_asset():
    quotes = toy_quotes()
    pd.testing.assert_frame_equal(label_events(quotes), label_events(quotes.sample(frac=1, random_state=10)))


@pytest.mark.parametrize("column, value", [("price", 0), ("price", np.inf), ("t", -1), ("delay", -1)])
def test_bad_clock_inputs(column, value):
    with pytest.raises(ValueError):
        label_events(toy_quotes().assign(**{column: value}))


def test_duplicate_observations_are_rejected():
    quotes = toy_quotes()
    with pytest.raises(ValueError):
        label_events(pd.concat([quotes, quotes.iloc[:1]]))


def test_integer_precision_at_cutoff():
    q = toy_quotes()
    offset = 2**53
    q["t"] += offset
    events = label_events(q)
    assert events.iloc[0].end == offset + 1
    assert len(known_targets(events, offset + 4)) == 4
