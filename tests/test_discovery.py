import numpy as np
import pytest

from lab.discovery import null_trials, step_up


def test_step_up_uses_largest_passing_rank_in_input_order():
    # With m=3 the first sorted p misses 0.05/3, but the second passes 0.10/3.
    assert step_up([0.8, 0.025, 0.02]).tolist() == [False, True, True]
    assert step_up([0.05, 0.05]).all()
    assert not step_up([0.95, 0.8]).any()


def test_families_do_not_share_a_boundary():
    p = np.array([[0.03, 0.03], [0.03, 0.6]])
    assert step_up(p).tolist() == [[True, True], [False, False]]
    np.testing.assert_array_equal(step_up(p[:, ::-1]), step_up(p)[:, ::-1])


@pytest.mark.parametrize("p", [[], [-0.1], [1.1], [np.nan], [np.inf]])
def test_rejects_invalid_probabilities(p):
    with pytest.raises(ValueError):
        step_up(p)


def test_global_null_sanity():
    table = null_trials(seed=124, trials=10000)
    assert table.loc[1, "bh"] == table.loc[1, "raw"]
    assert np.all(np.diff(table.raw) >= 0)
    assert np.max(np.abs(table.raw - table.theory)) < 0.025
    assert np.max(np.abs(table.bh - 0.05)) < 0.02
