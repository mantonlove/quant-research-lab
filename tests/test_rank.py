import numpy as np
import pandas as pd
import pytest

from lab.rank import make_panel, paired_means, rank_diagnostics


def test_perfect_group_reversal_with_positive_aggregate():
    # Within each group the order reverses. Across groups the order agrees.
    p = pd.DataFrame({"period": [0]*6, "item": range(6), "group": [0]*3+[1]*3,
                      "score": range(6), "y": [2, 1, 0, 5, 4, 3]})
    r = rank_diagnostics(p, "y").iloc[0]
    assert r.within == -1 and r.pooled == pytest.approx(1 - 6*16/(6*35))


def test_ties_use_average_ranks():
    p = pd.DataFrame({"period": [0]*3, "item": range(3), "group": [0]*3,
                      "score": [1, 1, 5], "y": [5, 1, 1]})
    r = rank_diagnostics(p, "y").iloc[0]
    assert r.within == pytest.approx(-0.5)


def test_no_valid_groups_are_not_zero_ic():
    p = make_panel(11, periods=2, members=4)
    p.loc[p.period == 0, "score"] = 1.0
    p.loc[p.period == 1, "score"] = np.nan
    r = rank_diagnostics(p, "within_link")
    assert r.pairs.tolist() == [16, 0]
    assert r.valid_groups.tolist() == [0, 0]
    assert r.within.isna().all()
    with pytest.raises(ValueError):
        paired_means(r)


def test_paired_days_only_and_minimum_group_size():
    p = make_panel(25, periods=2, members=4)
    p.loc[(p.period == 0) & (p.item % 4 > 1), "group"] = -1
    p.loc[(p.period == 0) & (p.group == -1), "score"] = np.nan
    r = rank_diagnostics(p, "group_only")
    assert r.valid_groups.tolist() == [0, 4]
    assert paired_means(r).pooled == r.loc[1, "pooled"]


def test_rank_invariance_and_known_controls():
    for seed in (8, 35, 302):
        p = make_panel(seed)
        r = rank_diagnostics(p, "group_only")
        link = paired_means(rank_diagnostics(p, "within_link"))
        base = paired_means(r)
        assert base.pooled > 0.4 and abs(base.within) < 0.08
        assert link.within > 0.26
        permuted = p.sample(frac=1, random_state=seed).assign(score=lambda x: x.score**3)
        pd.testing.assert_frame_equal(r, rank_diagnostics(permuted, "group_only"))


def test_duplicate_items_rejected():
    p = make_panel(13)
    with pytest.raises(ValueError):
        rank_diagnostics(pd.concat([p, p.iloc[:1]]), "group_only")


def test_small_group_contributes_only_to_pool():
    example = pd.DataFrame({"period": [0]*5, "item": range(5), "group": [0, 0, 0, 1, 1],
                            "score": [0, 1, 2, 3, 4], "y": [0, 1, 2, 4, 3]})
    r = rank_diagnostics(example, "y").iloc[0]
    assert r.valid_groups == 1 and r.pairs == 5
    assert r.pooled == pytest.approx(0.9) and r.within == 1
