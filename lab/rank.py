"""Matched simulations of cross-sectional rank correlation with a confounder."""

import numpy as np
import pandas as pd


def make_panel(seed: int, *, periods: int = 72, members: int = 24) -> pd.DataFrame:
    """Both cases share the same artificial exposures, scores, and noise draws."""
    if periods < 1 or members < 3:
        raise ValueError("Expected at least one period and three items per group")
    rng = np.random.default_rng(seed)
    group = np.tile(np.repeat(np.arange(4), members), periods)
    common = (group - 1.5) * 1.1
    x, noise = rng.normal(size=(2, len(group)))
    return pd.DataFrame({
        "period": np.repeat(np.arange(periods), members * 4),
        "item": np.tile(np.arange(members * 4), periods),
        "group": group,
        "score": common + x,
        "group_only": common + noise,
        "within_link": common + noise + 0.5 * x,
    })


def _by_slice(frame: pd.DataFrame, keys: list[str]) -> pd.Series:
    """Spearman = Pearson correlation of average ranks after paired filtering."""
    grouped = frame.groupby(keys, sort=True, observed=True)
    ranks = grouped[["score", "outcome"]].rank(method="average")
    buckets = [frame[k] for k in keys]
    centered = ranks - ranks.groupby(buckets).transform("mean")
    cross = (centered.score * centered.outcome).groupby(buckets).sum()
    square = centered.pow(2).groupby(buckets).sum()
    norm = np.sqrt(square.score * square.outcome)
    return cross.div(norm.where(norm > 0)).where(grouped.size() >= 3)


def rank_diagnostics(panel: pd.DataFrame, target: str) -> pd.DataFrame:
    """One row per period, with within-group coefficients equally weighted.

    A constant or undersized slice is excluded, never assigned a zero IC.
    Both estimates drop observations with a missing group, score or outcome.
    The pooled estimate still includes valid pairs from non-estimable groups.
    """
    f = panel[["period", "item", "group", "score", target]].copy().reset_index(drop=True)
    f = f.rename(columns={target: "outcome"})
    if f.empty or f[["period", "item"]].isna().any().any() or f.duplicated(["period", "item"]).any():
        raise ValueError("Expected one observation per period and item")
    result = f.groupby("period").size().to_frame("rows")
    f = f.loc[f.group.notna() & np.isfinite(f.score) & np.isfinite(f.outcome)]
    result["pairs"] = f.groupby("period").size().reindex(result.index, fill_value=0)
    result["pooled"] = _by_slice(f, ["period"])
    within = _by_slice(f, ["period", "group"]).groupby(level="period")
    result["within"] = within.mean()
    result["valid_groups"] = within.count().reindex(result.index, fill_value=0)
    return result


def paired_means(table: pd.DataFrame) -> pd.Series:
    """Compare group and pooled means over exactly the same set of periods."""
    paired = table.dropna(subset=["within", "pooled"])
    if paired.empty:
        raise ValueError("No period has both estimates")
    return paired[["pooled", "within"]].mean()
