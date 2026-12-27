"""Audit a training sample using the actual time its target becomes observable."""

import numpy as np
import pandas as pd


def toy_quotes() -> pd.DataFrame:
    """Artificial periods. Some instruments have gaps; delay is in calendar periods."""
    series = {
        "Amber": [(0, 20), (1, 22), (2, 21), (3, 23), (4, 20), (5, 25), (6, 24)],
        "Blue": [(0, 30), (3, 27), (4, 29), (6, 28)],
        "Coral": [(0, 10), (1, 11), (3, 10), (5, 12), (6, 11)],
    }
    delay = {"Amber": 0, "Blue": 1, "Coral": 2}
    rows = [(key, t, price, delay[key]) for key, tape in series.items() for t, price in tape]
    return pd.DataFrame(rows, columns=["asset", "t", "price", "delay"])


def label_events(quotes: pd.DataFrame) -> pd.DataFrame:
    """Each label ends at the asset's next quote. Publication can happen later.

    Delay belongs to the *origin* row. Only input prices and times are observed.
    No calendar filling, forward filling, or destructive index alignment.
    """
    q = quotes.loc[:, ["asset", "t", "price", "delay"]].copy()
    if q.empty or q.isna().any().any() or q.duplicated(["asset", "t"]).any():
        raise ValueError("Expected unique, complete asset-period observations")
    for col in ("t", "delay"):
        if not pd.api.types.is_integer_dtype(q[col]) or (q[col] < 0).any():
            raise ValueError("Periods and delays must be non-negative integers")
    if not np.isfinite(q.price).all() or (q.price <= 0).any():
        raise ValueError("Prices must be finite and positive")
    q = q.sort_values(["asset", "t"]).reset_index(drop=True)
    # Nullable integers preserve exact period IDs when the last observation has no end.
    q["t"] = q["t"].astype("Int64")
    q["delay"] = q["delay"].astype("Int64")
    if (q.t < 0).any() or (q.delay < 0).any() or q.t.max() > int(np.iinfo("int64").max) - int(q.delay.max()):
        raise ValueError("The publication period must fit a signed 64-bit integer")
    future = q.groupby("asset", sort=False)[["t", "price"]].shift(-1)
    q["end"] = future.t.astype("Int64")
    q["available"] = q.end + q.delay
    q["target"] = future.price / q.price - 1
    return q


def audit(events: pd.DataFrame, cutoff: int) -> pd.DataFrame:
    """Retrospective audit. A decision at the start of k sees publications through k-1."""
    if type(cutoff) is not int or cutoff < 0:
        raise ValueError("An integer cutoff is required")
    history = events.loc[events.t < cutoff].copy()
    history["state"] = "ready"
    history.loc[history.available >= cutoff, "state"] = "waiting"
    history.loc[history.end >= cutoff, "state"] = "future"
    history.loc[history.target.isna() | history.available.isna(), "state"] = "unknown"
    return history


def known_targets(events: pd.DataFrame, cutoff: int) -> pd.DataFrame:
    """Return the only rows allowed for training, without retrospective audit columns."""
    history = audit(events, cutoff)
    return history.loc[history.state == "ready", ["asset", "t", "price", "target"]].reset_index(drop=True)
