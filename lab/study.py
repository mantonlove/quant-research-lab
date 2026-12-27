"""Launch the synthetic experiments with explicit, reproducible defaults."""

import json

from .clock import audit, label_events, toy_quotes
from .discovery import null_trials
from .rank import make_panel, paired_means, rank_diagnostics

CUT = 4
PANEL_SEED = 813
NULL_SEED = 924
TRIALS = 6000
LEVEL = 0.05


def run():
    history = audit(label_events(toy_quotes()), CUT)
    frame = make_panel(PANEL_SEED)
    stats = {}
    for case in ("group_only", "within_link"):
        table = rank_diagnostics(frame, case)
        stats[case] = {
            **paired_means(table).round(6).to_dict(),
            "periods": len(table.dropna(subset=["within", "pooled"])),
            "valid_slices": int(table.valid_groups.sum()),
        }
    nulls = null_trials(NULL_SEED, TRIALS, LEVEL)
    return {
        "simulation_only": True,
        "clock": history.state.value_counts().sort_index().to_dict(),
        "rank_ic": stats,
        "global_null": nulls.round(6).to_dict(orient="index"),
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
