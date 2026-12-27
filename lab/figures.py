"""Generate the three portable figures from synthetic inputs only."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from .clock import audit, label_events, toy_quotes
from .discovery import null_trials
from .rank import make_panel, paired_means, rank_diagnostics
from .study import CUT, LEVEL, NULL_SEED, PANEL_SEED, TRIALS

INK = "#142E43"
MUTED = "#456074"
GRID = "#DBE4EA"
TEAL = "#007768"
ORANGE = "#B5491D"


def canvas(tag, title, subtitle, height=4.35):
    fig = plt.figure(figsize=(10.8, height), facecolor="white")
    fig.text(.045, .93, tag, color=TEAL, size=10, weight="bold")
    fig.text(.955, .93, "SYNTHETIC DATA", color=MUTED, size=9, ha="right", weight="bold")
    fig.text(.045, .81, title, color=INK, size=18, weight="bold")
    fig.text(.045, .73, subtitle, color=MUTED, size=11)
    return fig


def style(ax):
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(axis="both", colors=MUTED, labelsize=10, length=0, pad=6)
    ax.set_axisbelow(True)


def clock_figure(history, cutoff):
    """One row per historical observation in the small, complete example."""
    if history.empty or history.available.isna().any():
        raise ValueError("This timeline requires known retrospective release times")
    n = len(history)
    count = int(history.state.eq("ready").sum())
    fig = canvas("01   /   INFORMATION TIMING", f"Only {count} of {n} past observations have usable labels",
                 f"Decision at the start of period {cutoff}. A label published in that period arrives too late.",
                 height=5.5)
    ax = fig.add_axes([.17, .195, .60, .465])
    style(ax)
    right = int(max(history.available.max(), cutoff))
    ax.set(xlim=(-.45, right+.45), ylim=(-.6, n-.4), xticks=range(right+1))
    ax.axvspan(cutoff-.5, right+.45, color="#FFF2E8")
    ax.axvline(cutoff-.5, color=ORANGE, ls="--", lw=1.25)
    ax.grid(axis="x", color=GRID, lw=.8)
    labels = {"ready": "Available", "future": "Outcome pending", "waiting": "Release pending"}
    ticks = []
    for j, row in enumerate(history.itertuples()):
        y = n-1-j
        color = TEAL if row.state == "ready" else ORANGE
        ax.plot([row.t, row.end], [y, y], color=INK, lw=1.8, marker="o", ms=5)
        ax.plot([row.end, row.available], [y, y], color=color, ls=":", lw=2)
        ax.plot(row.available, y, "D", color=color, ms=7)
        ax.text(1.04, y, labels[row.state], va="center", transform=ax.get_yaxis_transform(),
                fontsize=10.5, color=color, weight="bold")
        ticks.append(row.asset + "  /  " + str(row.t))
    ax.set_yticks(range(n-1, -1, -1), ticks)
    ax.set_xlabel("Period", fontsize=10, color=MUTED)
    fig.text(.045, .037, "Row = asset / origin       Solid = time to next quote       Dots = delay       Diamond = publication",
             size=10.5, color=INK)
    return fig


def rank_figure(cases):
    """Paired period means on both synthetic panels, using a shared scale."""
    series = [paired_means(cases[key]) for key in ("group_only", "within_link")]
    dates = [len(t.dropna(subset=["pooled", "within"])) for t in cases.values()]
    fig = canvas("02   /   CROSS-SECTIONAL ATTRIBUTION", "Is the ranking informative within groups?",
                 f"Mean period Rank IC    /    Paired periods per case: {dates[0]} and {dates[1]}    /    Equal group weights")
    ax = fig.add_axes([.238, .195, .69, .44])
    style(ax)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-.57, 1.57)
    ax.set_yticks([1, 0], ["Group effect only", "Group + within effect"])
    ax.set_xticks(np.linspace(-1, 1, 5))
    ax.axvline(0, color=MUTED, lw=1.1)
    ax.grid(axis="x", color=GRID)
    handles = []
    for key, label, dy, color in [("pooled", "Pooled", .18, INK), ("within", "Within group", -.18, TEAL)]:
        vals = [s[key] for s in series]
        rects = ax.barh(np.array([1, 0])+dy, vals, height=.28, color=color, label=label)
        handles.append(rects)
        for rect, val in zip(rects, vals):
            side = 1 if val >= 0 else -1
            inner = abs(val) > .78
            if inner:
                side = -side
            ax.text(val+.035*side, rect.get_y()+rect.get_height()/2, f"{val:+.3f}", va="center",
                    ha="left" if side == 1 else "right", color="white" if inner else color,
                    fontsize=11, weight="bold")
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(.54, .004), fontsize=10.5)
    return fig


def discovery_figure(rates, trials, level):
    fig = canvas("03   /   MULTIPLE TESTING", "How often does a false discovery appear?",
                 f"At least one rejection per family    /    {trials:,} trials    /    Independent nulls    /    Level {level:.0%}",
                 height=4.9)
    ax = fig.add_axes([.106, .195, .72, .462])
    style(ax)
    ax.grid(axis="y", color=GRID)
    ax.set(xticks=rates.index, ylim=(0, 1), xlim=(0, max(rates.index)+1), yticks=np.arange(0, 1.1, .25))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Hypotheses per family", color=MUTED, fontsize=10)
    x = np.linspace(1, max(rates.index), 200)
    ax.plot(x, 1-(1-level)**x, color=ORANGE, ls="--", lw=1.6)
    ax.axhline(level, color=TEAL, lw=1.6, ls=":")
    for key, name, marker, color in [("raw", "Unadjusted", "o", ORANGE), ("bh", "BH", "s", TEAL)]:
        ax.scatter(rates.index, rates[key], marker=marker, color=color, s=40, zorder=5)
        end = rates[key].iloc[-1]
        ax.text(1.025, end, f"{name}\n{end:.2%}", transform=ax.get_yaxis_transform(),
                color=color, fontsize=10.5, weight="bold", va="center")
    fig.text(.045, .027, "Markers show simulated frequencies. Lines show the theoretical probabilities under the global null.",
             color=INK, size=10.5)
    return fig


def main():
    out = Path("figures")
    out.mkdir(exist_ok=True)
    frame = make_panel(PANEL_SEED)
    cases = {k: rank_diagnostics(frame, k) for k in ("group_only", "within_link")}
    for name, fig in [
        ("timing", clock_figure(audit(label_events(toy_quotes()), CUT), CUT)),
        ("rank", rank_figure(cases)),
        ("discoveries", discovery_figure(null_trials(NULL_SEED, TRIALS, LEVEL), TRIALS, LEVEL)),
    ]:
        fig.savefig(out / (name + ".png"), dpi=150, metadata={"Software": "Matplotlib"})
        plt.close(fig)


if __name__ == "__main__":
    main()
