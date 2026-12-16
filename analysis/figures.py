"""Reproduce six AppWorld online-learning figures as PNG and editable SVG."""

import argparse
import csv
import math
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.labelsize": 8.4,
    "axes.linewidth": 0.65,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 8.1,
    "legend.frameon": False,
    "svg.fonttype": "none",
    "svg.hashsalt": "online-140b",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
}
INK = "#152637"
SUB = "#42556B"
BLUE = "#204FA4"
LIGHT = "#94B9E5"
ORANGE = "#C7561B"
GRAY = "#697888"
AQUA = "#007C78"
RULE = "#DFE6ED"
APPS = ["Gmail", "Venmo", "Amazon", "Spotify"]


def load_table(filename):
    """Index the four complete streams, independent of CSV row order."""
    records = {}
    with (DATA / filename).open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            app, step = row["app"], int(row["step"])
            key = (app, step)
            if key in records or app not in APPS or not 1 <= step <= 40:
                raise ValueError(f"{filename}: invalid or duplicate position {key}")
            if filename == "tasks.csv":
                row = {
                    k: v
                    if k in ("app", "choice") or v == ""
                    else float(v)
                    if k.startswith("p_")
                    else int(v)
                    for k, v in row.items()
                }
                if any(
                    row[k] not in (0, 1)
                    for k in ("online_ok", "static_ok", "alone_ok", "history_sent")
                ):
                    raise ValueError(f"Nonbinary outcome or case delivery at {key}")
                if (step <= 10 and row["g_ok"] not in (0, 1)) or (step > 10 and row["g_ok"] != ""):
                    raise ValueError(
                        f"Expected a reset score only at positions 1 to 10, check {key}"
                    )
                if row["revisit"] != int(app == "Venmo" and step > 30):
                    raise ValueError(f"Unexpected family revisit flag at {key}")
                probs = [row["p_" + name] for name in ("memory", "app", "skip", "end")]
                if not all(0 <= v <= 1 for v in probs) or not math.isclose(
                    sum(probs), 1, abs_tol=1e-6
                ):
                    raise ValueError(f"Invalid first-action probabilities at {key}")
            else:
                norm = float(row["delta_norm"])
                if not 0 <= norm <= 0.500001 or int(row["changed"]) != int(norm > 0):
                    raise ValueError(f"Invalid weight update at {key}")
                if (
                    norm
                    and row["B"] == row["BX"]
                    and (row["B"] != "1" or row["tokens_B"] == row["tokens_BX"])
                ):
                    raise ValueError(f"Unexplained update at {key}")
            records[key] = row
    if len(records) != 160:
        raise ValueError(
            f"{filename}: expected 40 tasks in each of four apps, found {len(records)} rows"
        )
    return {app: [records[app, step] for step in range(1, 41)] for app in APPS}


def series(rs, k):
    return np.array([r[k] for r in rs])


def rolling(y, w=5):
    return np.array([np.mean(y[max(i - w + 1, 0) : i + 1]) for i in range(len(y))])


def number(k):
    return f"+{k}" if k > 0 else str(k).replace("-", "−")


def save(fig, name, destination):
    for ext in ["svg", "png"]:
        fig.savefig(
            destination / (name + "." + ext),
            dpi=400,
            facecolor="white",
            metadata={"Date": None} if ext == "svg" else {"Software": "Matplotlib"},
        )
    plt.close(fig)


def line(c, txt, ls="-", marker=None):
    return Line2D([0], [0], color=c, lw=1.5, ls=ls, marker=marker, markersize=3.7, label=txt)


def patch(c, txt):
    return Patch(facecolor=c, edgecolor="none", label=txt)


def legend(fig, handles, where):
    fig.legend(
        handles=handles,
        loc="center",
        ncol=len(handles),
        bbox_to_anchor=(0.53, where),
        handlelength=1.7,
        handletextpad=0.44,
        columnspacing=1.5,
        labelcolor=INK,
        borderpad=0,
    )


def grid(ax, i, label, ylim, yticks, percent=False, ticks=False, shade=True):
    ax.spines[["bottom", "left"]].set_color("#8291A1")
    ax.set_axisbelow(True)
    ax.set_xlim(0.5, 40.5)
    ax.set_xticks([1, 10, 20, 30, 40])
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.grid(axis="y", color=RULE, lw=0.48)
    ax.tick_params(axis="both", colors=SUB, pad=2.2)
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    if i == 0:
        ax.set_ylabel(label, color=INK, labelpad=5)
    else:
        ax.tick_params(axis="y", labelleft=False, length=0)
    if not ticks:
        ax.tick_params(axis="x", labelbottom=False, length=0)
    if i == 1 and shade:
        ax.axvspan(30.5, 40.5, color="#FAF2DF", zorder=-2)
        ax.axvline(30.5, color="#BE8738", lw=0.68, ls=(0, (2, 2)), zorder=1)


def appname(ax, a, n):
    ax.set_title(
        a if n == 40 else f"{a}  ·  {n}/40",
        loc="center",
        color=INK,
        fontsize=9.6,
        fontweight="bold",
        pad=5,
    )


def pairs(rs, base):
    return series(rs, "online_ok") - series(rs, base + "_ok")


def summarize_blocks(by_app):
    """Pool the same ten positions per app, using one common-pass subset per pair."""
    results = []
    for start in range(0, 40, 10):
        rows = [r for stream in by_app.values() for r in stream[start : start + 10]]
        summary = {"start": start + 1, "end": start + 10}
        for k in ("history_sent", "both_changes_request"):
            summary[k] = sum(r[k] for r in rows)
        for base in ("static", "alone"):
            summary["net_vs_" + base] = int(pairs(rows, base).sum())
            common = [r for r in rows if r["online_ok"] and r[base + "_ok"]]
            online = sum(r["online_tokens"] for r in common)
            baseline = sum(r[base + "_tokens"] for r in common)
            if not baseline:
                raise ValueError(
                    f"No baseline tokens on shared passes for {base}, block {start + 1}"
                )
            summary["joint_token_pct_vs_" + base] = 100 * (online / baseline - 1)
        results.append(summary)
    return results


def policy(by_app, destination):
    fig = plt.figure(figsize=(8.25, 3.85))
    gs = fig.add_gridspec(
        3,
        4,
        left=0.108,
        right=0.984,
        top=0.827,
        bottom=0.153,
        height_ratios=[1.14, 1, 0.158],
        hspace=0.29,
        wspace=0.135,
    )
    legend(
        fig,
        [
            patch(BLUE, "Open a past case"),
            patch(LIGHT, "Enter an app"),
            patch("#DDE2E8", "Skip this turn"),
            patch("#DC7339", "End search"),
        ],
        0.955,
    )
    for i, (app, rs) in enumerate(by_app.items()):
        top, bot, rug = [fig.add_subplot(gs[r, i]) for r in range(3)]
        n = len(rs)
        x = np.arange(1, n + 1)
        grid(top, i, "First action\nprobability", (0, 1), [0, 0.5, 1], True, shade=False)
        appname(top, app, n)
        probs = np.array([series(rs, "p_" + k) for k in ("memory", "app", "skip", "end")])
        assert np.allclose(probs.sum(axis=0), 1)
        # Each column represents one logged distribution, not a simulated sequence.
        top.stackplot(
            np.arange(0.5, n + 1.5),
            np.column_stack([probs, probs[:, -1]]),
            step="post",
            colors=[BLUE, LIGHT, "#DDE2E8", "#DC7339"],
            lw=0,
        )
        if i == 1:
            top.axvline(30.5, color="white", lw=1.2, ls=(0, (2, 1)))
        grid(bot, i, "Graph moves\nper task", (0, 6.18), [0, 2, 4, 6])
        for k, col, ls in [("online_moves", BLUE, "-"), ("static_moves", GRAY, (0, (3, 2)))]:
            ys = rolling(series(rs, k))
            assert max(ys) <= 6.18
            bot.plot(x, ys, color=col, lw=1.55 if k == "online_moves" else 1.25, ls=ls)
        grid(rug, i, "Case sent", (0, 1), [], ticks=True, shade=False)
        rug.set_ylabel(
            "Case sent" if i == 0 else "",
            fontsize=7.7,
            rotation=0,
            ha="right",
            va="center",
            labelpad=6,
        )
        rug.spines[:].set_visible(False)
        rug.bar(
            x, np.ones(n), color=[BLUE if r["history_sent"] else "#E2E8EF" for r in rs], width=0.86
        )
        rug.tick_params(axis="x", length=0, pad=3)
        if i == 1:
            rug.axvline(30.5, color="#BF7B25", lw=0.95)
    legend(
        fig,
        [
            line(BLUE, "Online"),
            line(GRAY, "Static graph", (0, (3, 2))),
            patch(BLUE, "Past case sent"),
            patch("#FAEACC", "Venmo revisits"),
        ],
        0.033,
    )
    fig.text(0.545, 0.072, "Task position within each app", ha="center", fontsize=8.2, color=INK)
    save(fig, "01_policy", destination)


def outcomes(by_app, destination):
    fig = plt.figure(figsize=(8.25, 4.24))
    gs = fig.add_gridspec(
        3,
        4,
        left=0.112,
        right=0.958,
        top=0.84,
        bottom=0.165,
        height_ratios=[1.24, 1, 1],
        wspace=0.202,
        hspace=0.29,
    )
    legend(
        fig,
        [
            line(BLUE, "Online policy"),
            line(GRAY, "Same graph, navigation weights reset", (0, (3, 2))),
            patch("#FAEACC", "Venmo revisits"),
        ],
        0.957,
    )
    maxgain = max(
        max(abs(np.cumsum(pairs(rs, b)))) for rs in by_app.values() for b in ["alone", "static"]
    )
    lim = max(4, int(maxgain))
    for i, (app, rs) in enumerate(by_app.items()):
        ax, t, u = [fig.add_subplot(gs[r, i]) for r in range(3)]
        n = len(rs)
        x = np.arange(1, n + 1)
        grid(ax, i, "Past case first\n(probability)", (0, 0.835), [0, 0.4, 0.8], True)
        appname(ax, app, n)
        prob = rolling(series(rs, "p_memory"))
        ref = rolling(series(rs, "p_memory_zero"))
        ax.fill_between(x, ref, prob, color=LIGHT, alpha=0.26, lw=0)
        ax.plot(x, prob, color=BLUE, lw=1.6)
        ax.plot(x, ref, color=GRAY, ls=(0, (3, 2)), lw=1.25)
        assert max(prob.max(), ref.max()) <= 0.835
        for axis, b, label in [
            (t, "static", "Net passes\nvs. static graph"),
            (u, "alone", "Net passes\nvs. no graph"),
        ]:
            grid(axis, i, label, (-lim - 0.68, lim + 0.68), [-lim, 0, lim], ticks=axis == u)
            if b == "static":
                axis.tick_params(length=0)
            axis.axhline(0, lw=0.7, color="#9AA7B4")
            y = pairs(rs, b)
            net = np.cumsum(y)
            axis.step(
                np.r_[0.5, x], np.r_[0, net], where="post", color="#294564", lw=1.22, zorder=3
            )
            for v, m, col in [(1, "o", BLUE), (-1, "v", ORANGE)]:
                q = y == v
                axis.scatter(
                    x[q], net[q], marker=m, s=18, c=col, lw=0.5, edgecolor="white", zorder=4
                )
            axis.text(
                41.3,
                net[-1],
                number(net[-1]),
                fontsize=8.2,
                fontweight="bold",
                ha="left",
                va="center",
                color=INK,
            )
            axis.yaxis.set_major_formatter(lambda v, _: number(int(v)))
            axis.spines["bottom"].set_bounds(0.5, 40.5)
    fig.text(0.548, 0.083, "Task position within each app", ha="center", fontsize=8.2, color=INK)
    legend(
        fig,
        [
            line("#294564", "Cumulative difference"),
            Line2D([], [], marker="o", color=BLUE, ls="", ms=4.4, label="Online alone passed"),
            Line2D(
                [], [], marker="v", color=ORANGE, ls="", ms=4.5, label="Comparator alone passed"
            ),
        ],
        0.032,
    )
    save(fig, "02_outcomes", destination)


def windows(ws, destination):
    fig, axs = plt.subplots(1, 3, figsize=(8.55, 2.88))
    fig.subplots_adjust(left=0.051, right=0.98, top=0.70, bottom=0.204, wspace=0.30)
    a, b, c = axs
    x = np.arange(len(ws))
    lab = [f"{r['start']}–{r['end']}" for r in ws]
    for ax, tit in zip(
        axs,
        [
            "a   How often did input change?",
            "b   Extra tasks passed",
            "c   Tokens on shared passes",
        ],
    ):
        ax.set_xlim(-0.45, len(x) - 0.55)
        ax.set_xticks(x, lab)
        ax.tick_params(axis="x", pad=4, length=0, labelsize=7.75)
        ax.spines[["bottom", "left"]].set_color("#91A1AE")
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", colors=SUB)
        ax.grid(axis="y", lw=0.52, color=RULE)
        ax.set_title(tit, loc="left", color=INK, fontsize=9.05, fontweight="bold", y=1.32, pad=0)

    def key(ax, handles):
        ax.legend(
            handles=handles,
            loc="lower left",
            bbox_to_anchor=(-0.028, 1.029),
            borderaxespad=0,
            handlelength=1.6,
            handletextpad=0.55,
            labelspacing=0.37,
            labelcolor=INK,
            fontsize=7.6,
            borderpad=0,
        )

    a.set_ylim(0, 43)
    a.set_yticks([0, 10, 20, 30, 40])
    for fld, col, m, dy in [
        ("both_changes_request", BLUE, "o", 3.65),
        ("history_sent", AQUA, "s", -4),
    ]:
        y = [r[fld] for r in ws]
        a.plot(x, y, color=col, marker=m, markersize=4, lw=1.35)
        for i, u in enumerate(y):
            a.text(i, u + dy, str(u), color=col, ha="center", va="center", fontsize=8.3)
    key(
        a,
        [
            line(BLUE, "Request differs after reset", "-", "o"),
            line(AQUA, "Past case sent", "-", "s"),
        ],
    )
    b.axhline(0, color="#7E8996", lw=0.85)
    c.axhline(0, color="#7E8996", lw=0.85)
    maxnet = max(2, max(abs(r[k]) for k in ("net_vs_static", "net_vs_alone") for r in ws))
    b.set_ylim(-maxnet - 1, maxnet + 1)
    b.set_yticks(range(-maxnet, maxnet + 1))
    b.yaxis.set_major_formatter(lambda v, _: number(int(v)))
    for j, (base, col, mark, ls) in enumerate(
        [("static", BLUE, "o", "-"), ("alone", ORANGE, "D", (0, (3, 2)))]
    ):
        y = [r["net_vs_" + base] for r in ws]
        xx = x + (-0.174 if j == 0 else 0.174)
        b.bar(xx, y, width=0.29, color=col, edgecolor="none")
        for i, u in zip(xx, y):
            if u == 0:
                b.plot([i - 0.1, i + 0.1], [0, 0], lw=1.75, color=col)
            b.text(
                i,
                u + (0.37 if u >= 0 else -0.4),
                number(u),
                ha="center",
                va="center",
                fontsize=8.1,
                color=col,
            )
        pct = np.array([r["joint_token_pct_vs_" + base] for r in ws])
        c.plot(x, pct, color=col, marker=mark, markersize=3.9, lw=1.3, ls=ls)
        for i, u in enumerate(pct):
            other = ws[i]["joint_token_pct_vs_" + ("alone" if j == 0 else "static")]
            c.annotate(
                f"{u:+.1f}".replace("-", "−"),
                (i, u),
                xytext=(0, 7 if u > other else -8),
                textcoords="offset points",
                color=col,
                ha="center",
                va="center",
                fontsize=7.7,
            )
    key(b, [patch(BLUE, "Online minus static graph"), patch(ORANGE, "Online minus no graph")])
    key(
        c,
        [
            line(BLUE, "Change vs. static graph", "-", "o"),
            line(ORANGE, "Change vs. no graph", (0, (3, 2)), "D"),
        ],
    )
    peak = max(
        abs(r[k]) for k in ("joint_token_pct_vs_static", "joint_token_pct_vs_alone") for r in ws
    )
    bound = max(6, math.ceil(peak / 4) * 4)
    c.set_ylim(-bound, bound)
    c.set_yticks([-bound, -bound / 2, 0, bound / 2, bound])
    c.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    fig.text(
        0.515,
        0.041,
        "Task positions within each app   ·   10 tasks per app, 40 per block",
        fontsize=8.3,
        ha="center",
        color=SUB,
    )
    save(fig, "03_blocks", destination)


def feedback(updates, destination):
    u = [row for stream in updates.values() for row in stream]
    fig = plt.figure(figsize=(8.25, 3.12))
    spec = fig.add_gridspec(
        4,
        2,
        left=0.103,
        right=0.983,
        bottom=0.164,
        top=0.779,
        width_ratios=[1.68, 1],
        wspace=0.22,
        hspace=0.19,
    )
    fig.text(
        0.035, 0.932, "a   Size of each navigation update", color=INK, fontsize=9.5, weight="bold"
    )
    fig.text(
        0.665, 0.932, "b   Share of all nonzero updates", color=INK, fontsize=9.5, weight="bold"
    )
    fig.legend(
        handles=[
            patch(BLUE, "Different outcomes"),
            patch(AQUA, "Both passed, different token counts"),
        ],
        loc="center left",
        bbox_to_anchor=(0.034, 0.86),
        ncol=2,
        columnspacing=1.4,
        handlelength=1.4,
        handletextpad=0.5,
        labelcolor=INK,
    )
    for i, app in enumerate(APPS):
        ax = fig.add_subplot(spec[i, 0])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_ylim(0, 0.54)
        ax.set_xlim(0.45, 40.55)
        ax.set_axisbelow(True)
        ax.set_yticks([0.5], [".50"])
        ax.set_xticks([1, 10, 20, 30, 40])
        ax.tick_params(axis="both", length=0, colors=SUB, labelbottom=i == 3, pad=2, labelsize=7.1)
        ax.axhline(0.5, color=RULE, lw=0.6, zorder=0)
        ax.axhline(0, color=GRAY, lw=0.85, zorder=0)
        for t in (10.5, 20.5, 30.5):
            ax.axvline(t, lw=0.5, color=RULE, zorder=0)
        ax.text(
            -0.036,
            0.32,
            app,
            fontsize=8.1,
            color=INK,
            weight="bold",
            ha="right",
            va="center",
            transform=ax.transAxes,
        )
        for r in u:
            if r["app"] != app:
                continue
            color = BLUE if r["B"] != r["BX"] else AQUA
            step = int(r["step"])
            y = float(r["delta_norm"])
            if y:
                ax.vlines(step, 0, y, color=color, lw=2.12)
                ax.plot(step, y, marker="o", ms=2.5, color=color)
        if i == 3:
            ax.set_xlabel("Task position within each app", fontsize=8.4, color=SUB)
    ax = fig.add_subplot(spec[:, 1])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    flips = [float(r["delta_norm"]) for r in u if r["B"] != r["BX"] and r["changed"] == "1"]
    costs = [float(r["delta_norm"]) for r in u if r["B"] == r["BX"] and r["changed"] == "1"]

    def band(y, title, values, labels):
        ax.text(0, y + 0.17, title, color=INK, fontsize=8.5, va="bottom", weight="bold")
        x = 0
        for v, c, label in zip(values, [BLUE, AQUA], labels):
            w = v / sum(values)
            ax.barh(y + 0.066, w, left=x, height=0.14, color=c)
            ax.text(
                x + w / 2,
                y + 0.066,
                f"{w:.0%}",
                ha="center",
                va="center",
                fontsize=8,
                color="white",
                weight="bold",
            )
            x += w
        for x, align, label, col in zip([0, 1], ["left", "right"], labels, [BLUE, AQUA]):
            ax.text(x, y - 0.063, label, ha=align, va="center", fontsize=8, color=col)

    band(
        0.633,
        "Number of updates",
        [len(flips), len(costs)],
        [f"{len(flips)} pass/fail", f"{len(costs)} token only"],
    )
    band(
        0.165,
        "Sum of step lengths",
        [sum(flips), sum(costs)],
        [f"{sum(flips):.2f} pass/fail", f"{sum(costs):.2f} token only"],
    )
    ax.text(
        0.5,
        -0.092,
        f"{len(u) - len(flips) - len(costs)} tasks produced no weight change",
        ha="center",
        color=SUB,
        fontsize=7.8,
    )
    save(fig, "04_updates", destination)


def same_graph(by_app, destination):
    """Compare separately scored runs on identical task-start graphs."""
    fig = plt.figure(figsize=(8.4, 3.15))
    ax = fig.add_axes([0.024, 0.015, 0.952, 0.97])
    ax.set(xlim=(0, 15.7), ylim=(0, 6.2))
    ax.set_axis_off()
    pairs_by_app = {
        app: [(r["online_ok"], r["g_ok"]) for r in rs[:10]] for app, rs in by_app.items()
    }
    counts = Counter(pair for pairs in pairs_by_app.values() for pair in pairs)
    palette = {
        (1, 0): (BLUE, "+", "Online only"),
        (0, 1): (ORANGE, "−", "Reset only"),
        (1, 1): ("#CFDFF1", "✓", "Both passed"),
        (0, 0): ("#EBEEF2", "×", "Both failed"),
    }

    def text(x, y, value, size=8.4, color=INK, bold=False, align="center"):
        ax.text(
            x,
            y,
            value,
            fontsize=size,
            ha=align,
            va="center",
            color=color,
            weight="bold" if bold else "normal",
        )

    def cell(x, y, pair, small=False):
        color, symbol, _ = palette[pair]
        w, h = (0.36, 0.36) if small else (0.79, 0.64)
        ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, facecolor=color, lw=0))
        text(x, y, symbol, 8 if small else 11, INK if pair[0] == pair[1] else "white", True)

    text(0.03, 5.9, "Same graph, learned or reset policy", 11.8, bold=True, align="left")
    text(15.62, 5.9, "First 10 tasks per app", 8.8, SUB, align="right")
    text(
        0.03,
        5.39,
        "Both policies use the same pre-task history. The reset clears navigation weights and timing feedback.",
        8.1,
        SUB,
        align="left",
    )
    for y in (5.07, 1.27):
        ax.axhline(y, color=RULE, lw=0.9)
    text(0.03, 4.71, "App", 8.1, SUB, True, "left")
    xs = np.linspace(2.74, 11.1, 10)
    score_x = (12.9, 14.86)
    for j, x in enumerate(xs, 1):
        text(x, 4.71, str(j), 8.2, SUB, True)
    for x, label in zip(score_x, ["Online", "Reset"]):
        text(x, 4.71, label, 8.1, SUB, True)
    for i, (app, obs) in enumerate(pairs_by_app.items()):
        y = 4.08 - i * 0.77
        text(0.03, y, app, 9.4, bold=True, align="left")
        for x, pair in zip(xs, obs):
            cell(x, y, pair)
        for j, x in enumerate(score_x):
            text(x, y, f"{sum(pair[j] for pair in obs)}/{len(obs)}", 9.3, bold=True)
    for i, (pair, (_, _, label)) in enumerate(palette.items()):
        x = 0.24 + i * 2.91
        cell(x, 0.86, pair, small=True)
        text(x + 0.28, 0.86, f"{label}  {counts[pair]}", 7.7, align="left")
    for j, x in enumerate(score_x):
        passes = sum(pair[j] * n for pair, n in counts.items())
        text(x, 0.86, f"{passes}/{sum(counts.values())}", 10.1, BLUE if j == 0 else INK, True)
    text(
        0.03,
        0.28,
        "Exploratory comparison on 40 of the original 160 tasks. Each cell represents one task in two scored runs.",
        8,
        SUB,
        align="left",
    )
    save(fig, "same_graph_40", destination)


def online_progress(by_app, destination):
    """Draw the two running paired differences above a complete task outcome matrix."""
    fig = plt.figure(figsize=(11.25, 6.7))
    fig.text(0.038, 0.943, "Cumulative net passes by app", fontsize=15, weight="bold", color=INK)
    fig.text(
        0.963,
        0.946,
        "Four independent streams   ·   40 tasks each",
        ha="right",
        fontsize=10.1,
        color=SUB,
    )
    pass_color, fail_color = "#345470", "#E6EBF1"
    styles = [
        ("static", BLUE, "-", "o", "Online − static graph"),
        ("alone", ORANGE, (0, (3, 2)), "D", "Online − no graph"),
    ]
    keys = [line(col, label, ls, marker) for _, col, ls, marker, label in styles]
    keys += [
        patch(pass_color, "Passed"),
        patch(fail_color, "Failed"),
        patch("#FAEACC", "Venmo revisits"),
    ]
    fig.legend(
        handles=keys,
        loc="center left",
        bbox_to_anchor=(0.034, 0.9),
        ncol=len(keys),
        fontsize=9.4,
        handlelength=2.2,
        labelcolor=INK,
        columnspacing=2.25,
        borderpad=0,
    )
    for y in (0.866, 0.466, 0.068):
        fig.add_artist(
            Line2D([0.037, 0.965], [y, y], transform=fig.transFigure, lw=0.8, color=RULE)
        )

    limits = np.concatenate(
        [np.cumsum(pairs(rs, base)) for rs in by_app.values() for base, *_ in styles]
    )
    lower = min(-1, int(limits.min()))
    upper = max(1, int(limits.max()))
    for i, (app, rs) in enumerate(by_app.items()):
        left = 0.097 + 0.48 * (i % 2)
        top = 0.825 - 0.40 * (i // 2)
        width = 0.385
        n = len(rs)
        fig.text(
            left - 0.058,
            top,
            f"{chr(97 + i)}   {app}",
            fontsize=10.8,
            weight="bold",
            color=INK,
            va="center",
        )
        chart = fig.add_axes([left, top - 0.203, width, 0.17])
        mat = fig.add_axes([left, top - 0.294, width, 0.075])
        for ax in (chart, mat):
            ax.spines[:].set_visible(False)
            ax.set_xlim(0.5, n + 0.5)
            ax.set_xticks([1, *range(5, n + 1, 5)])
            ax.tick_params(axis="both", length=0, colors=SUB, pad=3.2, labelsize=7.9)
        chart.tick_params(axis="x", labelbottom=False)
        chart.set_yticks(range(lower, upper + 1), [number(v) for v in range(lower, upper + 1)])
        chart.set_ylim(lower - 0.47, upper + 0.47)
        chart.set_ylabel("Net passes", fontsize=8.7, color=SUB, labelpad=6)
        chart.set_axisbelow(True)
        chart.grid(axis="y", color=RULE, lw=0.63)
        chart.axhline(0, color="#8797AA", lw=0.84)
        if app == "Venmo":
            chart.axvspan(30.5, 40.5, color="#FAF2DF", zorder=-2)
        for x in (10.5, 20.5, 30.5):
            chart.axvline(x, color=RULE, lw=0.65, zorder=0)
        steps = np.arange(1, n + 1)
        for j, (base, col, ls, marker, _) in enumerate(styles):
            diff = pairs(rs, base)
            net = diff.cumsum()
            wins, losses = int((diff > 0).sum()), int((diff < 0).sum())
            name = ("static", "no graph")[j]
            fig.text(
                left + (0.198 if j == 0 else width),
                top,
                f"vs. {name}   {number(net[-1])}   ({wins}W {losses}L)",
                ha="right",
                va="center",
                fontsize=8.6,
                color=col,
                weight="bold",
            )
            chart.step(
                np.r_[0.5, steps, n + 0.5],
                np.r_[0, net, net[-1]],
                where="post",
                color=col,
                lw=1.85 if j == 0 else 1.4,
                ls=ls,
                zorder=2 + j,
            )
            changes = diff != 0
            chart.scatter(
                steps[changes],
                net[changes],
                marker=marker,
                s=26 if j == 0 else 9,
                facecolor="white" if j == 0 else col,
                edgecolor=col,
                lw=1 if j == 0 else 0.3,
                zorder=5 + j,
            )
        mat.set_ylim(2.5, -0.5)
        mat.set_yticks([0, 1, 2], ["Online", "Static graph", "No graph"])
        for pos, arm in enumerate(("online", "static", "alone")):
            for r in rs:
                v = r[arm + "_ok"]
                x = r["step"]
                mat.add_patch(
                    Rectangle(
                        (x - 0.464, pos - 0.451),
                        0.928,
                        0.902,
                        facecolor=pass_color if v else fail_color,
                        lw=0,
                    )
                )
                mat.text(
                    x,
                    pos,
                    str(v),
                    color="white" if v else INK,
                    ha="center",
                    va="center",
                    fontsize=6.3,
                )
        mat.set_xlabel("Task position within app", fontsize=8.35, labelpad=3.1, color=SUB)
    fig.text(
        0.038,
        0.026,
        "Each online-only pass adds one. Each comparator-only pass subtracts one. Ties leave the line unchanged.",
        fontsize=8.85,
        color=SUB,
    )
    save(fig, "online_progress", destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "figures",
        metavar="PATH",
        help="Destination for PNG and SVG files (default: repository figures/)",
    )
    dest = parser.parse_args().output_dir
    by_app = load_table("tasks.csv")
    updates = load_table("updates.csv")
    dest.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        policy(by_app, dest)
        outcomes(by_app, dest)
        windows(summarize_blocks(by_app), dest)
        feedback(updates, dest)
        same_graph(by_app, dest)
        online_progress(by_app, dest)
    print(f"Saved six figure pairs (PNG and SVG) to {dest}")


if __name__ == "__main__":
    main()
