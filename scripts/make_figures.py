"""Make the results figure for the README from an evaluation run.

  python scripts/make_figures.py                         uses the newest outputs/eval_* folder
  python scripts/make_figures.py outputs/eval_2026...    a specific run

Saves results.png (and results.svg) in that folder, and copies results.png to docs/results.png for GitHub.
Three panels:
  A  Force: what each word asked for vs what was measured, every run as a dot
  B  Did it work? success rate for each task x word, as a grid
  C  The egg: highest squeeze on the egg for each word, with the 39 N breaking point
"""
import csv
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import NullFormatter

ROOT = Path(__file__).resolve().parent.parent
BREAK_N = 39.0

# colours (validated default palette, light mode) and text inks
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
CRITICAL = "#d03b3b"
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
SUCCESS_CMAP = LinearSegmentedColormap.from_list("succ", ["#fbe4e4", "#f6f6f6", "#cfe3f8", "#257de0"])

WORD_ORDER = ["gently", "carefully", "(none)", "quickly", "firmly"]
WORD_LABEL = {"(none)": "no adverb"}


def load(run):
    rows = list(csv.DictReader(open(run / "trials.csv")))
    for r in rows:
        r["ok"] = r["ok"] == "True"
        r["egg_broken"] = r["egg_broken"] == "True"
        for k in ("asked_force_N", "measured_force_N", "egg_peak_N"):
            r[k] = float(r[k]) if r.get(k) not in (None, "", "None") else None
        r["word"] = (r["adverbs"] or "(none)").split()[0]
    return rows


def nice(name):
    """block_green -> green block"""
    parts = (name or "").split("_")
    return f"{parts[1]} {parts[0]}" if len(parts) == 2 else (name or "")


def task_name(r):
    p = r["prompt"]
    if p.startswith("!"):
        return "refuse: " + p.lstrip("!").replace("put the ", "")
    if "and then" in p:
        return "sponge then egg into bowl"
    a, o, t = r["action"], nice(r["object"]), nice(r["target"])
    if a == "wipe":
        return "wipe table with sponge"
    if a == "push":
        return f"push {o} next to {t}"
    if "next to" in p:
        return f"put {o} next to {t}"
    return f"put {o} {'in' if ' in ' in p else 'on'} {t}"


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def panel_force(ax, rows):
    """Every successful step that pushed on something: asked force vs measured force."""
    kinds = {"place": ("placing", BLUE), "wipe": ("wiping", ORANGE)}
    levels = sorted({r["asked_force_N"] for r in rows if r["measured_force_N"] is not None and r["ok"]})
    rng = np.random.default_rng(0)
    for i, lvl in enumerate(levels):
        ax.hlines(lvl, i - 0.38, i + 0.38, colors=INK, lw=1.2, linestyles=(0, (3, 2)), zorder=2)
        for j, (action, (label, color)) in enumerate(kinds.items()):
            v = [r["measured_force_N"] for r in rows if r["ok"] and r["action"] == action
                 and r["asked_force_N"] == lvl and r["measured_force_N"] is not None]
            if not v:
                continue
            x = i + (j - 0.5) * 0.36 + rng.uniform(-0.07, 0.07, len(v))
            ax.scatter(x, v, s=34, color=color, edgecolor=SURFACE, lw=1.2, zorder=3,
                       label=label if i == 0 else None)
    errs = [abs(r["measured_force_N"] - r["asked_force_N"]) / r["asked_force_N"]
            for r in rows if r["ok"] and r["measured_force_N"] is not None and r["asked_force_N"]]
    ax.set_yscale("log")
    ax.set_yticks([2, 6, 20], ["2", "6", "20"])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(1.4, 30)
    names = {2.0: "gently\n2 N", 6.0: "no adverb\n6 N", 20.0: "firmly\n20 N"}
    ax.set_xticks(range(len(levels)), [names.get(l, f"{l:.0f} N") for l in levels])
    ax.set_xlim(-0.6, len(levels) - 0.4)
    ax.set_ylabel("measured push (N, log scale)", color=INK2, fontsize=9)
    ax.set_title("A   Force follows the word", loc="left", fontsize=11, fontweight="bold", color=INK, pad=22)
    ax.text(0, 1.02, f"dashed = asked force  ·  median error {100 * np.median(errs):.0f}%  ·  n = {len(errs)}",
            transform=ax.transAxes, fontsize=8.5, color=INK2)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", handletextpad=0.2, labelcolor=INK2)
    style(ax)


def panel_success(ax, rows):
    """Grid: tasks down, words across, % of repeats where every step worked."""
    tasks, words = [], []
    for r in rows:
        t = task_name(r)
        if t not in tasks:
            tasks.append(t)
        if r["word"] not in words:
            words.append(r["word"])
    words = [w for w in WORD_ORDER if w in words] + [w for w in words if w not in WORD_ORDER]
    M = np.full((len(tasks), len(words)), np.nan)
    N = np.zeros_like(M)
    for i, t in enumerate(tasks):
        for j, w in enumerate(words):
            reps = {}
            for r in rows:
                if task_name(r) == t and (r["word"] == w or (t.startswith("refuse") and j == words.index("(none)"))):
                    if r["prompt"].startswith("!") and w != "(none)":
                        continue
                    reps.setdefault((r["prompt"], r["repeat"]), []).append(r["ok"])
            if reps:
                M[i, j] = 100 * np.mean([all(v) for v in reps.values()])
                N[i, j] = len(reps)
    ax.imshow(np.nan_to_num(M, nan=-1), cmap=SUCCESS_CMAP, vmin=0, vmax=100, aspect="auto")
    for i in range(len(tasks)):
        for j in range(len(words)):
            if np.isnan(M[i, j]):
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color="#fafafa", zorder=1))
                ax.text(j, i, "–", ha="center", va="center", color="#c8c8c8", fontsize=9)
            else:
                txt = f"{M[i, j]:.0f}%"
                ax.text(j, i, txt, ha="center", va="center", fontsize=9,
                        color=SURFACE if M[i, j] >= 90 else INK, fontweight="bold" if M[i, j] < 100 else "normal")
    for k in range(len(tasks) + 1):                          # white gaps between cells
        ax.axhline(k - 0.5, color=SURFACE, lw=2)
    for k in range(len(words) + 1):
        ax.axvline(k - 0.5, color=SURFACE, lw=2)
    ax.set_xticks(range(len(words)), [WORD_LABEL.get(w, w) for w in words], fontsize=9)
    ax.set_yticks(range(len(tasks)), tasks, fontsize=9, color=INK)
    ax.tick_params(length=0, colors=INK2)
    ax.tick_params(axis="y", colors=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    total_ok = sum(all(v) for v in group_repeats(rows).values())
    ax.set_title("B   Did it work?", loc="left", fontsize=11, fontweight="bold", color=INK, pad=22)
    ax.text(0, 1.02, f"{total_ok} / {len(group_repeats(rows))} runs succeeded  ·  objects moved randomly each run",
            transform=ax.transAxes, fontsize=8.5, color=INK2)


def group_repeats(rows):
    reps = {}
    for r in rows:
        reps.setdefault((r["prompt"], r["repeat"]), []).append(r["ok"])
    return reps


def panel_egg(ax, rows):
    eggs = [r for r in rows if r["object"] == "egg" and r["egg_peak_N"] is not None and not r["prompt"].startswith("!")]
    words = [w for w in WORD_ORDER if any(r["word"] == w for r in eggs)]
    rng = np.random.default_rng(1)
    ax.axhspan(BREAK_N, 60, color="#fbe4e4", zorder=0)
    ax.axhline(BREAK_N, color=CRITICAL, lw=1.2, zorder=1)
    ax.text(len(words) - 0.45, BREAK_N + 1.2, f"egg breaks · {BREAK_N:.0f} N", ha="right", fontsize=8.5, color=CRITICAL)
    for j, w in enumerate(words):
        v = np.array([r["egg_peak_N"] for r in eggs if r["word"] == w])
        b = np.array([r["egg_broken"] for r in eggs if r["word"] == w])
        x = j + rng.uniform(-0.12, 0.12, len(v))
        ax.scatter(x[~b], v[~b], s=34, color=AQUA, edgecolor=SURFACE, lw=1.2, zorder=3)
        ax.scatter(x[b], v[b], s=46, marker="X", color=CRITICAL, edgecolor=SURFACE, lw=0.8, zorder=4)
    ax.set_xticks(range(len(words)), [WORD_LABEL.get(w, w) for w in words])
    ax.set_xlim(-0.6, len(words) - 0.4)
    ax.set_ylim(0, 55)
    ax.set_ylabel("highest squeeze on the egg (N)", color=INK2, fontsize=9)
    n_broken = sum(r["egg_broken"] for r in eggs)
    ax.set_title("C   The egg survives" + (" (mostly)" if n_broken else ""), loc="left", fontsize=11, fontweight="bold", color=INK, pad=22)
    ax.text(0, 1.02, f"{len(eggs)} egg handlings  ·  {n_broken} broken (✕)",
            transform=ax.transAxes, fontsize=8.5, color=INK2)
    style(ax)


def main():
    runs = sorted((ROOT / "outputs").glob("eval_*"))
    run = Path(sys.argv[1]) if len(sys.argv) > 1 else next(r for r in reversed(runs) if (r / "trials.csv").exists())
    rows = load(run)

    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": SURFACE})
    fig = plt.figure(figsize=(16, 5.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.85, 1.3, 0.85], wspace=0.38, left=0.045, right=0.985, top=0.80, bottom=0.12)
    panel_force(fig.add_subplot(gs[0]), rows)
    panel_success(fig.add_subplot(gs[1]), rows)
    panel_egg(fig.add_subplot(gs[2]), rows)
    fig.suptitle("Say It Gently: a Franka arm that turns words like \"gently\" and \"firmly\" into force",
                 x=0.05, ha="left", fontsize=13.5, fontweight="bold", color=INK, y=0.985)

    fig.savefig(run / "results.png", dpi=200)
    fig.savefig(run / "results.svg")
    (ROOT / "docs").mkdir(exist_ok=True)
    shutil.copy(run / "results.png", ROOT / "docs" / "results.png")
    print("Saved", run / "results.png", "and docs/results.png")


if __name__ == "__main__":
    main()
