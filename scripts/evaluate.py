"""Phase 6: run a file of prompts many times and get the numbers.

  python scripts/evaluate.py eval_commands.txt                 5 repeats per prompt (default)
  python scripts/evaluate.py eval_commands.txt --repeats 20    more repeats = more trustworthy numbers
  python scripts/evaluate.py my_prompts.txt --jitter 0.03      move objects up to 3 cm each repeat
  python scripts/evaluate.py eval_commands.txt --parser auto   use the LLM backup for odd prompts

Start a line with ! if the robot SHOULD refuse it (e.g. "!put the banana on the box"): refusing counts as success.

Each repeat starts from a fresh table with every object nudged up to --jitter metres (random, but the same
seed gives the same nudges, so runs can be compared). No window, so it runs fast.

Saves in outputs/eval_<time>/:
  trials.csv     one row per step of every repeat (all the numbers)
  summary.csv    one row per prompt: success rate, average forces, time
  summary.png    success rate per prompt + measured force vs asked force per adverb
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np

from adverbs import split_steps
from scene_graph import load_scene
from skills import run_command

ROOT = Path(__file__).resolve().parent.parent
OBJECTS = ["egg", "box", "sponge", "block_red", "block_green", "block_blue", "bowl"]


def nudge(model, data, rng, jitter, min_gap=0.09):
    """Move each object up to `jitter` m in x and y, keeping them apart, then let them settle."""
    import mujoco
    placed = []
    for name in OBJECTS:
        b = model.body(name).id
        adr = model.jnt_qposadr[model.body_jntadr[b]]
        base = data.qpos[adr:adr + 2].copy()
        for _ in range(50):
            xy = base + rng.uniform(-jitter, jitter, 2)
            if all(np.linalg.norm(xy - p) > min_gap for p in placed):
                break
        data.qpos[adr:adr + 2] = xy
        placed.append(xy)
    mujoco.mj_forward(model, data)
    for _ in range(int(0.5 / model.opt.timestep)):          # settle, arm held up by gravity compensation
        data.ctrl[:7] = data.qfrc_bias[:7]
        mujoco.mj_step(model, data)


def measured_force(r):
    s = r.get("stats") or {}
    return s.get("wipe_force_N", s.get("press_force_N"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--jitter", type=float, default=0.02, help="max random shift of each object, metres")
    ap.add_argument("--parser", default="rules", choices=["rules", "auto", "ollama"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    prompts = [l.strip() for l in open(args.file) if l.strip() and not l.strip().startswith("#")]
    out = ROOT / "outputs" / time.strftime("eval_%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    rng = np.random.default_rng(args.seed)
    rows = []
    t_start = time.time()
    total = len(prompts) * args.repeats
    print(f"{len(prompts)} prompts x {args.repeats} repeats = {total} runs\n")

    for pi, prompt in enumerate(prompts):
        expect_refusal = prompt.startswith("!")
        text = prompt.lstrip("!").strip()
        for rep in range(args.repeats):
            model, data = load_scene()
            nudge(model, data, rng, args.jitter)
            steps = split_steps(text)
            all_ok, last_object = True, None
            for si, step in enumerate(steps):
                try:
                    r = run_command(step, model=model, data=data, parser=args.parser, previous_object=last_object)
                    last_object = r.get("object") or last_object
                except Exception as e:
                    r = {"ok": False, "message": f"error: {type(e).__name__}: {e}"}
                st = r.get("settings", {})
                rows.append({
                    "prompt": prompt, "repeat": rep, "step": si + 1, "step_text": step,
                    "action": r.get("action"), "object": r.get("object"), "target": r.get("target"),
                    "adverbs": " ".join(r.get("adverbs") or []) or "(none)",
                    "ok": bool(r["ok"]), "message": r["message"],
                    "asked_force_N": st.get("force"), "measured_force_N": measured_force(r),
                    "push_peak_N": (r.get("stats") or {}).get("push_peak_N"),
                    "grip_N": st.get("grip"), "egg_peak_N": r.get("egg_peak_N"), "egg_broken": r.get("egg_broken"),
                    "time_s": r.get("time_s"), "fragile_slowdown": bool(r.get("note")),
                })
                refused = not r["ok"] and r.get("time_s") is None and not r["message"].startswith("error")
                if expect_refusal:
                    rows[-1]["ok"] = refused                    # for these, refusing is the right answer
                    rows[-1]["message"] = ("refused as expected: " if refused else "should have refused: ") + r["message"]
                all_ok &= rows[-1]["ok"]
                if not r["ok"]:
                    break
            done = pi * args.repeats + rep + 1
            eta = (time.time() - t_start) / done * (total - done)
            print(f"[{done:3d}/{total}] {'OK ' if all_ok else 'X  '} {prompt[:70]:70s}  "
                  f"(about {eta / 60:.0f} min left)", flush=True)

    with open(out / "trials.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    # ---- summary per prompt: a repeat counts as a success only if every step worked
    summary = []
    for prompt in prompts:
        pr = [r for r in rows if r["prompt"] == prompt]
        reps = sorted({r["repeat"] for r in pr})
        n_steps = 1 if prompt.startswith("!") else len(split_steps(prompt))
        success = [sum(1 for r in pr if r["repeat"] == k and r["ok"]) == n_steps for k in reps]
        meas = [r["measured_force_N"] for r in pr if r["measured_force_N"] is not None and r["ok"]]
        eggs = [r["egg_peak_N"] for r in pr if r["object"] == "egg" and r["egg_peak_N"] is not None]
        times = [r["time_s"] for r in pr if r["time_s"] is not None]
        summary.append({
            "prompt": prompt, "repeats": len(reps), "success_rate": round(float(np.mean(success)), 2),
            "asked_force_N": pr[0]["asked_force_N"],
            "measured_force_mean_N": round(float(np.mean(meas)), 2) if meas else None,
            "measured_force_sd_N": round(float(np.std(meas)), 2) if meas else None,
            "egg_peak_max_N": max(eggs) if eggs else None,
            "eggs_broken": sum(1 for r in pr if r["egg_broken"]),
            "time_mean_s": round(float(np.mean(times)), 1) if times else None,
            "common_failure": max({r["message"] for r in pr if not r["ok"]},
                                  key=lambda m: sum(r["message"] == m for r in pr), default=""),
        })
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summary[0].keys())
        w.writeheader()
        w.writerows(summary)

    print(f"\n{'prompt':60s} {'success':>8s} {'asked':>6s} {'measured':>14s} {'egg max':>8s}")
    for s in summary:
        m = f"{s['measured_force_mean_N']:.1f} ± {s['measured_force_sd_N']:.1f}" if s["measured_force_mean_N"] is not None else "-"
        print(f"{s['prompt'][:60]:60s} {100 * s['success_rate']:7.0f}% {s['asked_force_N'] or 0:6.0f} {m:>14s} "
              f"{s['egg_peak_max_N'] if s['egg_peak_max_N'] is not None else '-':>8}")
    plot(summary, rows, out / "summary.png")
    print(f"\nSaved trials.csv, summary.csv, summary.png in {out}  ({(time.time() - t_start) / 60:.1f} min)")
    os._exit(0)


def plot(summary, rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 0.45 * len(summary) + 2.5),
                                   gridspec_kw={"width_ratios": [1.3, 1]})
    names = [s["prompt"] if len(s["prompt"]) < 55 else s["prompt"][:52] + "..." for s in summary][::-1]
    rates = [100 * s["success_rate"] for s in summary][::-1]
    ax1.barh(names, rates, color=["#4C9BE8" if r >= 80 else "#F2A541" if r >= 50 else "#D1495B" for r in rates])
    for i, r in enumerate(rates):
        ax1.text(r + 1, i, f"{r:.0f}%", va="center", fontsize=8)
    ax1.set(xlim=(0, 110), xlabel="success rate (%)", title=f"Did it work? ({summary[0]['repeats']} repeats each, objects nudged)")
    ax1.tick_params(axis="y", labelsize=8)

    # measured vs asked force, grouped by the asked force (2 N gentle, 6 N normal, 20 N firm)
    groups = {}
    for r in rows:
        if r["ok"] and r["measured_force_N"] is not None:
            groups.setdefault(r["asked_force_N"], []).append(r["measured_force_N"])
    keys = sorted(groups)
    if keys:
        ax2.boxplot([groups[k] for k in keys])
        ax2.set_xticks(range(1, len(keys) + 1), [f"asked {k:.0f} N" for k in keys])
        for i, k in enumerate(keys, 1):
            ax2.hlines(k, i - 0.35, i + 0.35, colors="k", linestyles="dashed", linewidth=1)
    ax2.set(ylabel="measured push (N)", title="Force: what the word asked vs what was measured (dashed = asked)")
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    main()
