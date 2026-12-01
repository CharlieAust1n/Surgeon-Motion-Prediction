"""
Direction-change analysis: is the model's gain over hold kept when the surgeon changes direction?
"""

import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import baselines
from config import CALIB_SEED, DATA_ROOT, DEVICE, FOLDS, FPS, MAIN_DELAY_MS, OUTPUT_DIR, RESULTS_TAG, TASKS, UNLABELED
from data_loader import load_dataset
from dataset import WindowDataset
from evaluate import COLORS, LABELS, calibrate, load_members
from model import predict
from splits import make_fold

BEFORE_MS = 200 # recent motion direction: last 200 ms before the delay starts
MIN_SPEED = 5.0 # mm/s; slower counts as not moving
ANGLE_BINS = (0, 30, 60, 90, 135, 180) # turn angle bins (degrees)
METHODS = ["model", "hold", "const_vel", "kalman"]

STEP = MAIN_DELAY_MS * FPS // 1000 - 1 # index of the MAIN_DELAY_MS frame in the forecast
BACK = BEFORE_MS * FPS // 1000  # frames in the "before" interval
TURN_CATS = [f"turn {a}-{b}" for a, b in zip(ANGLE_BINS[:-1], ANGLE_BINS[1:])]
CATEGORIES = TURN_CATS + ["start", "stop", "still"]
GESTURE_CATS = ["gesture change", "same gesture"]


def motion_category(hist, fut):
    """
    Label what each arm does during the delay, for every test window.
    """
    now = hist[:, -1]
    v_before = (now - hist[:, -1 - BACK]) / (BACK / FPS)
    v_after = (fut[:, STEP] - now) / ((STEP + 1) / FPS)
    s_b, s_a = np.linalg.norm(v_before, axis=-1), np.linalg.norm(v_after, axis=-1)
    cos = (v_before * v_after).sum(-1) / np.maximum(s_b * s_a, 1e-9)
    angle = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    turn_idx = np.clip(np.digitize(angle, ANGLE_BINS[1:-1]), 0, len(TURN_CATS) - 1)
    cats = np.array(TURN_CATS, dtype=object)[turn_idx]
    mb, ma = s_b >= MIN_SPEED, s_a >= MIN_SPEED
    cats[~mb & ma], cats[mb & ~ma], cats[~mb & ~ma] = "start", "stop", "still"
    return cats


def gesture_category(test_ds):
    """
    Label whether the surgeon's gesture changes during the delay, for every test window.
    """
    out = []
    for i, t in test_ds.index:
        labels = test_ds.items[i][0].labels
        a, b = labels[t - 1], labels[t + STEP]
        out.append(None if UNLABELED in (a, b) else ("gesture change" if a != b else "same gesture"))
    return np.array(out, dtype=object)


def ensemble_predictions(members, fold, task):
    """
    Predict one task's test windows for one held-out surgeon with the calibrated ensemble.
    """
    first = members[0][1]
    k = first["task_idx"][task]
    preds = []
    for model, ckpt in members:
        norm = ckpt["norm"]
        test_ds = WindowDataset([(t, len(t.kin), 0, k) for t in fold.test[task]], norm=norm)
        calib_ds = WindowDataset([(t, n, 0, k) for t, n in fold.calib[task]], norm=norm)
        torch.manual_seed(CALIB_SEED)
        adapted, token = calibrate(model, calib_ds)
        preds.append(predict(adapted, test_ds, norm, DEVICE, token))
        del adapted
    hist, fut = test_ds.positions()
    return {"model": np.mean(preds, axis=0), **baselines.run_all(hist, first["baseline_params"])}, hist, fut, test_ds


def analyze_fold(trials, held_out):
    """
    Run the analysis for one held-out surgeon.
    """
    members = load_members(held_out)
    fold = make_fold(trials, held_out, TASKS)
    rows = []
    for task in TASKS:
        if not fold.test[task] or not fold.calib[task]:
            continue
        preds, hist, fut, test_ds = ensemble_predictions(members, fold, task)
        motion = motion_category(hist, fut)
        gesture = np.repeat(gesture_category(test_ds)[:, None], 2, axis=1)
        for method, pred in preds.items():
            err = np.linalg.norm(pred[:, STEP] - fut[:, STEP], axis=-1)
            for view, cats, names in (("motion", motion, CATEGORIES), ("gesture", gesture, GESTURE_CATS)):
                for c in names:
                    sel = cats == c
                    if sel.any():
                        rows.append({"fold": held_out, "task": task, "method": method, "view": view,
                                     "category": c, "err_sum": float(err[sel].sum()), "n": int(sel.sum())})
        print(f"  {held_out} {task}: {len(test_ds)} windows")
    return rows


def table(rows, view, names):
    """
    Summarize the pooled resilts for one view (motion or gesture).
    """
    total = sum(r["n"] for r in rows if r["view"] == view and r["method"] == "hold")
    out = {}
    for c in names:
        sub = [r for r in rows if r["view"] == view and r["category"] == c]
        if not sub:
            continue
        mean = {m: sum(r["err_sum"] for r in sub if r["method"] == m) / sum(r["n"] for r in sub if r["method"] == m)
                for m in METHODS}
        folds = sorted({r["fold"] for r in sub})
        per_fold = {m: [sum(r["err_sum"] for r in sub if r["method"] == m and r["fold"] == f) /
                        sum(r["n"] for r in sub if r["method"] == m and r["fold"] == f) for f in folds] for m in METHODS}
        beat = sum(a < b for a, b in zip(per_fold["model"], per_fold["hold"]))
        n = sum(r["n"] for r in sub if r["method"] == "hold")
        out[c] = (mean, n / total, beat, len(folds))
    return out


def report(rows):
    """
    Print the motion and gesture tables and save a bar chart of
    each method's error change vs hold for every label.
    """
    tables = {"motion": table(rows, "motion", CATEGORIES), "gesture": table(rows, "gesture", GESTURE_CATS)}
    for view, tab in tables.items():
        print(f"\n{view.capitalize()} view: error at {MAIN_DELAY_MS} ms (mm), change vs hold in brackets")
        print(f"  {'category':16s} {'share':>6s}  " + "  ".join(f"{m:>17s}" for m in METHODS) + "   model beats hold")
        for c, (mean, share, beat, nf) in tab.items():
            cells = "  ".join(f"{mean[m]:6.2f} ({100 * (mean[m] / mean['hold'] - 1):+6.1f}%)" for m in METHODS)
            print(f"  {c:16s} {100 * share:5.1f}%  {cells}   {beat}/{nf} surgeons")

    cats = list(tables["motion"]) + list(tables["gesture"])
    vals = {**tables["motion"], **tables["gesture"]}
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=150)
    shown = [m for m in METHODS if m != "hold"]
    width = 0.8 / len(shown)
    x = np.arange(len(cats))

    for j, m in enumerate(shown):
        ch = [100 * (vals[c][0][m] / vals[c][0]["hold"] - 1) for c in cats]
        ax.bar(x + (j - (len(shown) - 1) / 2) * width, ch, width, color=COLORS[m],
               label=LABELS[m].replace(" (calibrated)", " (ensemble, calibrated)"))

    ax.axhline(0, color="#6b6a64", lw=1)
    ax.axvline(len(tables["motion"]) - 0.5, color="#c9c8c2", lw=1, ls=":")
    ax.set_xticks(x, [f"{c}\n{100 * vals[c][1]:.0f}%" for c in cats], fontsize=8)
    ax.set(ylabel=f"Error change vs. delayed position at {MAIN_DELAY_MS} ms (%)",
           title="Where does each method help? (below 0 = better than hold; % = share of windows)")
    ax.grid(True, axis="y", color="#e4e3de")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/direction{RESULTS_TAG}.png")
    print(f"\nSaved {OUTPUT_DIR}/direction{RESULTS_TAG}.csv and {OUTPUT_DIR}/direction{RESULTS_TAG}.png")


if __name__ == "__main__":
    trials, _ = load_dataset(DATA_ROOT, TASKS)
    folds = sorted({t.surgeon for t in trials}) if FOLDS == "all" else FOLDS
    rows = [r for s in folds for r in analyze_fold(trials, s)]
    with open(f"{OUTPUT_DIR}/direction{RESULTS_TAG}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    report(rows)
