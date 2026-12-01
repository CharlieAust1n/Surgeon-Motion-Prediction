"""
Used for the personalization study, all tunable settings are in config.py
"""

import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import baselines
from config import (CALIB_ADAPT, DATA_ROOT, FOLDS, FPS, HISTORY, HORIZON, MAIN_DELAY_MS, OUTPUT_DIR, PERS_CALIB_SECS,
                    PERS_CHECKS, PERS_LOOSE_REG, PERS_LOOSE_STEPS, PERS_ORACLE_STEPS, RESULTS_TAG, SEED, TASKS,
                    VAL_STRIDE)
from data_loader import load_dataset
from dataset import WindowDataset
from evaluate import calibrate, load_model
from model import group_table, predict, tip_error
from splits import make_fold

STEP = MAIN_DELAY_MS * FPS // 1000 - 1


def first_seconds(pieces, seconds):
    """
    Curs the calibration clip down to its first seconds, using the same
    rule as splits.py
    """
    out, remaining = [], round(seconds * FPS)
    for trial, n in pieces:
        take = min(n, remaining)
        if take < HISTORY + HORIZON:
            break
        out.append((trial, take))
        remaining -= take
        if remaining <= 0:
            break
    return out


def row(fold, task, check, setting, pred, fut, calib_sec=""):
    """
    Returns one result row.
    """
    err = tip_error(pred, fut)
    return {"fold": fold, "task": task, "check": check, "setting": setting, "calib_sec": calib_sec,
            "err_all_mm": float(err.mean()), "err_500_mm": float(err[STEP]), "n_windows": len(fut)}


def check_a(model, ckpt, fold):
    """
    Experiment to see if the network uses the operator token, by comparing predictions made
    with the surgeon's own vs the average token vs another surgeon's token.
    """
    device = next(model.parameters()).device
    generic = model.operator_tokens.weight.mean(0).detach()
    with torch.no_grad():
        table = group_table(model, ckpt["token_group"])
    groups = ckpt.get("groups") or sorted({t.surgeon for t in fold.train})
    per_task = isinstance(groups[0], (tuple, list))
    g_idx = {tuple(g) if per_task else g: i for i, g in enumerate(groups)}
    key = lambda surgeon, task: (surgeon, task) if per_task else surgeon
    surgeons = sorted({g[0] if per_task else g for g in groups})

    def other(surgeon, task):
        """
        The next training surgeon, in alphabetical order, who has a token
        for the current task.
        """
        i = surgeons.index(surgeon)
        for j in range(1, len(surgeons)):
            k = key(surgeons[(i + j) % len(surgeons)], task)
            if k in g_idx:
                return g_idx[k]

    rows = []
    for task in TASKS:
        val = [t for t in fold.val if t.task == task]
        if not val:
            continue
        k = ckpt["task_idx"][task]
        own = WindowDataset([(t, len(t.kin), g_idx[key(t.surgeon, task)], k) for t in val], VAL_STRIDE, ckpt["norm"])
        oth = WindowDataset([(t, len(t.kin), other(t.surgeon, task), k) for t in val], VAL_STRIDE, ckpt["norm"])
        hist, fut = own.positions()
        rows += [row(fold.held_out, task, "A", "own token", predict(model, own, ckpt["norm"], device, table=table), fut),
                 row(fold.held_out, task, "A", "average token", predict(model, own, ckpt["norm"], device, generic), fut),
                 row(fold.held_out, task, "A", "other surgeon's token", predict(model, oth, ckpt["norm"], device, table=table), fut),
                 row(fold.held_out, task, "A", "hold", baselines.hold(hist), fut)]
    return rows


def check_b_c(model, ckpt, fold):
    """
    Checks B and C, on the held-out surgeon's test trial.
    
    B: the best possible calibration, fitted directly on the test trials.
    C: calibration with clips of differnet lengths, plus one looser setting without the pull back
    towards the average token.
    """
    device = next(model.parameters()).device
    norm, rows = ckpt["norm"], []
    for task in TASKS:
        if not fold.test[task] or not fold.calib[task]:
            continue
        k = ckpt["task_idx"][task]
        test = WindowDataset([(t, len(t.kin), 0, k) for t in fold.test[task]], norm=norm)
        hist, fut = test.positions()
        generic = model.operator_tokens.weight.mean(0).detach()
        rows += [row(fold.held_out, task, "base", "hold", baselines.hold(hist), fut),
                 row(fold.held_out, task, "base", "no calibration", predict(model, test, norm, device, generic), fut, 0)]
        if "B" in PERS_CHECKS:
            torch.manual_seed(SEED)
            adapted, token = calibrate(model, test, steps=PERS_ORACLE_STEPS, reg=0.0)
            rows.append(row(fold.held_out, task, "B", "best possible (fit on test)", predict(adapted, test, norm, device, token), fut))
        if "C" in PERS_CHECKS:
            settings = [("normal", sec, None, None) for sec in PERS_CALIB_SECS]
            settings.append(("loose", max(PERS_CALIB_SECS), PERS_LOOSE_STEPS, PERS_LOOSE_REG))
            for name, sec, steps, reg in settings:
                pieces = first_seconds(fold.calib[task], sec)
                calib = WindowDataset([(t, n, 0, k) for t, n in pieces], norm=norm)
                torch.manual_seed(SEED)
                kw = {} if steps is None else {"steps": steps, "reg": reg}
                adapted, token = calibrate(model, calib, **kw)
                actual = round(sum(n for _, n in pieces) / FPS, 1)
                rows.append(row(fold.held_out, task, "C", f"{name} {sec}s", predict(adapted, test, norm, device, token), fut, actual))
    return rows


def fold_means(rows, check, setting, metric):
    """
    Returns each held-out surgeon's error for one check and setting, averaged over tasks.
    """
    folds = sorted({r["fold"] for r in rows})
    vals = []
    for f in folds:
        sub = [r for r in rows if r["fold"] == f and r["check"] == check and r["setting"] == setting]
        if sub:
            vals.append(np.average([r[metric] for r in sub], weights=[r["n_windows"] for r in sub]))
    return np.array(vals)


def report(rows):
    """
    Prints the results of the three checks and saves the plot of error against calibration length.
    """
    m = "err_500_mm"
    print(f"\nAll errors at {MAIN_DELAY_MS} ms, mean +- std over held-out surgeons. Calibration adapts: {CALIB_ADAPT}")

    if any(r["check"] == "A" for r in rows):
        print("\nA. Does the network use the token? (validation trials of the training surgeons)")
        hold = fold_means(rows, "A", "hold", m)

        for s in ("own token", "average token", "other surgeon's token"):
            v = fold_means(rows, "A", s, m)
            print(f"  {s:24s} {v.mean():.3f} +- {v.std():.3f} mm  (vs hold {100 * (v.mean() / hold.mean() - 1):+.1f}%)")

    hold = fold_means(rows, "base", "hold", m)
    gen = fold_means(rows, "base", "no calibration", m)
    print("\nB/C. Held-out surgeons (test trials)")
    lines = [("base", "hold"), ("base", "no calibration")]

    if "C" in PERS_CHECKS:
        lines += [("C", f"normal {sec}s") for sec in PERS_CALIB_SECS] + [("C", f"loose {max(PERS_CALIB_SECS)}s")]
    if "B" in PERS_CHECKS:
        lines.append(("B", "best possible (fit on test)"))
    
    for check, label in lines:
        setting = label
        v = fold_means(rows, check, setting, m)
        print(f"  {label:28s} {v.mean():.3f} +- {v.std():.3f} mm  (vs hold {100 * (v.mean() / hold.mean() - 1):+.1f}%, "
              f"vs no calibration {100 * (v.mean() / gen.mean() - 1):+.1f}%)")

    normal = [r for r in rows if r["check"] == "C" and r["setting"].startswith("normal")]
    if normal:
        secs = sorted(PERS_CALIB_SECS)
        x = [0] + [np.mean([r["calib_sec"] for r in normal if r["setting"] == f"normal {s}s"]) for s in secs]
        y = [gen.mean()] + [fold_means(rows, "C", f"normal {s}s", m).mean() for s in secs]
        fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
        ax.plot(x, y, "-o", color="#2a78d6", lw=2, label="Model, calibrated (0 s = no calibration)")
        ax.axhline(hold.mean(), color="#1baf7a", ls="--", lw=2, label="Delayed position (hold)")

        if any(r["check"] == "B" for r in rows):
            ax.axhline(fold_means(rows, "B", "best possible (fit on test)", m).mean(), color="#6b6a64", ls=":", lw=2,
                       label="Best possible token (upper bound)")
            
        ax.set(xlabel="Calibration length (s, actual)", ylabel=f"Mean tool-tip error at {MAIN_DELAY_MS} ms (mm)",
               title="Personalization: error vs. calibration length (held-out surgeons)")
        ax.grid(True, color="#e4e3de")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(f"{OUTPUT_DIR}/personalization_calibration{RESULTS_TAG}.png")
        
    print(f"\nSaved {OUTPUT_DIR}/personalization{RESULTS_TAG}.csv" +
          (f" and {OUTPUT_DIR}/personalization_calibration{RESULTS_TAG}.png" if normal else ""))


if __name__ == "__main__":
    trials, _ = load_dataset(DATA_ROOT, TASKS)
    folds = sorted({t.surgeon for t in trials}) if FOLDS == "all" else FOLDS
    rows = []
    for s in folds:
        model, ckpt = load_model(s)
        fold = make_fold(trials, s, TASKS)
        if "A" in PERS_CHECKS:
            rows += check_a(model, ckpt, fold)
        rows += check_b_c(model, ckpt, fold)
        print(f"  surgeon {s} done")
    with open(f"{OUTPUT_DIR}/personalization{RESULTS_TAG}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    report(rows)
