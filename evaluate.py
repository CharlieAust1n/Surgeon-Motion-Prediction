"""
Evaluate the trained models against the baselines.
"""

import copy
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import baselines
from config import (CALIB_ADAPT, CALIB_BATCH, CALIB_LR, CALIB_PARAM_LR, CALIB_PARAM_REG, CALIB_REG, CALIB_SEED,
                    CALIB_STEPS, DATA_ROOT, DEVICE, ENSEMBLE_DIRS, FOLDS, FPS, HISTORY, MAIN_DELAY_MS, OUTPUT_DIR, RESULTS_TAG,
                    TARGET_REDUCTION, TASKS)
from data_loader import load_dataset
from dataset import WindowDataset
from model import OperatorTransformer, loss_fn, predict, tip_error
from splits import make_fold

METHODS = ["model", "model_generic", "hold", "const_vel", "kalman"]
LABELS = {"model": "Model (calibrated)", "model_generic": "Model (no calibration)", "hold": "Delayed position", "const_vel": "Constant velocity",
          "kalman": "Kalman filter"}
COLORS = {"model": "#2a78d6", "model_generic": "#eb6834", "hold": "#1baf7a", "const_vel": "#eda100", "kalman": "#e87ba4"}
STYLES = {"model": "-", "model_generic": (0, (6, 2, 1, 2)), "hold": "--", "const_vel": ":", "kalman": "-."}


def calibrate(model, calib_ds, steps=CALIB_STEPS, reg=CALIB_REG, adapt=CALIB_ADAPT):
    """
    Personalize a trained model to a new surgoen using their calibration clip.
    """
    assert adapt in ("token", "token+film", "token+film+head"), f"unknown CALIB_ADAPT {adapt!r}"
    start = model.operator_tokens.weight.mean(0).detach()
    token = torch.nn.Parameter(start.clone())
    m = model if adapt == "token" else copy.deepcopy(model)
    m.eval()
    m.requires_grad_(False)
    extra = (list(m.films.parameters()) if "film" in adapt and m.use_film else []) + \
            (list(m.out_head.parameters()) if "head" in adapt else [])
    
    for p in extra:
        p.requires_grad_(True)
    init = [p.detach().clone() for p in extra]
    opt = torch.optim.Adam([{"params": [token], "lr": CALIB_LR}] +
                           ([{"params": extra, "lr": CALIB_PARAM_LR}] if extra else []))
    loader = torch.utils.data.DataLoader(calib_ds, batch_size=CALIB_BATCH, shuffle=True)
    done = 0

    while done < steps:
        for x, y, gesture, _, task in loader:
            forecast, logits = m(x.to(DEVICE), task.to(DEVICE), token)
            loss = loss_fn(forecast, y.to(DEVICE), logits, gesture.to(DEVICE), w_gesture=0.0)
            loss = loss + reg * ((token - start) ** 2).sum()
            loss = loss + CALIB_PARAM_REG * sum(((p - p0) ** 2).sum() for p, p0 in zip(extra, init))
            opt.zero_grad()
            loss.backward()
            opt.step()
            done += 1
            if done >= steps:
                break
    
    m.requires_grad_(False)
    model.requires_grad_(True)
    return m, token.detach()


def load_model(held_out, out_dir=OUTPUT_DIR):
    """
    Load the trained model for one held-out surgeon from a results folder.
    """
    ckpt = torch.load(f"{out_dir}/fold_{held_out}.pt", map_location=DEVICE, weights_only=False)
    ckpt.setdefault("seed", 0)                                    # older checkpoints were all trained with seed 0
    ckpt.setdefault("token_per", "surgeon")
    for key, default in (("use_token", True), ("use_film", True), ("history", 60)):
        ckpt.setdefault(key, default)                             # older checkpoints: full model, 2 s history
    assert ckpt["history"] == HISTORY, (f"{out_dir}/fold_{held_out}.pt was trained with HISTORY={ckpt['history']}, "
                                        f"config.py has HISTORY={HISTORY}; set them equal")
    n_tokens = ckpt.get("n_tokens", ckpt.get("n_surgeons"))       # older checkpoints: one token per surgeon
    ckpt.setdefault("token_group", list(range(n_tokens)))
    model = OperatorTransformer(n_tokens, len(TASKS), ckpt["n_gestures"], **ckpt["model_kw"],
                                use_token=ckpt["use_token"], use_film=ckpt["use_film"]).to(DEVICE)
    model.load_state_dict(ckpt["model"])
    return model, ckpt


def load_members(held_out):
    """
    Load the models that make up the ensemble for one held-out surgeon. These are
    the models in OUTPUT_DIR and ENSEMBLE_DIRS.
    """
    members = [load_model(held_out, d) for d in [OUTPUT_DIR, *ENSEMBLE_DIRS]]
    seeds = [c["seed"] for _, c in members]
    assert len(set(seeds)) == len(seeds), f"fold {held_out}: ensemble members share a seed {seeds}; check ENSEMBLE_DIRS"
    for key in ("token_per", "model_kw", "task_idx", "use_token", "use_film"):
        assert all(c[key] == members[0][1][key] for _, c in members), \
            f"fold {held_out}: ensemble members differ in {key}; they must be the same setup with different seeds"
    return members


def evaluate_fold(trials, held_out):
    """
    Evaluate one held-out surgeon.
    """
    members = load_members(held_out)
    fold = make_fold(trials, held_out, TASKS)
    first = members[0][1]
    rows = []
    for task in TASKS:
        if not fold.test[task] or not fold.calib[task]:
            print(f"  {held_out} {task}: skipped (no calibration or test trials)")
            continue
        k = first["task_idx"][task]
        calibrated, generic = {}, []

        for model, ckpt in members:
            norm = ckpt["norm"]
            test_ds = WindowDataset([(t, len(t.kin), 0, k) for t in fold.test[task]], norm=norm)
            calib_ds = WindowDataset([(t, n, 0, k) for t, n in fold.calib[task]], norm=norm)
            torch.manual_seed(CALIB_SEED)
            adapted, token = calibrate(model, calib_ds)
            avg = model.operator_tokens.weight.mean(0).detach()  # average training token = no calibration
            calibrated[f"seed{ckpt['seed']}"] = predict(adapted, test_ds, norm, DEVICE, token)
            generic.append(predict(model, test_ds, norm, DEVICE, avg))
            del adapted
        
        hist, fut = test_ds.positions()  # positions in mm: the same for every member
        preds = {"model": np.mean(list(calibrated.values()), axis=0), # ensemble = average of predictions
                 "model_generic": np.mean(generic, axis=0),
                 **baselines.run_all(hist, first["baseline_params"])} # baselines from the first folder
        
        if len(members) > 1:
            preds.update(calibrated)
        for method, pred in preds.items():
            for step, e in enumerate(tip_error(pred, fut)):
                rows.append({"fold": held_out, "task": task, "method": method,
                             "delay_ms": round((step + 1) * 1000 / FPS), "err_mm": e, "n_windows": len(test_ds)})
        main = MAIN_DELAY_MS * FPS // 1000 - 1
        print(f"  {held_out} {task:15s} @{MAIN_DELAY_MS} ms: " +
              ", ".join(f"{m} {tip_error(p, fut)[main]:.2f}" for m, p in preds.items()))
    return rows


def summarize(rows, methods=METHODS):
    """
    Average the results over the held-out surgeons.
    """
    delays = sorted({r["delay_ms"] for r in rows})
    folds = sorted({r["fold"] for r in rows})
    out = {}
    for m in methods:
        per_fold = []
        for f in folds:
            sub = [r for r in rows if r["method"] == m and r["fold"] == f]
            per_fold.append([np.average([r["err_mm"] for r in sub if r["delay_ms"] == d],
                                        weights=[r["n_windows"] for r in sub if r["delay_ms"] == d]) for d in delays])
        per_fold = np.array(per_fold)
        out[m] = (np.array(delays), per_fold.mean(0), per_fold.std(0), per_fold)
    return out


def report(rows):
    """
    Prints the 500 ms results table and saves the error-vs-delay plot.
    """
    s = summarize(rows)
    i = list(s["hold"][0]).index(round(MAIN_DELAY_MS))
    hold = s["hold"][1][i]
    print(f"\nError at {MAIN_DELAY_MS} ms (mean +- std over {len({r['fold'] for r in rows})} held-out surgeons):")

    for m in METHODS:
        mean, std = s[m][1][i], s[m][2][i]
        print(f"  {LABELS[m]:24s} {mean:.2f} +- {std:.2f} mm   (change vs hold: {100 * (mean / hold - 1):+.1f}%)")
    
    beat = int((s["model"][3][:, i] < s["hold"][3][:, i]).sum())
    print(f"Held-out surgeons where the model beats hold: {beat}/{len(s['model'][3])}")
    seeds = sorted({r["method"] for r in rows if r["method"].startswith("seed")}, key=lambda m: int(m[4:]))

    if seeds:
        single = summarize(rows, seeds)
        means = np.array([single[m][1][i] for m in seeds])
        for m, v in zip(seeds, means):
            print(f"  single model {m:10s} {v:.2f} mm   (change vs hold: {100 * (v / hold - 1):+.1f}%)")
        print(f"Single models: {means.mean():.2f} +- {means.std():.2f} mm over {len(seeds)} seeds "
              f"({100 * (means.mean() / hold - 1):+.1f}% vs hold); ensemble of {len(seeds)}: "
              f"{s['model'][1][i]:.2f} mm ({100 * (s['model'][1][i] / hold - 1):+.1f}%)")
    
    red = 100 * (1 - s["model"][1][i] / hold)
    print(f"Target ({TARGET_REDUCTION}% below hold): {'MET' if red >= TARGET_REDUCTION else 'NOT MET'} ({red:.1f}%)")

    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    for m in METHODS:
        d, mean, std, _ = s[m]
        ax.plot(d, mean, linestyle=STYLES[m], color=COLORS[m], lw=2, label=LABELS[m])
        ax.fill_between(d, mean - std, mean + std, color=COLORS[m], alpha=0.12, lw=0)
    ax.axvline(MAIN_DELAY_MS, color="#6b6a64", lw=1, ls=":")
    ax.set(xlabel="Network delay (ms)", ylabel="Mean tool-tip error (mm)", xlim=(0, 1000), ylim=(0, None),
           title="Tool-tip error vs. delay (held-out surgeons, mean +- std)")
    ax.grid(True, color="#e4e3de")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/error_vs_delay{RESULTS_TAG}.png")
    print(f"Saved {OUTPUT_DIR}/results{RESULTS_TAG}.csv and {OUTPUT_DIR}/error_vs_delay{RESULTS_TAG}.png")


if __name__ == "__main__":
    trials, _ = load_dataset(DATA_ROOT, TASKS)
    folds = sorted({t.surgeon for t in trials}) if FOLDS == "all" else FOLDS
    rows = [r for s in folds for r in evaluate_fold(trials, s)]
    with open(f"{OUTPUT_DIR}/results{RESULTS_TAG}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    report(rows)
