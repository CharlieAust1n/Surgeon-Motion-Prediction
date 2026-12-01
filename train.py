"""
Trains one model per held-out surgeon (8 folds), each on the other 7 surgeons.
"""

import math
from pathlib import Path

import numpy as np
import torch

import baselines
from config import (BASELINE_TUNE_SAMPLES, BATCH_SIZE, DATA_ROOT, DEVICE, EPOCHS, FOLDS, FPS, GRAD_CLIP, HISTORY, LR,
                    MAIN_DELAY_MS, MODEL, NUM_WORKERS, OUTPUT_DIR, PATIENCE, SEED, SKIP_TRAINED, TASKS, TOKEN_PER,
                    TRAIN_STRIDE, USE_FILM, USE_TOKEN, VAL_STRIDE, W_GESTURE, WEIGHT_DECAY)
from data_loader import load_dataset
from dataset import WindowDataset, fit_normalizer
from model import OperatorTransformer, group_table, loss_fn, predict, tip_error
from splits import make_fold


def train_fold(trials, gesture_to_idx, held_out):
    """
    Trains the model for one held-out surgeon.
    Builds the split, the operator token, the normalizer, and the baseline settings all from the
    training trials only.
    """
    torch.manual_seed(SEED)
    fold = make_fold(trials, held_out, TASKS)
    t_idx = {t: i for i, t in enumerate(TASKS)}
    
    # Tokens: one per surgeon, per (surgeon, task), or per trial. Groups: surgeon, or (surgeon, task).
    # Validation trials have no token of their own, so they use their group's mean token.
    group_key = (lambda t: t.surgeon) if TOKEN_PER == "surgeon" else (lambda t: (t.surgeon, t.task))
    token_key = {"surgeon": lambda t: t.surgeon, "surgeon_task": lambda t: (t.surgeon, t.task),
                 "trial": lambda t: t.name}[TOKEN_PER]
    groups = sorted({group_key(t) for t in fold.train})
    g_idx = {g: i for i, g in enumerate(groups)}
    keys = sorted({token_key(t) for t in fold.train})
    k_idx = {k: i for i, k in enumerate(keys)}
    token_group = [0] * len(keys)
    for t in fold.train:
        token_group[k_idx[token_key(t)]] = g_idx[group_key(t)]

    train_ds = WindowDataset([(t, len(t.kin), k_idx[token_key(t)], t_idx[t.task]) for t in fold.train], TRAIN_STRIDE)
    norm = fit_normalizer(train_ds)
    train_ds.norm = norm
    val_ds = WindowDataset([(t, len(t.kin), g_idx[group_key(t)], t_idx[t.task]) for t in fold.val], VAL_STRIDE, norm)

    step = MAIN_DELAY_MS * FPS // 1000 - 1
    hist, fut = train_ds.positions()
    sub = np.random.default_rng(SEED).choice(len(hist), min(BASELINE_TUNE_SAMPLES, len(hist)), replace=False)
    baseline_params = baselines.tune(hist[sub], fut[sub], step)
    del hist, fut

    val_hist, val_fut = val_ds.positions()
    hold_err = tip_error(baselines.hold(val_hist), val_fut).mean()
    print(f"\nFold {held_out} (seed {SEED}, token {USE_TOKEN}, FiLM {USE_FILM}, gesture weight {W_GESTURE}, "
          f"history {HISTORY}): {len(train_ds)} train / {len(val_ds)} val windows, {len(keys)} tokens, "
          f"val hold error {hold_err:.3f} mm (all delays)")

    model = OperatorTransformer(len(keys), len(TASKS), len(gesture_to_idx), **MODEL,
                                use_token=USE_TOKEN, use_film=USE_FILM).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loader = torch.utils.data.DataLoader(train_ds, BATCH_SIZE, shuffle=True, drop_last=True, num_workers=NUM_WORKERS)
    total = EPOCHS * len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / total)))

    best, bad = float("inf"), 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for x, y, gesture, token_idx, task in loader:
            x, y, gesture, task = x.to(DEVICE), y.to(DEVICE), gesture.to(DEVICE), task.to(DEVICE)
            forecast, logits = model(x, task, model.operator_tokens(token_idx.to(DEVICE)))
            loss = loss_fn(forecast, y, logits, gesture)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            sched.step()

        with torch.no_grad():
            table = group_table(model, token_group)
        err = tip_error(predict(model, val_ds, norm, DEVICE, table=table), val_fut)
        print(f"epoch {epoch:2d}  last batch loss {loss.item():.4f}  val {err.mean():.3f} mm "
              f"(@{MAIN_DELAY_MS} ms {err[step]:.3f})  hold {hold_err:.3f}")
        if err.mean() < best:
            best, bad = err.mean(), 0
            torch.save({"model": model.state_dict(), "model_kw": MODEL, "norm": norm,
                        "n_tokens": len(keys), "token_per": TOKEN_PER, "token_group": token_group,
                        "groups": groups, "n_gestures": len(gesture_to_idx),
                        "task_idx": t_idx, "baseline_params": baseline_params, "seed": SEED,
                        "use_token": USE_TOKEN, "use_film": USE_FILM, "w_gesture": W_GESTURE, "history": HISTORY},
                       f"{OUTPUT_DIR}/fold_{held_out}.partial.pt")
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    # Only a finished fold gets the final name, so an interrupted fold is retrained next time
    Path(f"{OUTPUT_DIR}/fold_{held_out}.partial.pt").replace(f"{OUTPUT_DIR}/fold_{held_out}.pt")
    print(f"Fold {held_out}: best val {best:.3f} mm vs hold {hold_err:.3f} mm")


if __name__ == "__main__":
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    trials, gesture_to_idx = load_dataset(DATA_ROOT, TASKS)
    folds = sorted({t.surgeon for t in trials}) if FOLDS == "all" else FOLDS
    for s in folds:
        if SKIP_TRAINED and Path(f"{OUTPUT_DIR}/fold_{s}.pt").exists():
            print(f"Fold {s}: already trained, skipping (set SKIP_TRAINED = False to retrain)")
            continue
        train_fold(trials, gesture_to_idx, s)
