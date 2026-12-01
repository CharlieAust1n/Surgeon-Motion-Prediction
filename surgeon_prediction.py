"""
Reproduces the report's results with one command.
"""

import csv
import importlib
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

# What to run
STEPS = ("seeds", "ensemble", "single", "ablations", "direction")   # add "personalization" for Table 2 (~1.5 h)
SKIP_DONE = True # skip an evaluation whose result file already exists

# The final model's settings
FINAL = dict(FOLDS="all", SKIP_TRAINED=True, TOKEN_PER="surgeon", USE_TOKEN=True, USE_FILM=True, W_GESTURE=0.2,
             HISTORY=60, LR=3e-4, WEIGHT_DECAY=0.01, TRAIN_STRIDE=3, PATIENCE=3, EPOCHS=40, BATCH_SIZE=256,
             CALIB_SEC=60, CALIB_ADAPT="token+film", CALIB_SEED=0, SEED=0, ENSEMBLE_DIRS=[], RESULTS_TAG="_film")
FINAL_MODEL = dict(d_model=512, n_heads=8, n_enc=3, n_dec=2, d_token=16, dropout=0.1)
ABLATIONS = {"nogesture": dict(W_GESTURE=0.0), "nofilm": dict(USE_FILM=False), "notoken": dict(USE_TOKEN=False),
             "hist1s": dict(HISTORY=30), "hist4s": dict(HISTORY=120)}

CONFIG = Path(__file__).with_name("config.py")
HERE = CONFIG.parent


def set_config(**settings):
    """
    Changes one-line settings in config.py
    """
    text = CONFIG.read_text()
    for name, value in settings.items():
        text, n = re.subn(rf"^{name} = .*?(?=\s*#|$)", lambda m: f"{name} = {value!r}", text, count=1, flags=re.M)
        if n == 0:
            text = text.rstrip("\n") + f"\n{name} = {value!r}\n"
    CONFIG.write_text(text)


def set_model(**settings):
    """
    Change entries of the multi-line MODEL = dict(...) in config.py.
    """
    text = CONFIG.read_text()
    for name, value in settings.items():
        text, n = re.subn(rf"^(\s+{name}=)[^,\n]+", lambda m: f"{m.group(1)}{value!r}", text, count=1, flags=re.M)
        assert n == 1, f"MODEL entry {name} not found in config.py"
    CONFIG.write_text(text)


def run(script):
    """
    Run one of the project's scripts as a seperate process, using the current config.py,
    and stop if it fails.
    """
    print(f"\n>>> python {script}", flush=True)
    subprocess.run([sys.executable, script], cwd=HERE, check=True)


def at500(path, method="model"):
    """
    Reads one method's 500 ms result from a results file, summarized the same way as evaluate.py.
    """
    sums = defaultdict(lambda: [0.0, 0])
    with open(path) as f:
        for r in csv.DictReader(f):
            if int(r["delay_ms"]) == 500 and r["method"] in (method, "hold"):
                s = sums[(r["fold"], r["method"])]
                s[0] += float(r["err_mm"]) * int(r["n_windows"])
                s[1] += int(r["n_windows"])
    folds = sorted({f for f, _ in sums})
    per = {m: [sums[(f, m)][0] / sums[(f, m)][1] for f in folds] for m in (method, "hold")}
    err, hold = sum(per[method]) / len(folds), sum(per["hold"]) / len(folds)
    return err, 100 * (err / hold - 1), sum(a < b for a, b in zip(per[method], per["hold"])), len(folds)


def summary(base):
    """
    Prints the 500 ms summary table for every result file that exists (the models, the baselines, and the ablations).
    """
    rows = [("Ensemble of 3 (final)", f"{base}/results_film_ens3.csv", "model"),
            ("Ensemble, no calibration", f"{base}/results_film_ens3.csv", "model_generic"),
            ("Single model, seed 0", f"{base}/results_film.csv", "model"),
            ("Single model, seed 1", f"{base}/results_film_ens3.csv", "seed1"),
            ("Single model, seed 2", f"{base}/results_film_ens3.csv", "seed2"),
            ("Constant velocity", f"{base}/results_film_ens3.csv", "const_vel"),
            ("Kalman filter", f"{base}/results_film_ens3.csv", "kalman")] + \
           [(f"Ablation: {name}", f"{base}_abl_{name}/results_film.csv", "model") for name in ABLATIONS]
    print(f"\n{'Error at 500 ms':28s} {'mm':>6s} {'vs hold':>9s}  beats hold")
    for label, path, method in rows:
        if Path(path).exists():
            err, pct, beat, n = at500(path, method)
            print(f"{label:28s} {err:6.2f} {pct:+8.1f}%  {beat}/{n} surgeons")


def main():
    """
    Runs the entire experiment pipeline for reconstruction of the results.
    """
    sys.path.insert(0, str(HERE))
    base = importlib.import_module("config").OUTPUT_DIR
    seeds = [base, f"{base}_seed1", f"{base}_seed2"]
    final = {**FINAL, "OUTPUT_DIR": base}
    cfg = lambda **over: set_config(**{**final, **over})
    ens = dict(ENSEMBLE_DIRS=seeds[1:], RESULTS_TAG="_film_ens3")
    done = lambda path: SKIP_DONE and Path(path).exists()
    set_model(**FINAL_MODEL)
    cfg()
    print(f"Results go to {base}, {base}_seed1, {base}_seed2, {base}_abl_<name>")
    try:
        if "seeds" in STEPS:
            for seed, out in enumerate(seeds):
                cfg(SEED=seed, OUTPUT_DIR=out)
                run("train.py")
        if "ensemble" in STEPS and not done(f"{base}/results_film_ens3.csv"):
            cfg(**ens)
            run("evaluate.py")
        if "single" in STEPS and not done(f"{base}/results_film.csv"):
            cfg()
            run("evaluate.py")
        if "ablations" in STEPS:
            for name, change in ABLATIONS.items():
                out = f"{base}_abl_{name}"
                cfg(**change, OUTPUT_DIR=out)
                run("train.py")
                if not done(f"{out}/results_film.csv"):
                    run("evaluate.py")
        if "direction" in STEPS and not done(f"{base}/direction_film_ens3.csv"):
            cfg(**ens)
            run("direction.py")
        if "personalization" in STEPS:
            cfg(CALIB_ADAPT="token", RESULTS_TAG="", PERS_CHECKS=("A", "B", "C"), PERS_CALIB_SECS=(10, 20, 30, 60))
            run("personalization.py")
            cfg(PERS_CHECKS=("B", "C"), PERS_CALIB_SECS=(30, 60))
            run("personalization.py")
    finally:
        cfg() # leave config.py at the final model's settings
    summary(base)


if __name__ == "__main__":
    main()
