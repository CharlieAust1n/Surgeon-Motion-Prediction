# Surgeon Motion Prediction for Delayed Telesurgery (ECE 592)

Predicts the next 1 s of da Vinci tool motion from the last 2 s (JIGSAWS kinematics), adapts to an
unseen surgeon from a 60 s clip, and compares against simple baselines. Final result: 3.59 mm tool-tip
error at 500 ms for unseen surgeons, 17.1% below holding the delayed position (3-model ensemble).

## Setup

```
pip install -r requirements.txt
```

Data. The JIGSAWS dataset is not included in this repository. Request it from its providers at Johns Hopkins University ([cirl.lcsr.jhu.edu](https://cirl.lcsr.jhu.edu/research/hmm/datasets/jigsaws_release/)), then place the Knot_Tying/, Needle_Passing/ and Suturing/ folders, each with its kinematics/ and transcriptions/ subfolders, in a folder named JIGSAWS/ at the repository root. Videos are not needed. If you put the data elsewhere, set DATA_ROOT in config.py to its path.

## Reproducing the report: one command

```
python run_final.py
```

This runs the whole study and ends with a summary table at 500 ms. It trains the final model with seeds 0, 1, 2,
evaluates the 3-model ensemble and the single model, trains and evaluates the five ablations, and runs the
direction-change analysis. It edits `config.py` between steps and puts it back to the final settings at the end.

- **Time:** ~1 h per training run (8 folds) on an L4/T4 GPU, ~15-60 min per evaluation; everything ~10-12 h.
  For the ensemble result only, set `STEPS = ("seeds", "ensemble")` at the top of `run_final.py` (~3.5 h).
- **Interrupted?** Run it again: finished folds and finished evaluations are skipped.
- **Personalization study (Table 2):** add `"personalization"` to `STEPS` (~1.5 h more). The per-trial-token row
  of Table 2 needs a separate training with `TOKEN_PER = "trial"` (see `colab_run.ipynb`, section 4).

Where each result in the report comes from (`outputs` = `OUTPUT_DIR` in `config.py`):

| Report | File |
|---|---|
| Table 1, Figure 2 (ensemble, baselines, error vs delay) | `outputs/results_film_ens3.csv`, `outputs/error_vs_delay_film_ens3.png` |
| Table 1, single model | `outputs/results_film.csv` |
| Figure 3 (per surgeon) | `outputs/results_film_ens3.csv` (500 ms rows) |
| Table 2 (personalization) | `outputs/personalization.csv`, `outputs/personalization_film.csv` |
| Table 3 (ablations) | `outputs_abl_<name>/results_film.csv` |
| Table 4 (direction change) | `outputs/direction_film_ens3.csv`, `outputs/direction_film_ens3.png` |
| Trained models | `outputs/`, `outputs_seed1/`, `outputs_seed2/` (`fold_B.pt` ... `fold_I.pt`) |

## Running single steps

All settings are in `config.py`; the scripts take no arguments.

```
python train.py            # one model per held-out surgeon -> OUTPUT_DIR/fold_<X>.pt
python evaluate.py         # calibrate + score vs baselines -> OUTPUT_DIR/results<RESULTS_TAG>.csv and plot
python personalization.py  # personalization study (uses the trained models)
python direction.py        # direction-change analysis (uses the trained models)
```

For an ensemble, set `ENSEMBLE_DIRS` in `config.py` to the other seeds' folders before `evaluate.py`.
To test one surgeon first, set `FOLDS = ["B"]`.

## Google Colab

Open `colab_run.ipynb` in Colab (Runtime -> GPU). Edit the paths in the setup cell to your Google Drive, run the
setup section, then either the individual sections or section 8, which runs `run_final.py`. Results are saved to
Drive; after a disconnect, rerun the setup cells and the same cell (finished work is skipped).

## Files

| File | Role |
|---|---|
| `config.py` | every setting |
| `surgeon_prediction.py` | reproduces all results of the report with one command |
| `data_loader.py` | reads kinematics and gesture labels |
| `splits.py` | hold-one-surgeon-out folds: train / val / calibration / test |
| `dataset.py` | features and 2 s -> 1 s windows, normalization |
| `model.py` | operator-token transformer with FiLM, loss, prediction helper |
| `baselines.py` | hold (delayed position), constant velocity, Kalman filter |
| `train.py` | trains each fold with early stopping |
| `evaluate.py` | calibrates, scores model (or seed ensemble) vs baselines, writes the table and plot |
| `personalization.py` | study: token use, best-possible token, calibration length/strength |
| `direction.py` | error by motion type (turn angle, start, stop, still) and gesture transitions |
| `surgeon_prediction.ipynb` | runs everything on Google Colab |
| `DECISIONS.md` | design decisions and results log |
