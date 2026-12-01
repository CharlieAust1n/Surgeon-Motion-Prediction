# Surgeon Motion Prediction for Delayed Telesurgery (ECE 542)

This project aims to predict the next 1 second of da Vinci tool motion from the last 2 seconds of data (JIGSAWS kinematics), adapt to an
unseen surgeon from a 60 second clip, and compare against simple baselines. Final results obtained through experimentation: 3.59 mm tool-tip
error at 500 ms for unseen surgeons, 17.1% below holding the delayed position.

## Setup

```
pip install -r requirements.txt
```

### Data: 
The JIGSAWS dataset is not included in this repository. Request it from its providers at Johns Hopkins University ([cirl.lcsr.jhu.edu](https://cirl.lcsr.jhu.edu/research/hmm/datasets/jigsaws_release/)), then place the Knot_Tying/, Needle_Passing/ and Suturing/ folders, each with its kinematics/ and transcriptions/ subfolders, in a folder named JIGSAWS/ at the repository root. Videos are not needed. If you put the data elsewhere, set DATA_ROOT in config.py to its path.

## Reproducing the report:
> [!NOTE]
> If you only want to see the experiment results, look at `surgeon_prediction.ipynb` for the outputs I obtained during the experimentation phase. If you are interested
> in running the entire process yourself, follow the below steps.

```
python surgeon_prediction.py
```

This runs the whole study and ends with a summary table at 500 ms. It trains the final model with seeds 0, 1, 2,
evaluates the 3-model ensemble and the single model, trains and evaluates the five ablations, and runs the
direction-change analysis. It edits `config.py` between steps and puts it back to the final settings at the end.

- **Time:** ~1 hr per training run (8 folds) on an L4/T4 GPU, ~15-60 min per evaluation. Running everything will take ~10-12 hr.
  For the ensemble result only, set `STEPS = ("seeds", "ensemble")` at the top of `surgeon_prediction.py` (~3.5 hr).
- **Interrupted?** Run it again: finished folds and finished evaluations are skipped.
- **Personalization study (Table 2):** add `"personalization"` to `STEPS` (~1.5 hr more). The per-trial-token row
  of Table 2 needs a separate training with `TOKEN_PER = "trial"` (see `surgeon_prediction.ipynb`, section 4).

The results and plots from the runs in the report are in `results/`. Rerunning the code writes new results to
`outputs/` (`OUTPUT_DIR` in `config.py`) instead.

| Report | Numbers | Plot |
|---|---|---|
| Table 1, Figure 3 (ensemble, baselines, error vs delay) | `results/main/results_film_ens3.csv` | `results/main/error_vs_delay_film_ens3.png` |
| Table 1, single model | `results/main/results_film.csv` | `results/main/error_vs_delay_film.png` |
| Figure 2 (per surgeon) | `results/main/results_film_ens3.csv` (500 ms rows) | `results/main/per_surgeon.png` |
| Table 2 (personalization) | `results/personalization/personalization.csv`, `results/personalization/personalization_film.csv`, `results/personalization/personalization_filmhead.csv` | `results/personalization/personalization_calibration.png`, `results/personalization/personalization_calibration_film.png`, `results/personalization/personalization_calibration_filmhead.png` |
| Table 3 (ablations) | `results/ablation/<name>.csv` (`nogesture`, `nofilm`, `notoken`, `hist1s`, `hist4s`) | |
| Table 4 (direction change) | `results/main/direction_film_ens3.csv` | `results/main/direction_film_ens3.png` |

## Running single steps

All settings are in `config.py`; the scripts take no arguments.

```
python train.py
python evaluate.py
python personalization.py
python direction.py
```

For an ensemble, set `ENSEMBLE_DIRS` in `config.py` to the other seeds' folders before `evaluate.py`.
To test one surgeon first, set `FOLDS = ["B"]`.

## Google Colab

Open `surgeon_prediction.ipynb` in Colab (Runtime -> GPU). Upload the repository folder to your Google Drive, put the `JIGSAWS/` 
data folder inside it, and set `PROJECT` in the setup cell to the folder's path. Afterwards, run the
setup section, then either the individual sections or section 8, which runs `surgeon_prediction.py`. Results are saved to
Drive; after a disconnect, rerun the setup cells and the same cell (finished work is skipped).

## Files

| File | Role |
|---|---|
| `results/*` | result files and plots from the runs in the report |
| `config.py` | all tunable settings |
| `surgeon_prediction.ipynb` | runs everything on Google Colab |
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
| `requirements.txt` | all needed packages for project to run |
| `.gitignore` | ignores the dataset so it can't exist on cloud and ignores any model .pt files |
| `README.md` | overview of project and how to run |

## Dataset and citations

This project uses the JHU-ISI Gesture and Skill Assessment Working Set (JIGSAWS). The dataset is not
included in this repository; request it from its providers at Johns Hopkins University ([cirl.lcsr.jhu.edu](https://cirl.lcsr.jhu.edu/research/hmm/datasets/jigsaws_release/)).

If you use this code with JIGSAWS, please cite the following papers, as requested by the dataset's
authors:

- **Dataset description:** Yixin Gao, S. Swaroop Vedula, Carol E. Reiley, Narges Ahmidi, Balakrishnan Varadarajan, Henry C. Lin, Lingling Tao, Luca Zappella, Benjam ́ın B ́ejar, David D. Yuh, Chi Chiung Grace Chen, Ren ́e Vidal, Sanjeev Khudanpur and Gregory D. Hager, The JHU-ISI Gesture and Skill Assessment Working Set (JIGSAWS): A Surgical Activity Dataset for Human Motion Modeling, In Modeling and Monitoring of Computer Assisted Interventions (M2CAI) – MICCAI Workshop, 2014
  [[PDF](https://cirl.lcsr.jhu.edu/wp-content/uploads/2015/11/JIGSAWS.pdf)]
  [[BibTeX](https://cirl.lcsr.jhu.edu/wp-content/uploads/dlm_uploads/2014/09/jigsaws.bib_.txt)]
  
- **Comparative results:** Narges Ahmidi, Lingling Tao, Shahin Sefati, Yixin Gao, Colin Lea, Benjamin Bejar Haro, Luca Zappella, Sanjeev Khudanpur, Rene Vidal, Fellow, IEEE, Gregory D. Hager, A Dataset and Benchmarks for Segmentation and Recognition of Gestures in Robotic Surgery,  Transaction of Biomedical Engineering, 2017.
  [[IEEE](http://ieeexplore.ieee.org/document/7805258/)]
