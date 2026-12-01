"""
All tunable settings for the project.
"""

import torch

# paths and data
DATA_ROOT = "data/JIGSAWS"  # folder containing Knot_Tying/, Needle_Passing/, Suturing/
OUTPUT_DIR = "outputs" # checkpoints (fold_<X>.pt), results.csv, error_vs_delay.png
TASKS = ("Knot_Tying", "Needle_Passing", "Suturing")
FOLDS = "all"  # held-out surgeons: "all" or a list, e.g. ["B"]
SKIP_TRAINED = True  # train.py skips surgeons whose finished model is already in OUTPUT_DIR
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 0

# Kinematics: 4 groups of 19 columns.
ARM_COLUMNS = (38, 57) # start column of left and right robot tool
UNLABELED = -1 # gesture label for frames with no annotation

# Windows and evaluation
FPS = 30
HISTORY = 60 # frames of input
HORIZON = 30  # frames of forecast
MAIN_DELAY_MS = 500 # main delay
TARGET_REDUCTION = 15 # % below hold the model aims to reach at MAIN_DELAY_MS

# Splits
CALIB_SEC = 60 # calibration clip length for a new surgeon (per task)
VAL_MIN_TRIALS = 3 # a surgeon gives a validation trial in a task only if they have this many

# ---- model ----
MODEL = dict(
    d_model=128, # width
    n_heads=4,
    n_enc=3, # encoder layers
    n_dec=2, # decoder layers
    d_token=16, # operator token size
    dropout=0.1,
)
TOKEN_PER = "surgeon" # "surgeon", "surgeon_task", or per "trial"

# Training
EPOCHS = 40
BATCH_SIZE = 256
LR = 3e-4
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
PATIENCE = 6  # stop after this many epochs without validation improvement
TRAIN_STRIDE = 1 # step between training windows
VAL_STRIDE = 3 # step between validation windows
NUM_WORKERS = 2
NORM_SAMPLES = 20000 # windows used to compute normalization statistics
W_OTHER = 0.5 # loss weight for rotation + gripper
W_GESTURE = 0.2 # loss weight for the gesture head

# Calibration
CALIB_STEPS = 300 # optimizer steps when fitting the new token
CALIB_LR = 1e-2
CALIB_REG = 1e-2 # pull toward the average training token
CALIB_BATCH = 128
PREDICT_BATCH = 512
CALIB_ADAPT = "token" # what calibration fits: "token", "token+film" (also the FiLM layers), or "token+film+head" (also the output layer).
CALIB_PARAM_LR = 1e-4 # learning rate for adapted layers (when CALIB_ADAPT is not "token")
CALIB_PARAM_REG = 1e-1 # pull of adapted layers back toward their trained values
RESULTS_TAG = ""

# Personalization study
PERS_CHECKS = ("A", "B", "C") # which checks to run (see personalization.py)
PERS_CALIB_SECS = (10, 20, 30, 60) # calibration lengths for check C (max is CALIB_SEC)
PERS_LOOSE_STEPS = 1000 # check C "loose" calibration 
PERS_LOOSE_REG = 0.0 # pull toward the average token
PERS_ORACLE_STEPS = 1000 # check B: steps when fitting the token on the test trials

# Baselines
BASELINE_TUNE_SAMPLES = 20000
CONST_VEL_N_AVG = (1, 2, 3, 5, 8, 12) # frames used to estimate velocity
KALMAN_Q = (1e-4, 1e-3, 1e-2, 1e-1) # process noise
KALMAN_R = (1e-3, 1e-2, 1e-1, 1.0) # measurement noise
