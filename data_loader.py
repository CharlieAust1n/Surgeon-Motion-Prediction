"""
Reads the JIGSAWS dataset kinematics and gesture labels into one Trial per recording.
"""

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from config import UNLABELED


@dataclass
class Trial:
    """
    One JIGSAWS recording, containing its name, task, surgeon,
    trial number, raw kinematics, and gesture labels of every frame.
    """
    name: str
    task: str
    surgeon: str
    num: int
    kin: np.ndarray
    labels: np.ndarray


def load_dataset(root, tasks):
    """
    Loads every trial of the given task.
    """
    raw, skipped = [], []
    for task in tasks:
        kin_dir = Path(root) / task / "kinematics" / "AllGestures"
        trans_dir = Path(root) / task / "transcriptions"
        for path in sorted(kin_dir.glob(f"{task}_*.txt")):
            code = path.stem[len(task) + 1:]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore") # empty files warn before we can skip them
                kin = np.loadtxt(path, dtype=np.float32, ndmin=2)
            if kin.size == 0: # JIGSAWS ships empty files for missing trials
                skipped.append(path.stem)
                continue
            assert kin.shape[1] == 76, f"{path.name}: expected 76 columns"
            trans = trans_dir / path.name
            segments = [line.split() for line in trans.read_text().splitlines() if line.strip()] \
                if trans.exists() else []
            raw.append((path.stem, task, code[0], int(code[1:]), kin, segments))

    gestures = sorted({g for *_, segs in raw for _, _, g in segs}, key=lambda g: int(g[1:]))
    gesture_to_idx = {g: i for i, g in enumerate(gestures)}

    trials = []
    for name, task, surgeon, num, kin, segments in raw:
        labels = np.full(len(kin), UNLABELED, dtype=np.int64)
        for start, end, g in segments:
            labels[int(start) - 1:int(end)] = gesture_to_idx[g]
        trials.append(Trial(name, task, surgeon, num, kin, labels))
    trials.sort(key=lambda t: (t.task, t.surgeon, t.num))
    print(f"Loaded {len(trials)} trials, gestures: {gestures}")
    if skipped:
        print(f"Skipped {len(skipped)} empty kinematics files: {', '.join(skipped)}")
    return trials, gesture_to_idx
