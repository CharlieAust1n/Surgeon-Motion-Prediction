"""
Hold-one-surgeon-out split. These are used for training, validation,
calibration, and testing when one surgeon is held out.
"""

from collections import defaultdict
from dataclasses import dataclass

from config import CALIB_SEC, FPS, HISTORY, HORIZON, VAL_MIN_TRIALS


@dataclass
class Fold:
    """
    The split for one held-out surgeon.
    """
    held_out: str
    train: list
    val: list
    calib: dict
    test: dict


def make_fold(trials, held_out, tasks):
    """
    Builds the hold-one-surgeon-out split for one held-out surgeon.
    """
    others = [t for t in trials if t.surgeon != held_out]
    groups = defaultdict(list)
    for t in others:
        groups[(t.surgeon, t.task)].append(t)
    val = [max(g, key=lambda t: t.num) for g in groups.values() if len(g) >= VAL_MIN_TRIALS]
    train = [t for t in others if t not in val]

    calib, test = {}, {}
    for task in tasks:
        mine = sorted((t for t in trials if t.surgeon == held_out and t.task == task), key=lambda t: t.num)
        pieces, remaining = [], CALIB_SEC * FPS
        for t in mine:
            take = min(remaining, len(t.kin))
            if take < HISTORY + HORIZON:   # too short to make a single window
                break
            pieces.append((t, take))
            remaining -= take
            if remaining <= 0:
                break
        used = {t.name for t, _ in pieces}
        calib[task] = pieces
        test[task] = [t for t in mine if t.name not in used]
    return Fold(held_out, train, val, calib, test)
