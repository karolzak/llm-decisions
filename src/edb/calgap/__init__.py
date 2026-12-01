"""Calibration-gap toolkit: measure how far a decision model's probabilities are from the
truth on *your* labelled data, and fix it.

    from edb.calgap import load_predictions, diagnose
    data, info = load_predictions("preds.jsonl")
    diag = diagnose(data, info=info)
    print(diag.summary["verdict"]["text"])
    calibrated = diag.calibrator.transform(new_data)

CLI: `python -m edb.calgap --help` (collect / diagnose / fit / apply). Guide:
docs/calibration-gap.md.
"""

from edb.calgap.calibrators import METHODS, Calibrator, from_dict, make
from edb.calgap.data import Predictions, load_predictions
from edb.calgap.diagnose import DiagnoseConfig, Diagnosis, diagnose, pick_threshold

__all__ = [
    "METHODS",
    "Calibrator",
    "DiagnoseConfig",
    "Diagnosis",
    "Predictions",
    "diagnose",
    "from_dict",
    "load_predictions",
    "make",
    "pick_threshold",
]
