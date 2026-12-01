"""scripts/compare_decision_models.py: paired statistics and compact-reference handling."""

import importlib.util
import sys

import numpy as np
import pytest

from edb.schemas import Prediction
from edb.settings import REPO_ROOT


@pytest.fixture(scope="module")
def cdm():
    name = "compare_decision_models"
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_paired_stats_counts_discordant_pairs(cdm):
    old = np.array([True, True, True, False, False, True])
    new = np.array([True, False, True, True, True, True])
    s = cdm.paired_stats(old, new, np.zeros(6), np.full(6, 0.5))
    assert s["only_old_correct"] == 1 and s["only_new_correct"] == 2
    assert s["d_acc"] == pytest.approx(1 / 6)
    assert s["mcnemar_p"] == pytest.approx(1.0)  # 1 vs 2 discordant: no evidence
    assert s["d_acc_ci95"][0] <= s["d_acc"] <= s["d_acc_ci95"][1]
    assert s["d_nll"] == pytest.approx(0.5)


def test_partial_reference_skips_brier_and_temperature(cdm):
    labels = [f"l{i}" for i in range(20)]
    full = {v: 0.2 / 18 for v in labels} | {"l0": 0.5, "l1": 0.3}
    preds = [Prediction(run_id="r", example_id=f"e{i}", gold="l0", predicted="l0",
                        probabilities=full) for i in range(40)]
    partial = [Prediction(run_id="r", example_id=f"e{i}", gold="l0", predicted="l1",
                          probabilities={"l0": 0.3, "l1": 0.6}) for i in range(40)]
    s = cdm.score_side(preds, preds, labels)
    assert s["full_distributions"] and s["T"] is not None and s["raw"]["brier"] is not None
    s = cdm.score_side(partial, partial, labels)
    assert not s["full_distributions"] and s["T"] is None and s["raw"]["brier"] is None
    assert s["raw"]["accuracy"] == 0.0 and s["raw"]["nll"] == pytest.approx(-np.log(0.3))
