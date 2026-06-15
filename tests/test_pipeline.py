"""Tests for src.pipeline (app-equivalent analysis path)."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.feature_extractor import FEATURE_NAMES
from src.pipeline import run_analysis
from src.training_logs import CANONICAL_LOGS

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "models",
    "model.pkl",
)


@pytest.fixture(scope="module", autouse=True)
def _require_model():
    if not os.path.exists(MODEL_PATH):
        pytest.skip("model.pkl missing — run: python scripts/train_model.py")


@pytest.mark.parametrize(
    "key,expected",
    [
        ("PASS", "PASS"),
        ("DEPENDENCY_FAILURE", "DEPENDENCY_FAILURE"),
        ("BUILD_FAILURE", "BUILD_FAILURE"),
        ("TEST_FAILURE", "TEST_FAILURE"),
        ("TIMEOUT_FAILURE", "TIMEOUT_FAILURE"),
        ("CONFIGURATION_FAILURE", "CONFIGURATION_FAILURE"),
    ],
)
def test_pipeline_prediction(key, expected):
    out = run_analysis(CANONICAL_LOGS[key])
    assert out["valid"] is True
    assert out["prediction"]["prediction"] == expected
    assert len(out["features"]) == len(FEATURE_NAMES)
    assert out["analysis"]["root_cause"] is not None
    assert out["analysis"]["severity"]["severity_level"]
    assert "risk_score" in out["analysis"]["risk"]


def test_pipeline_invalid_log():
    out = run_analysis("too short")
    assert out["valid"] is False
    assert out.get("error")
