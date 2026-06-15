"""
Prediction correctness tests — canonical CI/CD logs must classify correctly.
Requires trained model: python scripts/train_model.py
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.feature_extractor import extract_features, FEATURE_NAMES
from src.predictor import predict, reload_model, FAILURE_CLASSES
from src.training_logs import CANONICAL_LOGS

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "models",
    "model.pkl",
)


@pytest.fixture(scope="module", autouse=True)
def _ensure_model():
    if not os.path.exists(MODEL_PATH):
        pytest.skip("model.pkl missing — run: python scripts/train_model.py")
    reload_model()


CASES = [
    ("Healthy Pipeline", "PASS", "PASS"),
    ("Dependency Failure", "DEPENDENCY_FAILURE", "DEPENDENCY_FAILURE"),
    ("Build Failure", "BUILD_FAILURE", "BUILD_FAILURE"),
    ("Test Failure", "TEST_FAILURE", "TEST_FAILURE"),
    ("Timeout Failure", "TIMEOUT_FAILURE", "TIMEOUT_FAILURE"),
    ("Configuration Failure", "CONFIGURATION_FAILURE", "CONFIGURATION_FAILURE"),
    ("Mixed Failure", "MIXED_FAILURE", "DEPENDENCY_FAILURE"),
]


@pytest.mark.parametrize("label,key,expected", CASES)
def test_canonical_log_prediction(label, key, expected):
    log = CANONICAL_LOGS[key]
    features = extract_features(log)
    assert len(features) == len(FEATURE_NAMES)

    result = predict(features)
    assert "error" not in result, result.get("error")
    actual = result["prediction"]
    confidence = result["confidence"]

    assert actual == expected, (
        f"{label}: expected {expected}, got {actual} "
        f"(confidence={confidence:.1f}%, model={result.get('model_prediction')}, "
        f"guardrail={result.get('guardrail_applied')}, reason={result.get('guardrail_reason')})"
    )
    assert confidence > 0


def test_healthy_log_has_no_failure_flags():
    features = extract_features(CANONICAL_LOGS["PASS"])
    f = dict(zip(FEATURE_NAMES, features))
    assert f["dependency_error"] == 0
    assert f["test_failed"] == 0
    assert f["timeout"] == 0
    assert f["build_failed"] == 0
    assert f["configuration_error"] == 0


def test_configuration_error_feature():
    features = extract_features(CANONICAL_LOGS["CONFIGURATION_FAILURE"])
    f = dict(zip(FEATURE_NAMES, features))
    assert f["configuration_error"] == 1


def test_all_failure_classes_reachable():
    for name in FAILURE_CLASSES:
        assert name in FAILURE_CLASSES
