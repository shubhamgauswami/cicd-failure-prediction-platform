"""
Predictor Module
Multi-class XGBoost prediction with rule-based guardrails for obvious misclassifications.
"""

import os
from typing import Dict, List, Optional, Tuple, Union

import joblib
import numpy as np

from src.feature_extractor import FEATURE_NAMES

_MODEL_PATH: str = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "models", "model.pkl"
)
TOP_N_FEATURES: int = 5
FAILURE_CLASSES = [
    "PASS",
    "DEPENDENCY_FAILURE",
    "BUILD_FAILURE",
    "TEST_FAILURE",
    "TIMEOUT_FAILURE",
    "CONFIGURATION_FAILURE",
]

_model = None

# Guardrail priority when multiple failure signals (higher = wins tie-break)
_FAILURE_PRIORITY = {
    "DEPENDENCY_FAILURE": 10,
    "BUILD_FAILURE": 8,
    "TEST_FAILURE": 7,
    "TIMEOUT_FAILURE": 5,
    "CONFIGURATION_FAILURE": 4,
}


def _load_model():
    global _model
    if _model is not None:
        return _model
    try:
        _model = joblib.load(_MODEL_PATH)
        return _model
    except FileNotFoundError:
        print(f"model.pkl not found at {_MODEL_PATH}. Run scripts/train_model.py first.")
        return None
    except Exception as exc:
        print(f"Error loading model: {exc}")
        return None


def reload_model() -> bool:
    global _model
    _model = None
    return _load_model() is not None


def load_model():
    """Return cached XGBoost model (loads from disk on first call)."""
    return _load_model()


def get_model_path() -> str:
    return _MODEL_PATH


def get_feature_importances() -> Dict[str, float]:
    model = _load_model()
    if model is None:
        return {}
    pairs = sorted(
        zip(FEATURE_NAMES, model.feature_importances_),
        key=lambda x: x[1],
        reverse=True,
    )
    return dict(pairs)


def _feature_dict(features: List[Union[int, float]]) -> Dict[str, int]:
    return {name: int(features[i]) if i < len(features) else 0 for i, name in enumerate(FEATURE_NAMES)}


def _active_failure_signals(f: Dict[str, int]) -> List[str]:
    """Return failure classes supported by explicit log signals."""
    signals = []
    if f.get("dependency_error", 0) == 1:
        signals.append("DEPENDENCY_FAILURE")
    if f.get("test_failed", 0) == 1 or f.get("failed_tests", 0) > 0:
        signals.append("TEST_FAILURE")
    if f.get("timeout", 0) == 1:
        signals.append("TIMEOUT_FAILURE")
    if f.get("build_failed", 0) == 1:
        signals.append("BUILD_FAILURE")
    if f.get("configuration_error", 0) == 1:
        signals.append("CONFIGURATION_FAILURE")
    return signals


def apply_guardrails(
    features: List[Union[int, float]],
    model_prediction: str,
    class_probabilities: Dict[str, float],
) -> Tuple[str, bool, str]:
    """
    Correct obviously wrong model outputs using feature flags.

    Returns:
        (final_prediction, guardrail_applied, reason)
    """
    f = _feature_dict(features)
    signals = _active_failure_signals(f)
    error_count = f.get("error_count", 0)

    # No failure indicators → PASS
    if not signals and error_count <= 1:
        if model_prediction != "PASS":
            return "PASS", True, "No failure indicators in log"
        return "PASS", False, ""

    # Clear single-signal cases
    if len(signals) == 1:
        expected = signals[0]
        if model_prediction != expected:
            return expected, True, f"Single active signal: {expected}"
        return model_prediction, False, ""

    # Multiple signals → highest-priority class (dependency wins typical mixed logs)
    if len(signals) > 1:
        dominant = max(signals, key=lambda s: _FAILURE_PRIORITY.get(s, 0))
        if model_prediction != dominant:
            return dominant, True, f"Multiple signals; dominant: {dominant}"

    # Model says PASS but errors/flags present
    if model_prediction == "PASS" and signals:
        dominant = max(signals, key=lambda s: _FAILURE_PRIORITY.get(s, 0))
        return dominant, True, "Failure signals present but model predicted PASS"

    return model_prediction, False, ""


def _instance_top_reasons(features: List[Union[int, float]], model) -> List[str]:
    """Per-prediction reasons: non-zero features weighted by global importance."""
    importances = get_feature_importances()
    if not importances:
        return []
    fdict = _feature_dict(features)
    scored = []
    for name, imp in importances.items():
        val = fdict.get(name, 0)
        if val > 0:
            scored.append((name, imp * (1 + val)))
        elif name.endswith("_error") or name in ("test_failed", "timeout", "build_failed"):
            if val == 1:
                scored.append((name, imp * 2))
    scored.sort(key=lambda x: x[1], reverse=True)
    if scored:
        return [name for name, _ in scored[:TOP_N_FEATURES]]
    return [name for name, _ in sorted(importances.items(), key=lambda x: x[1], reverse=True)[:TOP_N_FEATURES]]


def predict(features: List[Union[int, float]]) -> Dict:
    model = _load_model()
    if model is None:
        return {
            "prediction": "ERROR",
            "prediction_id": -1,
            "confidence": 0.0,
            "class_probabilities": {},
            "top_reasons": [],
            "feature_importances": {},
            "guardrail_applied": False,
            "guardrail_reason": "",
            "error": "Model not loaded. Run: python scripts/train_model.py",
        }

    try:
        if len(features) != len(FEATURE_NAMES):
            return {
                "prediction": "ERROR",
                "prediction_id": -1,
                "confidence": 0.0,
                "class_probabilities": {},
                "top_reasons": [],
                "feature_importances": {},
                "guardrail_applied": False,
                "guardrail_reason": "",
                "error": f"Expected {len(FEATURE_NAMES)} features, got {len(features)}",
            }

        X = np.array(features, dtype=float).reshape(1, -1)
        pred_id = int(model.predict(X)[0])
        probs = model.predict_proba(X)[0]

        model_prediction = FAILURE_CLASSES[pred_id]
        class_probabilities = {
            FAILURE_CLASSES[i]: float(probs[i]) * 100.0 for i in range(len(FAILURE_CLASSES))
        }

        final_prediction, guardrail_applied, guardrail_reason = apply_guardrails(
            features, model_prediction, class_probabilities
        )
        final_id = FAILURE_CLASSES.index(final_prediction)
        confidence = class_probabilities.get(final_prediction, float(probs[final_id]) * 100.0)

        importances = get_feature_importances()
        top_reasons = _instance_top_reasons(features, model)

        return {
            "prediction": final_prediction,
            "prediction_id": final_id,
            "model_prediction": model_prediction,
            "confidence": max(0.0, min(100.0, confidence)),
            "class_probabilities": class_probabilities,
            "top_reasons": top_reasons,
            "feature_importances": importances,
            "guardrail_applied": guardrail_applied,
            "guardrail_reason": guardrail_reason,
        }

    except Exception as exc:
        return {
            "prediction": "ERROR",
            "prediction_id": -1,
            "confidence": 0.0,
            "class_probabilities": {},
            "top_reasons": [],
            "feature_importances": {},
            "guardrail_applied": False,
            "guardrail_reason": "",
            "error": f"Prediction failed: {exc}",
        }
