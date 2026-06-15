"""
CI/CD analysis pipeline — single entry point for app, scripts, and tests.

Flow: validate → extract features → predict → RCA → severity → risk → SHAP
"""

import os
from datetime import datetime
from typing import Any, Dict, List

import joblib
import pandas as pd

from src.feature_extractor import FEATURE_NAMES, extract_features, features_to_dict
from src.predictor import load_model, predict
from src.root_cause_analyzer import analyze_root_cause, detect_critical_factors
from src.risk_scorer import calculate_risk_score
from src.severity_analyzer import calculate_severity
from src.shap_explainer import generate_explainability_report
from src.validator import validate_log

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "model.pkl")
DEFAULT_HISTORY_PATH = os.path.join(PROJECT_ROOT, "data", "history.csv")

def run_analysis(log: str) -> Dict[str, Any]:
    """
    Run the full analysis pipeline on a CI/CD log.

    Returns:
        On success: valid=True, prediction, analysis, features, feature_dict
        On validation failure: valid=False, error=message
        On prediction failure: valid=True, error=message, prediction may be ERROR
    """
    valid, message = validate_log(log)
    if not valid:
        return {"valid": False, "error": message}

    features = extract_features(log)
    if len(features) != len(FEATURE_NAMES):
        return {
            "valid": False,
            "error": f"Feature extraction returned {len(features)} features, expected {len(FEATURE_NAMES)}",
        }

    result = predict(features)
    if result.get("prediction") == "ERROR":
        return {"valid": True, "error": result.get("error", "Prediction failed"), "prediction": result}

    prediction = result["prediction"]
    confidence = result.get("confidence", 0.0)

    root_cause = analyze_root_cause(prediction, result.get("top_reasons", []))
    critical_factors = detect_critical_factors(features, prediction, FEATURE_NAMES)
    severity = calculate_severity(features, prediction, confidence, FEATURE_NAMES)
    risk = calculate_risk_score(prediction, confidence, severity.get("severity_score", 0), features)

    shap_report = None
    model = load_model()
    if model is not None:
        try:
            shap_report = generate_explainability_report(
                model,
                features,
                FEATURE_NAMES,
                prediction,
                confidence,
                prediction,
            )
        except Exception:
            shap_report = None
    elif os.path.exists(MODEL_PATH):
        try:
            model = joblib.load(MODEL_PATH)
            shap_report = generate_explainability_report(
                model, features, FEATURE_NAMES, prediction, confidence, prediction
            )
        except Exception:
            shap_report = None

    return {
        "valid": True,
        "prediction": result,
        "analysis": {
            "root_cause": root_cause,
            "critical_factors": critical_factors,
            "severity": severity,
            "risk": risk,
            "shap": shap_report,
            "features": features,
        },
        "features": features,
        "feature_dict": features_to_dict(features),
    }


def append_history(
    prediction_result: Dict[str, Any],
    analysis: Dict[str, Any],
    history_path: str = DEFAULT_HISTORY_PATH,
) -> None:
    """Append one analysis row to history CSV."""
    features = analysis.get("features", [])
    severity = analysis.get("severity", {})
    risk = analysis.get("risk", {})

    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "prediction": prediction_result.get("prediction"),
        "confidence": prediction_result.get("confidence", 0),
        "severity": severity.get("severity_level", "unknown"),
        "risk_score": risk.get("risk_score", 0),
    }
    row.update(features_to_dict(features) if features else {})

    os.makedirs(os.path.dirname(history_path), exist_ok=True)
    new_df = pd.DataFrame([row])
    if os.path.exists(history_path):
        existing = pd.read_csv(history_path)
        pd.concat([existing, new_df], ignore_index=True).to_csv(history_path, index=False)
    else:
        new_df.to_csv(history_path, index=False)


def get_failed_feature_names(feature_dict: Dict[str, int]) -> List[str]:
    """Feature names with non-zero values (for LLM context)."""
    return [name for name, value in feature_dict.items() if value > 0]
