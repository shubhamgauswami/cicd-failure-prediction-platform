"""
App integration validation — exercises the same pipeline as app.py (src.pipeline).

Usage:
    python scripts/validate_app_integration.py
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.feature_extractor import FEATURE_NAMES, features_to_dict
from src.llm_engine import get_fix_suggestions
from src.pipeline import get_failed_feature_names, run_analysis
from src.training_logs import CANONICAL_LOGS

SCENARIOS = [
    ("Healthy Pipeline", "PASS", "PASS"),
    ("Dependency Failure", "DEPENDENCY_FAILURE", "DEPENDENCY_FAILURE"),
    ("Build Failure", "BUILD_FAILURE", "BUILD_FAILURE"),
    ("Test Failure", "TEST_FAILURE", "TEST_FAILURE"),
    ("Timeout Failure", "TIMEOUT_FAILURE", "TIMEOUT_FAILURE"),
    ("Configuration Failure", "CONFIGURATION_FAILURE", "CONFIGURATION_FAILURE"),
]


def main():
    if not os.path.exists(os.path.join(PROJECT_ROOT, "models", "model.pkl")):
        print("ERROR: model.pkl missing. Run: python scripts/train_model.py")
        sys.exit(1)

    passed = 0
    print("=" * 90)
    print("APP INTEGRATION VALIDATION (src.pipeline.run_analysis)")
    print("=" * 90)

    for label, key, expected in SCENARIOS:
        log = CANONICAL_LOGS[key]
        out = run_analysis(log)
        ok = (
            out.get("valid")
            and out.get("prediction", {}).get("prediction") == expected
        )
        passed += int(ok)

        pred = out.get("prediction", {})
        analysis = out.get("analysis", {})
        print(f"\n--- {label} ---")
        print(f"Expected:   {expected}")
        print(f"Prediction: {pred.get('prediction', 'N/A')}")
        print(f"Confidence: {pred.get('confidence', 0):.1f}%")
        print(f"Features:   {len(FEATURE_NAMES)} extracted")
        print(f"Root Cause: {bool(analysis.get('root_cause'))}")
        print(f"Severity:   {analysis.get('severity', {}).get('severity_level', 'N/A')}")
        print(f"Risk Score: {analysis.get('risk', {}).get('risk_score', 'N/A')}")
        print(f"SHAP:       {analysis.get('shap') is not None}")
        if pred.get("prediction") != "PASS":
            feat_dict = features_to_dict(analysis.get("features", []))
            failed = get_failed_feature_names(feat_dict)
            llm = get_fix_suggestions(failed, log[:500], pred.get("prediction", ""))
            print(f"LLM:        {len(llm) > 0 and not llm.startswith(chr(0))}")
        print(f"Result:     {'PASS' if ok else 'FAIL'}")

    print("\n" + "=" * 90)
    print(f"SUMMARY: {passed}/{len(SCENARIOS)} integration checks passed")
    print("=" * 90)
    sys.exit(0 if passed == len(SCENARIOS) else 1)


if __name__ == "__main__":
    main()
