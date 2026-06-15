"""
Validation matrix for prediction engine.

    python scripts/validate_predictions.py
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.feature_extractor import FEATURE_NAMES, extract_features, features_to_dict
from src.predictor import predict, reload_model
from src.training_logs import CANONICAL_LOGS

EXPECTED = {
    "PASS": "PASS",
    "DEPENDENCY_FAILURE": "DEPENDENCY_FAILURE",
    "BUILD_FAILURE": "BUILD_FAILURE",
    "TEST_FAILURE": "TEST_FAILURE",
    "TIMEOUT_FAILURE": "TIMEOUT_FAILURE",
    "CONFIGURATION_FAILURE": "CONFIGURATION_FAILURE",
    "MIXED_FAILURE": "DEPENDENCY_FAILURE",
}


def main():
    if not os.path.exists(os.path.join(PROJECT_ROOT, "models", "model.pkl")):
        print("ERROR: Run python scripts/train_model.py first")
        sys.exit(1)

    reload_model()
    passed = 0
    total = len(EXPECTED)

    print("=" * 90)
    print("PREDICTION VALIDATION MATRIX")
    print("=" * 90)

    for key, expected in EXPECTED.items():
        log = CANONICAL_LOGS[key]
        features = extract_features(log)
        feat_dict = features_to_dict(features)
        result = predict(features)
        actual = result["prediction"]
        ok = actual == expected
        passed += int(ok)

        print(f"\n--- {key} ---")
        print(f"Expected:     {expected}")
        print(f"Prediction:   {actual}")
        print(f"Confidence:   {result.get('confidence', 0):.1f}%")
        print(f"Model raw:    {result.get('model_prediction', 'N/A')}")
        print(f"Guardrail:    {result.get('guardrail_applied')} ({result.get('guardrail_reason', '')})")
        print(f"Result:       {'PASS' if ok else 'FAIL'}")
        print("Active features:")
        for name in FEATURE_NAMES:
            val = feat_dict[name]
            if val > 0 or name.endswith("_error") or name in ("test_failed", "timeout", "build_failed", "configuration_error"):
                if val > 0 or (name.endswith("_error") and val == 1) or name in ("test_failed", "timeout", "build_failed", "configuration_error") and val == 1:
                    print(f"  {name}: {val}")

    print("\n" + "=" * 90)
    print(f"SUMMARY: {passed}/{total} scenarios correct")
    print("=" * 90)
    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
