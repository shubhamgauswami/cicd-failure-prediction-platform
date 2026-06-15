"""End-to-end pipeline test (same path as Streamlit app).

Usage:
    python scripts/e2e_test.py
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.pipeline import run_analysis
from src.training_logs import CANONICAL_LOGS


def main():
    log = CANONICAL_LOGS["DEPENDENCY_FAILURE"]
    print("[E2E] Running pipeline (src.pipeline.run_analysis)...")
    out = run_analysis(log)

    if not out.get("valid"):
        print(f"[E2E] FAILED validation: {out.get('error')}")
        sys.exit(1)

    result = out["prediction"]
    analysis = out["analysis"]
    print(f"[E2E] Prediction: {result.get('prediction')} ({result.get('confidence', 0):.1f}%)")
    print(f"[E2E] Severity: {analysis['severity'].get('severity_level')}")
    print(f"[E2E] Risk: {analysis['risk'].get('risk_score')}")
    print(f"[E2E] SHAP insights: {analysis.get('shap', {}) and analysis['shap'].get('key_insights', [])}")
    print("[E2E] Test complete")


if __name__ == "__main__":
    main()
