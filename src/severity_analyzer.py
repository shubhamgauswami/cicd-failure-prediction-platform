"""
Severity Analysis Module
Classifies CI/CD failures into severity levels: Low, Medium, High, Critical.
Calculates severity based on multiple factors including error count, warning count,
failed tests, retry count, and failure type.
"""

from typing import Dict, List, Tuple

# Severity scoring factors
SEVERITY_FACTORS = {
    "low": {
        "description": "Non-critical issue that can be addressed in next iteration",
        "color": "#0a9e6e",
        "score_range": (0, 25),
    },
    "medium": {
        "description": "Minor issue affecting deployment; action recommended soon",
        "color": "#f59e0b",
        "score_range": (25, 50),
    },
    "high": {
        "description": "Significant issue blocking deployment; immediate action needed",
        "color": "#ef4444",
        "score_range": (50, 75),
    },
    "critical": {
        "description": "Critical issue affecting production; emergency action required",
        "color": "#a00000",
        "score_range": (75, 100),
    },
}

# Failure type base severity scores
FAILURE_TYPE_SEVERITY = {
    "PASS": 0,
    "DEPENDENCY_FAILURE": 60,      # High - affects entire build
    "BUILD_FAILURE": 70,           # High-Critical - stops deployment
    "TEST_FAILURE": 45,            # Medium-High - requires investigation
    "TIMEOUT_FAILURE": 55,         # Medium-High - indicates resource issues
    "CONFIGURATION_FAILURE": 50,   # Medium - usually quick fix
}


def calculate_severity(
    features: List[int],
    failure_type: str,
    confidence: float,
    feature_names: List[str] = None,
) -> Dict:
    """
    Calculates failure severity based on multiple factors.

    Args:
        features: Extracted feature vector (17 features)
        failure_type: Predicted failure class name
        confidence: Confidence score of prediction (0-100)
        feature_names: Optional names of features for reference

    Returns:
        Dictionary containing:
            - severity_level: "low", "medium", "high", or "critical"
            - severity_score: Numeric score (0-100)
            - factors: List of factors contributing to severity
            - description: Human-readable severity description
            - color: Hex color for UI display
            - icon: Emoji icon for UI display
    """

    # Start with base severity from failure type
    base_severity = FAILURE_TYPE_SEVERITY.get(failure_type, 0)

    # Initialize contributing factors
    factors = []
    severity_multiplier = 1.0

    # Factor 1: Error count (index 0)
    if len(features) > 0:
        error_count = features[0]
        if error_count >= 8:
            factors.append(f"Very high error count ({error_count} errors)")
            severity_multiplier *= 1.3
        elif error_count >= 5:
            factors.append(f"High error count ({error_count} errors)")
            severity_multiplier *= 1.15
        elif error_count >= 2:
            factors.append(f"Multiple errors ({error_count} errors)")
            severity_multiplier *= 1.05

    # Factor 2: Warning count (index 8)
    if len(features) > 8:
        warning_count = features[8]
        if warning_count >= 4:
            factors.append(f"Multiple warnings ({warning_count} warnings)")
            severity_multiplier *= 1.1
        elif warning_count >= 2:
            factors.append(f"Some warnings detected ({warning_count} warnings)")
            severity_multiplier *= 1.05

    # Factor 3: Failed tests (index 11)
    if len(features) > 11:
        failed_tests = features[11]
        if failed_tests >= 5:
            factors.append(f"Multiple test failures ({failed_tests} failed)")
            severity_multiplier *= 1.25
        elif failed_tests >= 2:
            factors.append(f"Test failures detected ({failed_tests} failed)")
            severity_multiplier *= 1.15

    # Factor 4: Retry count (index 10)
    if len(features) > 10:
        retry_count = features[10]
        if retry_count >= 2:
            factors.append(f"Multiple retries ({retry_count} retries)")
            severity_multiplier *= 1.2
        elif retry_count >= 1:
            factors.append("Retry detected - potential flakiness")
            severity_multiplier *= 1.1

    # Factor 5: Build time (index 7) - longer builds may indicate resource issues
    if len(features) > 7:
        build_time = features[7]
        if build_time > 20:
            factors.append(f"Extended build time ({build_time}s) - resource bottleneck possible")
            severity_multiplier *= 1.1

    # Factor 6: Log length (index 9) - very long logs might indicate many issues
    if len(features) > 9:
        log_length = features[9]
        if log_length > 40:
            factors.append("Very large log output - many events to investigate")
            severity_multiplier *= 1.05

    # Factor 7: Confidence in prediction
    if confidence > 85:
        factors.append(f"High prediction confidence ({confidence:.1f}%)")
        severity_multiplier *= 1.1
    elif confidence < 60:
        factors.append(f"Low prediction confidence ({confidence:.1f}%) - manual review recommended")
        severity_multiplier *= 0.8

    # Factor 8: Failure type specific factors
    if failure_type == "BUILD_FAILURE":
        factors.append("Build failures block all deployments")
        severity_multiplier *= 1.15
    elif failure_type == "DEPENDENCY_FAILURE":
        factors.append("Dependency issues affect build reproducibility")
        severity_multiplier *= 1.1
    elif failure_type == "TEST_FAILURE":
        if len(features) > 11 and features[11] >= 5:
            factors.append("Multiple test failures indicate regression")
            severity_multiplier *= 1.2

    # Calculate final severity score
    severity_score = min(100, base_severity * severity_multiplier)

    # Determine severity level
    severity_level = "low"
    for level, info in SEVERITY_FACTORS.items():
        score_min, score_max = info["score_range"]
        if score_min <= severity_score < score_max:
            severity_level = level
            break
    if severity_score >= SEVERITY_FACTORS["critical"]["score_range"][0]:
        severity_level = "critical"

    severity_info = SEVERITY_FACTORS[severity_level]

    return {
        "severity_level": severity_level,
        "severity_score": min(100, max(0, round(severity_score))),
        "factors": factors,
        "description": severity_info["description"],
        "color": severity_info["color"],
    }


def get_severity_level_description(severity_level: str) -> str:
    """
    Returns detailed description of a severity level.

    Args:
        severity_level: "low", "medium", "high", or "critical"

    Returns:
        Formatted description
    """
    info = SEVERITY_FACTORS.get(severity_level)
    if not info:
        return "Unknown severity level"

    return f"""
{info['icon']} **{severity_level.upper()}** Severity

{info['description']}

**Recommended Response Time:**
"""


def get_immediate_actions(severity_level: str, failure_type: str) -> List[str]:
    """
    Provides recommended immediate actions based on severity and failure type.

    Args:
        severity_level: Severity classification
        failure_type: Type of failure

    Returns:
        List of immediate action recommendations
    """
    actions = []

    if severity_level == "critical":
        actions.append("🚨 IMMEDIATELY: Alert DevOps/SRE team")
        actions.append("Disable further deployments until resolved")
        actions.append("Initiate incident response protocol")
        actions.append("Prepare rollback plan if already in production")

    elif severity_level == "high":
        actions.append("🔴 URGENT: Review failure immediately")
        actions.append("Prioritize fix in current sprint")
        actions.append("Consider blocking further commits until resolved")

    elif severity_level == "medium":
        actions.append("🟡 Schedule investigation within 2 hours")
        actions.append("Add to high-priority backlog")
        actions.append("Monitor for recurrence")

    else:  # low
        actions.append("🟢 Document issue for future reference")
        actions.append("Schedule investigation when convenient")
        actions.append("Consider preventive measures")

    # Failure-type specific actions
    if failure_type == "BUILD_FAILURE":
        actions.append("Check recent code changes for syntax errors")
        actions.append("Verify build tool configuration is correct")
    elif failure_type == "DEPENDENCY_FAILURE":
        actions.append("Verify dependency versions are compatible")
        actions.append("Check package registry connectivity")
    elif failure_type == "TEST_FAILURE":
        actions.append("Run failed tests locally to reproduce")
        actions.append("Check if test environment setup is correct")
    elif failure_type == "TIMEOUT_FAILURE":
        actions.append("Increase timeout limits or optimize slow steps")
        actions.append("Check for resource availability")
    elif failure_type == "CONFIGURATION_FAILURE":
        actions.append("Verify environment variables are set")
        actions.append("Check credentials and access permissions")

    return actions
