"""
Deployment Risk Score Module
Generates a 0-100 risk score for pipeline deployments based on multiple factors.
Provides risk level classification and actionable risk mitigation recommendations.
"""

from typing import Dict, List, Tuple


RISK_LEVELS = {
    "very_low": {
        "label": "Very Low",
        "description": "Deployment is safe to proceed",
        "color": "#0a9e6e",
        "score_range": (0, 15),
    },
    "low": {
        "label": "Low",
        "description": "Deployment can proceed with standard monitoring",
        "color": "#10b981",
        "score_range": (15, 35),
    },
    "moderate": {
        "label": "Moderate",
        "description": "Deployment approved with caution - increase monitoring",
        "color": "#f59e0b",
        "score_range": (35, 55),
    },
    "high": {
        "label": "High",
        "description": "Deployment risky - recommend additional testing",
        "color": "#ef4444",
        "score_range": (55, 75),
    },
    "very_high": {
        "label": "Very High",
        "description": "DO NOT DEPLOY - resolve critical issues first",
        "color": "#a00000",
        "score_range": (75, 100),
    },
}


def calculate_risk_score(
    failure_type: str,
    confidence: float,
    severity_score: int,
    features: List[int] = None,
) -> Dict:
    """
    Calculates deployment risk score (0-100) based on multiple factors.

    Args:
        failure_type: Predicted failure class name
        confidence: Prediction confidence (0-100)
        severity_score: Calculated severity score (0-100)
        features: Optional feature vector for additional factors

    Returns:
        Dictionary containing:
            - risk_score: Numeric score (0-100)
            - risk_level: Risk level classification
            - description: Risk level description
            - color: Color for UI display
            - icon: Icon for UI display
            - mitigation_strategies: List of risk mitigation actions
            - factors: Contributing risk factors
    """

    risk_score = 0.0
    factors = []

    # Factor 1: Failure type indicates deployment risk (40% weight)
    failure_type_risk = {
        "PASS": 0,
        "DEPENDENCY_FAILURE": 70,
        "BUILD_FAILURE": 85,
        "TEST_FAILURE": 60,
        "TIMEOUT_FAILURE": 50,
        "CONFIGURATION_FAILURE": 65,
    }
    
    type_risk = failure_type_risk.get(failure_type, 50)
    risk_score += type_risk * 0.40

    if type_risk > 0:
        factors.append(f"Risk from {failure_type}: {type_risk}")

    # Factor 2: Prediction confidence (20% weight)
    # High confidence in failure prediction increases risk
    if failure_type != "PASS":
        confidence_risk = min(100, confidence)
        risk_score += confidence_risk * 0.20
        if confidence > 80:
            factors.append(f"High confidence in failure detection ({confidence:.1f}%)")
    else:
        # For PASS, high confidence reduces risk
        confidence_risk = max(0, 100 - confidence)
        risk_score += confidence_risk * 0.15
        if confidence > 85:
            factors.append(f"Very high confidence in PASS ({confidence:.1f}%) - low deployment risk")

    # Factor 3: Severity score (25% weight)
    risk_score += severity_score * 0.25
    factors.append(f"Severity factor: {severity_score}")

    # Factor 4: Feature-based risk factors (15% weight)
    if features:
        feature_risk = 0.0
        
        # Many errors indicate unpredictable behavior
        if len(features) > 0 and features[0] > 8:
            factor_val = min(100, features[0] * 10)
            feature_risk += factor_val * 0.3
            factors.append(f"High error count increases deployment risk")
        
        # Multiple warnings suggest potential issues
        if len(features) > 7 and features[7] > 4:
            feature_risk += min(100, features[7] * 15)
            factors.append(f"Multiple warnings detected")
        
        # Failed tests are strong risk indicators
        if len(features) > 10 and features[10] > 0:
            feature_risk += min(100, features[10] * 20)
            factors.append(f"Failed tests increase deployment risk")
        
        # Recent failures indicate flakiness
        if len(features) > 9 and features[9] > 1:
            feature_risk += min(100, features[9] * 15)
            factors.append(f"Retry count indicates unstable build")
        
        risk_score += feature_risk * 0.15

    # Normalize to 0-100
    risk_score = min(100, max(0, risk_score))

    # Determine risk level
    risk_level = "very_low"
    for level, info in RISK_LEVELS.items():
        score_min, score_max = info["score_range"]
        if score_min <= risk_score < score_max:
            risk_level = level
            break

    risk_info = RISK_LEVELS[risk_level]

    # Get mitigation strategies
    mitigation = get_mitigation_strategies(risk_level, failure_type, factors)

    return {
        "risk_score": min(100, max(0, round(risk_score))),
        "risk_level": risk_level,
        "label": risk_info["label"],
        "description": risk_info["description"],
        "color": risk_info["color"],
        "factors": factors,
        "mitigation_strategies": mitigation,
    }


def get_mitigation_strategies(
    risk_level: str,
    failure_type: str,
    risk_factors: List[str] = None,
) -> List[str]:
    """
    Provides risk mitigation strategies based on risk level and failure type.

    Args:
        risk_level: Risk level classification
        failure_type: Type of failure detected
        risk_factors: List of risk factors

    Returns:
        List of mitigation strategies
    """
    strategies = []

    # General mitigation by risk level
    if risk_level == "very_high":
        strategies.append("🛑 BLOCK: Do NOT deploy to production")
        strategies.append("Resolve all critical issues before retry")
        strategies.append("Notify team lead and get approval for any deployment")
        strategies.append("Run full regression test suite manually")

    elif risk_level == "high":
        strategies.append("⚠️  Deploy only to staging - NOT production")
        strategies.append("Increase monitoring and logging verbosity")
        strategies.append("Prepare quick rollback plan")
        strategies.append("Have incident response team on standby")

    elif risk_level == "moderate":
        strategies.append("Deploy with caution to production")
        strategies.append("Enable enhanced monitoring for 1 hour post-deployment")
        strategies.append("Gradually roll out (canary/blue-green if available)")
        strategies.append("Monitor error rates closely")

    elif risk_level == "low":
        strategies.append("Safe to deploy with normal monitoring")
        strategies.append("Follow standard deployment procedures")
        strategies.append("No additional precautions needed")

    else:  # very_low
        strategies.append("✅ Low risk - proceed with deployment")
        strategies.append("Follow standard operational procedures")

    # Failure-specific mitigation
    if failure_type == "BUILD_FAILURE":
        strategies.append("Fix: Address build errors before deployment")
        strategies.append("Verify: Test build locally in same environment")

    elif failure_type == "DEPENDENCY_FAILURE":
        strategies.append("Fix: Verify all dependencies are accessible")
        strategies.append("Strategy: Use dependency cache if available")
        strategies.append("Alternative: Pin dependency versions to stable releases")

    elif failure_type == "TEST_FAILURE":
        strategies.append("Fix: Rerun failed tests individually to isolate issue")
        strategies.append("Strategy: Increase test environment resources")
        strategies.append("Alternative: Record test execution for debugging")

    elif failure_type == "TIMEOUT_FAILURE":
        strategies.append("Fix: Increase pipeline timeout values")
        strategies.append("Strategy: Optimize slow steps or parallelize")
        strategies.append("Alternative: Scale infrastructure resources")

    elif failure_type == "CONFIGURATION_FAILURE":
        strategies.append("Fix: Validate all configuration parameters")
        strategies.append("Strategy: Test configuration in staging first")
        strategies.append("Alternative: Use configuration validation tool")

    return strategies


def should_block_deployment(risk_score: int, failure_type: str) -> Tuple[bool, str]:
    """
    Determines if deployment should be blocked based on risk.

    Args:
        risk_score: Calculated risk score (0-100)
        failure_type: Type of failure

    Returns:
        Tuple of (should_block: bool, reason: str)
    """
    # Always block if PASS is false and risk is very high
    if risk_score >= 75:
        reasons = []
        
        if failure_type == "BUILD_FAILURE":
            reasons.append("Build failures prevent deployment")
        elif failure_type == "DEPENDENCY_FAILURE":
            reasons.append("Dependency failures make deployment unreliable")
        elif failure_type == "CONFIGURATION_FAILURE":
            reasons.append("Configuration errors must be fixed before deployment")
        
        if risk_score >= 85:
            reasons.append(f"Risk score {risk_score} exceeds safety threshold")

        return (True, " | ".join(reasons))

    # Block if multiple critical issues
    if risk_score >= 65 and failure_type in ["BUILD_FAILURE", "DEPENDENCY_FAILURE"]:
        return (True, f"Critical {failure_type} detected")

    return (False, "Deployment can proceed")


