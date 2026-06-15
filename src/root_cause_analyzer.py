"""
Root Cause Analysis Engine
Maps multi-class failure predictions to specific root causes.
Provides detailed diagnosis of what went wrong and which components are affected.
"""

from typing import List, Dict, Tuple

# Root cause analysis mapping for each failure type
_ROOT_CAUSE_MAP = {
    "PASS": {
        "causes": ["Pipeline executed successfully"],
        "affected_components": ["N/A"],
        "recommended_actions": ["Monitor pipeline health", "Review code quality metrics"],
    },
    "DEPENDENCY_FAILURE": {
        "causes": [
            "Missing or incompatible dependency package",
            "Package version conflict",
            "Module import error",
            "Missing system library",
            "Incorrect package registry configuration",
        ],
        "affected_components": [
            "Package Manager (pip/npm/gradle)",
            "Dependency Resolution",
            "Runtime Environment",
        ],
        "recommended_actions": [
            "Verify all dependencies are listed in requirements file",
            "Check package version restrictions and compatibility",
            "Update package registry credentials if needed",
            "Run dependency check in isolated environment",
            "Review recent changes to dependency specifications",
        ],
    },
    "BUILD_FAILURE": {
        "causes": [
            "Compilation error in source code",
            "Build configuration issue",
            "Docker image build failure",
            "Linker error",
            "Resource exhaustion during build",
        ],
        "affected_components": [
            "Compiler/Build System",
            "Source Code",
            "Build Configuration",
            "Docker Infrastructure",
        ],
        "recommended_actions": [
            "Review compiler error messages in build logs",
            "Check build configuration (pom.xml, build.gradle, etc.)",
            "Verify all source files are present and syntactically correct",
            "Increase build resource limits if needed",
            "Test build locally before committing",
        ],
    },
    "TEST_FAILURE": {
        "causes": [
            "Unit test assertion failure",
            "Integration test failure",
            "Race condition in tests",
            "Missing test data or fixtures",
            "Test environment misconfiguration",
        ],
        "affected_components": [
            "Test Suite",
            "Application Logic",
            "Test Infrastructure",
            "Database/Fixtures",
        ],
        "recommended_actions": [
            "Review failed test output and assertion details",
            "Check if test is flaky (run multiple times)",
            "Verify test environment dependencies",
            "Update test data or fixtures if needed",
            "Debug test locally before committing",
        ],
    },
    "TIMEOUT_FAILURE": {
        "causes": [
            "Build step exceeded time limit",
            "Deployment step timeout",
            "Test execution took too long",
            "External service dependency timeout",
            "Resource bottleneck",
        ],
        "affected_components": [
            "CI/CD Pipeline Configuration",
            "Build/Test Process",
            "External Dependencies",
            "Infrastructure Resources",
        ],
        "recommended_actions": [
            "Increase timeout limits for long-running steps",
            "Optimize build and test processes",
            "Check for external service latency",
            "Profile build steps to identify bottlenecks",
            "Consider parallelizing independent tasks",
        ],
    },
    "CONFIGURATION_FAILURE": {
        "causes": [
            "Missing or incorrect environment variable",
            "Invalid configuration file",
            "Credentials not properly set",
            "Infrastructure configuration error",
            "Regional or platform-specific setting issue",
        ],
        "affected_components": [
            "Environment Configuration",
            "Secrets Management",
            "Infrastructure Settings",
            "Application Configuration",
        ],
        "recommended_actions": [
            "Verify all required environment variables are set",
            "Check configuration file syntax and values",
            "Validate credentials and access tokens",
            "Review infrastructure configuration",
            "Test configuration changes in staging environment",
        ],
    },
}


def analyze_root_cause(
    failure_type: str,
    failed_features: List[str] = None,
) -> Dict:
    """
    Analyzes the root cause of a pipeline failure.

    Args:
        failure_type: The predicted failure class (e.g., "DEPENDENCY_FAILURE")
        failed_features: Optional list of features that triggered the failure

    Returns:
        Dictionary containing:
            - root_causes: List of likely root causes
            - affected_components: Components likely affected by the failure
            - recommended_actions: List of recommended remediation steps
            - severity_factors: List of factors contributing to severity
    """
    analysis = _ROOT_CAUSE_MAP.get(
        failure_type,
        {
            "causes": ["Unknown failure type"],
            "affected_components": ["Unknown Component"],
            "recommended_actions": ["Review pipeline logs manually"],
        },
    )

    # Filter recommendations based on failed features if provided
    recommended_actions = analysis["recommended_actions"]
    if failed_features:
        # Prioritize actions targeting the failed features
        pass  # Could add filtering logic here

    return {
        "failure_type": failure_type,
        "root_causes": analysis["causes"],
        "affected_components": analysis["affected_components"],
        "recommended_actions": recommended_actions,
    }


def get_root_cause_description(failure_type: str) -> str:
    """
    Returns a human-readable description of root causes for a failure type.

    Args:
        failure_type: The failure class name

    Returns:
        Formatted description string
    """
    analysis = _ROOT_CAUSE_MAP.get(failure_type)
    if not analysis:
        return f"Unknown failure type: {failure_type}"

    description = f"**{failure_type}**\n\n"
    description += "**Possible Root Causes:**\n"
    for cause in analysis["causes"]:
        description += f"• {cause}\n"

    description += "\n**Affected Components:**\n"
    for component in analysis["affected_components"]:
        description += f"• {component}\n"

    description += "\n**Recommended Actions:**\n"
    for i, action in enumerate(analysis["recommended_actions"], 1):
        description += f"{i}. {action}\n"

    return description


def detect_critical_factors(
    features: List[int],
    failure_type: str,
    feature_names: List[str],
) -> List[str]:
    """
    Identifies factors that contributed most to the failure.

    Args:
        features: Extracted feature vector
        failure_type: Predicted failure class
        feature_names: Names of features

    Returns:
        List of critical factors
    """
    critical = []

    # Map failure type to critical features
    if failure_type == "DEPENDENCY_FAILURE" and len(features) > 1:
        if features[1] == 1:  # dependency_error flag
            critical.append("Dependency error detected")
    
    if failure_type == "BUILD_FAILURE" and len(features) > 4:
        if features[4] == 1:  # build_failed flag
            critical.append("Build failure flag detected")
    
    if failure_type == "TEST_FAILURE" and len(features) > 2:
        if features[2] == 1:  # test_failed flag
            critical.append("Test failure detected")
    
    if failure_type == "TIMEOUT_FAILURE" and len(features) > 3:
        if features[3] == 1:  # timeout flag
            critical.append("Timeout detected")
        if len(features) > 7 and features[7] > 10:  # build_time
            critical.append(f"Build took {features[7]}s (longer than usual)")

    if failure_type == "CONFIGURATION_FAILURE":
        if len(features) > 5 and features[5] == 1:  # configuration_error
            critical.append("Configuration error detected in log")
        critical.append("Check environment variables and configuration files")

    if len(features) > 0 and features[0] > 5:  # error_count
        critical.append(f"High error count ({features[0]} errors detected)")

    if len(features) > 8 and features[8] > 3:  # warning_count
        critical.append(f"Multiple warnings detected ({features[8]} warnings)")

    return critical if critical else ["Failure detected - review logs for details"]
