"""
Feature Extractor Module
Converts raw CI/CD log text into a structured numerical feature vector
for use by the XGBoost prediction model.

Training MUST use extract_features() on realistic logs (see src/training_logs.py).
"""

import re
from typing import Dict, List

FEATURE_NAMES: List[str] = [
    "error_count",
    "dependency_error",
    "test_failed",
    "timeout",
    "build_failed",
    "configuration_error",
    "commit_size",
    "build_time",
    "warning_count",
    "log_length",
    "retry_count",
    "failed_tests",
    "files_changed",
    "lines_added",
    "lines_deleted",
    "test_coverage",
    "previous_failure_rate",
]

DEFAULT_COMMIT_SIZE: int = 200
DEFAULT_BUILD_TIME: int = 7
DEFAULT_TEST_COVERAGE: int = 75

_DEPENDENCY_KEYWORDS: List[str] = [
    "module not found",
    "importerror",
    "no module named",
    "package not found",
    "modulenotfounderror",
    "pip install failed",
    "dependency resolution failed",
    "no matching distribution",
]
_TIMEOUT_KEYWORDS: List[str] = ["timeout", "timed out"]
_BUILD_FAIL_KEYWORDS: List[str] = [
    "build failed",
    "compilation failed",
    "compiler error",
    "linker error",
    "docker build failed",
]
_CONFIG_KEYWORDS: List[str] = [
    "configuration error",
    "config error",
    "invalid config",
    "invalid configuration",
    "environment variable",
    "env var",
    "missing environment variable",
    "config file missing",
    "configuration file not found",
    "credentials missing",
    "credential not found",
    "secret missing",
    "secrets not found",
    "deployment configuration",
    "configuration validation",
]


def extract_features(log: str) -> List[int]:
    """
    Extracts 17 numeric features from a raw CI/CD log string.
    """
    log_lower = log.lower()

    error_count: int = len(re.findall(r"\berror\b", log_lower))

    dependency_error: int = 1 if any(kw in log_lower for kw in _DEPENDENCY_KEYWORDS) else 0

    test_failed: int = 0
    if re.search(r"tests?\s+failed", log_lower):
        test_failed = 1
    elif re.search(r"\bfailed\s+tests?/", log_lower):
        test_failed = 1
    elif "assertionerror" in log_lower or ("assertion" in log_lower and "fail" in log_lower):
        test_failed = 1
    elif "test failure" in log_lower:
        test_failed = 1
    elif re.search(r"test[_\w]*\s+failed|\bfailed\b.*::test", log_lower):
        test_failed = 1
    elif "test" in log_lower and "fail" in log_lower and "build failed" not in log_lower:
        test_failed = 1

    timeout: int = 1 if any(kw in log_lower for kw in _TIMEOUT_KEYWORDS) else 0

    build_failed: int = 1 if any(kw in log_lower for kw in _BUILD_FAIL_KEYWORDS) else 0
    if not build_failed and "docker" in log_lower and "failed" in log_lower:
        build_failed = 1
    # Test-stage wording should not count as compile/build failure
    if build_failed and test_failed and re.search(r"test\s+stage|tests?\s+failed", log_lower):
        if (
            "compilation failed" not in log_lower
            and "linker error" not in log_lower
            and "syntax error" not in log_lower
        ):
            build_failed = 0

    configuration_error: int = 1 if any(kw in log_lower for kw in _CONFIG_KEYWORDS) else 0
    # Dependency missing modules are not configuration errors
    if configuration_error and dependency_error:
        if "module not found" in log_lower or "no module named" in log_lower:
            configuration_error = 0

    commit_match = re.search(r"(\d+)\s+lines?\s+changed", log_lower)
    if not commit_match:
        commit_match = re.search(r"commit[:\s]+(\d+)\s+lines", log_lower)
    commit_size: int = int(commit_match.group(1)) if commit_match else DEFAULT_COMMIT_SIZE

    time_match = re.search(r"build\s*time[:\s]+(\d+)\s*s", log_lower)
    if not time_match:
        time_match = re.search(r"(\d+)\s*s(?:econds?)?\s+(?:elapsed|total|build)", log_lower)
    build_time: int = int(time_match.group(1)) if time_match else DEFAULT_BUILD_TIME

    warning_count: int = len(re.findall(r"\bwarning[s]?\b", log_lower))

    log_length: int = len(log) // 100 if len(log) > 0 else 0
    log_length = min(log_length, 100)

    retry_count: int = len(re.findall(r"\b(?:retry|retried|retrying)\b", log_lower))

    failed_tests: int = len(re.findall(r"\bfailed\s+tests?/|tests?\s+failed|\d+\s+tests?\s+failed", log_lower))
    if "0 failed" not in log_lower and "no failed" not in log_lower:
        failed_tests = max(failed_tests, test_failed)

    files_match = re.search(r"(\d+)\s+files?\s+changed", log_lower)
    files_changed: int = (
        int(files_match.group(1))
        if files_match
        else len(re.findall(r"committed|modified|changed", log_lower)) // 2
    )

    added_match = re.search(r"\+(\d+)\s+", log_lower + "+")
    lines_added: int = int(added_match.group(1)) if added_match else 0

    deleted_match = re.search(r"-(\d+)\b", log_lower)
    lines_deleted: int = int(deleted_match.group(1)) if deleted_match else 0

    coverage_match = re.search(r"(\d+)\s*%\s*(?:coverage|covered)", log_lower)
    test_coverage: int = int(coverage_match.group(1)) if coverage_match else DEFAULT_TEST_COVERAGE

    prev_failure_keywords = ["previously failed", "last failure", "recurring", "flaky"]
    previous_failure_rate: int = 1 if any(kw in log_lower for kw in prev_failure_keywords) else 0

    return [
        int(error_count),
        int(dependency_error),
        int(test_failed),
        int(timeout),
        int(build_failed),
        int(configuration_error),
        int(commit_size),
        int(build_time),
        int(warning_count),
        int(log_length),
        int(retry_count),
        int(failed_tests),
        int(files_changed),
        int(lines_added),
        int(lines_deleted),
        int(test_coverage),
        int(previous_failure_rate),
    ]


def features_to_dict(feature_vector: List[int]) -> Dict[str, int]:
    return dict(zip(FEATURE_NAMES, feature_vector))
