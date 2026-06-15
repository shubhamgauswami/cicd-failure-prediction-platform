"""
Unit tests for src/feature_extractor.py

Tests cover:
  - extract_features(): correct extraction of all 16 features
  - features_to_dict(): correct mapping of vector to named dict
  - Edge cases: empty log, missing optional fields, combined signals
"""

import pytest
import sys
import os

# Ensure project root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.feature_extractor import (
    extract_features,
    features_to_dict,
    FEATURE_NAMES,
    DEFAULT_COMMIT_SIZE,
    DEFAULT_BUILD_TIME,
    DEFAULT_TEST_COVERAGE,
)


# ── Fixtures ─────────────────────────────────────────────────────────────────

CLEAN_LOG = "Build succeeded. All tests passed. No errors."

FAIL_LOG = (
    "ERROR: ImportError: No module named 'requests'\n"
    "test_auth FAILED\n"
    "Timed out after 300s\n"
    "Build failed.\n"
    "150 lines changed\n"
    "Build time: 12s"
)


# ── FEATURE_NAMES sanity ──────────────────────────────────────────────────────

def test_feature_names_length():
    assert len(FEATURE_NAMES) == 17


def test_feature_names_order():
    assert FEATURE_NAMES == [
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


# ── extract_features() ────────────────────────────────────────────────────────

class TestExtractFeaturesLength:
    def test_returns_list_of_17(self):
        features = extract_features(CLEAN_LOG)
        assert isinstance(features, list)
        assert len(features) == 17

    def test_all_integers(self):
        features = extract_features(FAIL_LOG)
        for val in features:
            assert isinstance(val, int)


class TestErrorCount:
    def test_no_errors(self):
        log = "Build succeeded. All tests passed."
        features = extract_features(log)
        assert features[0] == 0

    def test_single_error(self):
        log = "An error occurred during deployment."
        features = extract_features(log)
        assert features[0] == 1

    def test_multiple_errors(self):
        log = "ERROR: error in module. Error count: 3."
        features = extract_features(log)
        # "ERROR", "error", "Error" → 3
        assert features[0] == 3

    def test_case_insensitive(self):
        log = "ERROR Error error"
        features = extract_features(log)
        assert features[0] == 3


class TestDependencyError:
    def test_no_dependency_error(self):
        features = extract_features(CLEAN_LOG)
        assert features[1] == 0

    def test_module_not_found(self):
        features = extract_features("Error: module not found: numpy")
        assert features[1] == 1

    def test_importerror(self):
        features = extract_features("ImportError: cannot import name 'foo'")
        assert features[1] == 1

    def test_no_module(self):
        features = extract_features("ModuleNotFoundError: No module named 'pandas'")
        assert features[1] == 1

    def test_package_not_found(self):
        features = extract_features("package not found in registry")
        assert features[1] == 1

    def test_modulenotfounderror(self):
        features = extract_features("modulenotfounderror: requests")
        assert features[1] == 1


class TestTestFailed:
    def test_no_test_failure(self):
        features = extract_features("Build succeeded. All steps complete.")
        assert features[2] == 0

    def test_test_and_fail(self):
        features = extract_features("test_login FAILED")
        assert features[2] == 1

    def test_tests_failed_pattern(self):
        features = extract_features("3 tests failed out of 10")
        assert features[2] == 1

    def test_assertion_fail(self):
        features = extract_features("AssertionError: assertion failed at line 42")
        assert features[2] == 1

    def test_case_insensitive(self):
        features = extract_features("TEST FAILED: integration suite")
        assert features[2] == 1


class TestTimeout:
    def test_no_timeout(self):
        features = extract_features(CLEAN_LOG)
        assert features[3] == 0

    def test_timeout_keyword(self):
        features = extract_features("Build timeout after 600 seconds.")
        assert features[3] == 1

    def test_timed_out_keyword(self):
        features = extract_features("Process timed out.")
        assert features[3] == 1

    def test_case_insensitive(self):
        features = extract_features("TIMEOUT reached for job.")
        assert features[3] == 1


class TestBuildFailed:
    def test_no_build_failure(self):
        features = extract_features(CLEAN_LOG)
        assert features[4] == 0

    def test_build_failed_keyword(self):
        features = extract_features("Build failed at step 3.")
        assert features[4] == 1

    def test_compilation_failed(self):
        features = extract_features("Compilation failed: syntax error on line 10.")
        assert features[4] == 1

    def test_docker_failed(self):
        features = extract_features("Docker build failed due to missing layer.")
        assert features[4] == 1

    def test_case_insensitive(self):
        features = extract_features("BUILD FAILED")
        assert features[4] == 1


class TestCommitSize:
    def test_default_when_absent(self):
        features = extract_features("Build succeeded.")
        assert features[6] == DEFAULT_COMMIT_SIZE

    def test_lines_changed_pattern(self):
        features = extract_features("250 lines changed in this commit.")
        assert features[6] == 250

    def test_singular_line_changed(self):
        features = extract_features("1 line changed")
        assert features[6] == 1

    def test_large_commit(self):
        features = extract_features("1500 lines changed in refactoring PR.")
        assert features[6] == 1500


class TestBuildTime:
    def test_default_when_absent(self):
        features = extract_features("Build succeeded.")
        assert features[7] == DEFAULT_BUILD_TIME

    def test_build_time_pattern(self):
        features = extract_features("Build time: 45s")
        assert features[7] == 45

    def test_build_time_with_space(self):
        features = extract_features("Build time: 12 s")
        assert features[7] == 12

class TestWarningCount:
    def test_no_warnings(self):
        features = extract_features("Build succeeded.")
        assert features[8] == 0

    def test_warning_count(self):
        features = extract_features("WARNING: Deprecated API. warning: unused variable.")
        assert features[8] == 2


class TestLogLength:
    def test_normalized_log_length(self):
        text = "x" * 250
        features = extract_features(text)
        assert features[9] == 2

    def test_log_length_cap(self):
        text = "x" * 15000
        features = extract_features(text)
        assert features[9] == 100


class TestRetryCount:
    def test_no_retry(self):
        features = extract_features("Build succeeded.")
        assert features[10] == 0

    def test_retry_counts(self):
        features = extract_features("Retrying download... retry failed after 2 attempts.")
        assert features[10] >= 2


class TestFailedTests:
    def test_failed_tests_count(self):
        features = extract_features("3 tests failed and 1 failed test case.")
        assert features[11] >= 1


class TestFilesChanged:
    def test_files_changed_pattern(self):
        features = extract_features("12 files changed in this patch.")
        assert features[12] == 12

    def test_files_changed_fallback(self):
        features = extract_features("committed modified changed")
        assert features[12] >= 1


class TestLinesAddedDeleted:
    def test_lines_added(self):
        features = extract_features("+42 lines added")
        assert features[13] == 42

    def test_lines_deleted(self):
        features = extract_features("-17 lines deleted")
        assert features[14] == 17


class TestTestCoverage:
    def test_default_when_absent(self):
        features = extract_features("Build succeeded.")
        assert features[15] == DEFAULT_TEST_COVERAGE

    def test_coverage_pattern(self):
        features = extract_features("Test coverage: 88% covered")
        assert features[15] == 88


class TestPreviousFailureRate:
    def test_no_previous_failure(self):
        features = extract_features("Build succeeded.")
        assert features[16] == 0

    def test_previous_failure_keyword(self):
        features = extract_features("This pipeline was previously failed and flaky.")
        assert features[16] == 1


class TestConfigurationError:
    def test_no_configuration_error(self):
        features = extract_features("Build succeeded. All tests passed.")
        assert features[5] == 0

    def test_configuration_error_detected(self):
        log = (
            "ERROR: configuration error in deployment.yaml\n"
            "Environment variable DATABASE_URL not found\n"
            "Secret missing: API_KEY"
        )
        features = extract_features(log)
        assert features[5] == 1

    def test_dependency_not_configuration(self):
        features = extract_features("ModuleNotFoundError: No module named 'requests'")
        assert features[1] == 1
        assert features[5] == 0

# ── features_to_dict() ────────────────────────────────────────────────────────

class TestFeaturesToDict:
    def test_returns_dict(self):
        vector = [0] * 17
        result = features_to_dict(vector)
        assert isinstance(result, dict)

    def test_keys_match_feature_names(self):
        vector = [0] * 17
        result = features_to_dict(vector)
        assert list(result.keys()) == FEATURE_NAMES

    def test_values_preserved(self):
        vector = [0] * 17
        vector[0] = 3
        vector[1] = 1
        vector[2] = 0
        vector[3] = 1
        vector[4] = 1
        vector[5] = 0
        vector[6] = 150
        vector[7] = 12
        result = features_to_dict(vector)
        assert result["error_count"] == 3
        assert result["dependency_error"] == 1
        assert result["test_failed"] == 0
        assert result["timeout"] == 1
        assert result["build_failed"] == 1
        assert result["commit_size"] == 150
        assert result["build_time"] == 12

    def test_clean_pipeline_all_zeros(self):
        vector = [0] * 17
        vector[6] = DEFAULT_COMMIT_SIZE
        vector[7] = DEFAULT_BUILD_TIME
        result = features_to_dict(vector)
        assert result["error_count"] == 0
        assert result["dependency_error"] == 0
        assert result["test_failed"] == 0
        assert result["timeout"] == 0
        assert result["build_failed"] == 0


# ── Integration: full-log round-trip ─────────────────────────────────────────

class TestFullLogRoundTrip:
    def test_clean_log_features(self):
        """A clean success log should produce all-zero failure flags."""
        features = extract_features("Build succeeded. All 42 tests passed. No errors.")
        assert features[1] == 0, "dependency_error should be 0"
        assert features[2] == 0, "test_failed should be 0"
        assert features[3] == 0, "timeout should be 0"
        assert features[4] == 0, "build_failed should be 0"

    def test_fail_log_all_flags(self):
        """A log with all failure signals should set all failure flags."""
        features = extract_features(FAIL_LOG)
        assert features[0] >= 1,  "error_count should be >= 1"
        assert features[1] == 1,  "dependency_error should be 1"
        assert features[2] == 1,  "test_failed should be 1"
        assert features[3] == 1,  "timeout should be 1"
        assert features[4] == 1,  "build_failed should be 1"
        assert features[6] == 150, "commit_size should be 150"
        assert features[7] == 12,  "build_time should be 12"
