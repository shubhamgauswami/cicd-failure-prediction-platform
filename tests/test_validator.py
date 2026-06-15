"""
Unit tests for src/validator.py

Tests cover:
  - Non-string inputs
  - Empty/blank strings
  - Strings below minimum length
  - Strings lacking CI/CD keywords (random text)
  - Valid logs containing various CI/CD keywords
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.validator import validate_log, MIN_LOG_LENGTH


# ── Invalid input types ───────────────────────────────────────────────────────

class TestNonStringInputs:
    def test_none_input(self):
        valid, msg = validate_log(None)
        assert valid is False
        assert "text string" in msg.lower()

    def test_integer_input(self):
        valid, msg = validate_log(42)
        assert valid is False

    def test_list_input(self):
        valid, msg = validate_log(["build", "failed"])
        assert valid is False

    def test_dict_input(self):
        valid, msg = validate_log({"log": "build failed"})
        assert valid is False


# ── Empty / blank strings ─────────────────────────────────────────────────────

class TestEmptyInputs:
    def test_empty_string(self):
        valid, msg = validate_log("")
        assert valid is False
        assert "empty" in msg.lower()

    def test_whitespace_only(self):
        valid, msg = validate_log("   \n\t  ")
        assert valid is False
        assert "empty" in msg.lower()

    def test_newlines_only(self):
        valid, msg = validate_log("\n\n\n")
        assert valid is False


# ── Too-short strings ─────────────────────────────────────────────────────────

class TestTooShortInputs:
    def test_single_word(self):
        valid, msg = validate_log("error")
        assert valid is False
        assert "short" in msg.lower() or "too short" in msg.lower()

    def test_below_minimum(self):
        short = "a" * (MIN_LOG_LENGTH - 1)
        valid, msg = validate_log(short)
        assert valid is False

    def test_exactly_minimum_but_no_keywords(self):
        # Meets length but no CI/CD keyword → should fail
        exact = "x" * MIN_LOG_LENGTH
        valid, msg = validate_log(exact)
        assert valid is False


# ── No CI/CD keywords ─────────────────────────────────────────────────────────

class TestNoCICDKeywords:
    def test_random_prose(self):
        # Note: "CI" and "CD" in this string match \bci\b and \bcd\b patterns,
        # so the validator correctly marks it as CI/CD-like. Use truly neutral text.
        valid, msg = validate_log(
            "The quick brown fox jumps over the lazy dog repeatedly. "
            "This sentence has absolutely no relevant terminology in it at all."
        )
        assert valid is False
        assert "ci/cd" in msg.lower() or "log" in msg.lower()

    def test_math_text(self):
        valid, msg = validate_log(
            "The integral of x squared from 0 to 1 equals one third. "
            "Differential equations describe many phenomena."
        )
        assert valid is False


# ── Valid CI/CD logs ──────────────────────────────────────────────────────────

class TestValidLogs:
    def test_error_keyword(self):
        valid, msg = validate_log("Step 1: Build — ERROR: cannot find file main.cpp")
        assert valid is True
        assert msg == ""

    def test_build_keyword(self):
        valid, msg = validate_log("Starting build process for project MyApp at 09:00 UTC")
        assert valid is True

    def test_test_keyword(self):
        valid, msg = validate_log("Running 42 tests in the integration test suite now")
        assert valid is True

    def test_fail_keyword(self):
        valid, msg = validate_log("Pipeline step 3 has failed with exit code 1.")
        assert valid is True

    def test_deploy_keyword(self):
        # The validator matches \bdeploy(ment)?\b — use the exact word "deploy"
        valid, msg = validate_log("Starting deploy of application to production environment now")
        assert valid is True

    def test_pipeline_keyword(self):
        valid, msg = validate_log("CI pipeline triggered by push to branch main-release")
        assert valid is True

    def test_docker_keyword(self):
        valid, msg = validate_log("Docker image build started for container registry push")
        assert valid is True

    def test_jenkins_keyword(self):
        valid, msg = validate_log("Jenkins job started at 08:30 on node build-agent-01")
        assert valid is True

    def test_npm_keyword(self):
        valid, msg = validate_log("Running npm install to fetch project dependencies now")
        assert valid is True

    def test_pytest_keyword(self):
        valid, msg = validate_log("pytest collected 30 items, running all test cases now")
        assert valid is True

    def test_timeout_keyword(self):
        valid, msg = validate_log("Job exceeded timeout threshold and was terminated early")
        assert valid is True

    def test_github_actions_keyword(self):
        valid, msg = validate_log("GitHub Actions workflow triggered on push to main branch")
        assert valid is True

    def test_complex_real_log(self):
        log = (
            "== CI Build Log ==\n"
            "Step 1: Checkout repository — OK\n"
            "Step 2: Install dependencies — pip install -r requirements.txt\n"
            "Step 3: Run tests — pytest tests/ -v\n"
            "ERROR: ModuleNotFoundError: No module named 'numpy'\n"
            "Build failed with exit code 1.\n"
        )
        valid, msg = validate_log(log)
        assert valid is True


# ── Return-value contract ─────────────────────────────────────────────────────

class TestReturnValueContract:
    def test_valid_returns_empty_message(self):
        valid, msg = validate_log("Build step failed with error code 127")
        assert valid is True
        assert msg == ""

    def test_invalid_returns_non_empty_message(self):
        valid, msg = validate_log("xyz")
        assert valid is False
        assert len(msg) > 0

    def test_return_is_tuple(self):
        result = validate_log("build error occurred in pipeline")
        assert isinstance(result, tuple)
        assert len(result) == 2
