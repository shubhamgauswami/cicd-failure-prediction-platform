"""
Realistic CI/CD log templates for training and validation.

All training features MUST be produced via extract_features(log) on these templates.
"""

import random
from typing import Dict, List

CLASS_NAMES: List[str] = [
    "PASS",
    "DEPENDENCY_FAILURE",
    "BUILD_FAILURE",
    "TEST_FAILURE",
    "TIMEOUT_FAILURE",
    "CONFIGURATION_FAILURE",
]

# Canonical logs used by tests and validation matrix (fixed, deterministic)
CANONICAL_LOGS: Dict[str, str] = {
    "PASS": """\
GitHub Actions workflow: build-and-deploy
Step 1/5: Checkout repository — OK
Step 2/5: Set up Python 3.11 — OK
Step 3/5: pip install -r requirements.txt — OK
Step 4/5: Running tests...
All tests passed 12/12
Test coverage: 92% covered
Docker build successful: sha256:abc123def456
Step 5/5: Deployment complete: service updated in production
Pipeline finished successfully
Build time: 28s
8 files changed, +120 -45""",
    "DEPENDENCY_FAILURE": """\
CI pipeline: install-dependencies
Step 2/6: RUN pip install -r requirements.txt
ERROR: ModuleNotFoundError: No module named 'requests'
pip install failed: Could not find a version that satisfies the requirement requests==2.99.0
dependency resolution failed: conflicting packages detected
ERROR: Package 'urllib3' requires a different Python version
build process terminated with exit code 1""",
    "BUILD_FAILURE": """\
CI pipeline: compile-and-build
Step 3/8: Compiling source files...
ERROR: compilation failed at line 42 in src/main.cpp
syntax error: expected ';' before 'return'
Build failed: linker error unresolved external symbol
Docker build failed due to missing base image layer
build process terminated with exit code 1""",
    "TEST_FAILURE": """\
CI pipeline: test-stage
Step 4/7: Running test suite with pytest...
FAILED tests/test_api.py::test_connection - AssertionError: expected 200 got 500
FAILED tests/test_auth.py::test_login - AssertionError: token mismatch
FAILED tests/test_db.py::test_query - TimeoutError: connection timed out after 30s
5 tests failed, 2 passed
AssertionError: expected status 200 got 500
Test stage exited with code 1""",
    "TIMEOUT_FAILURE": """\
CI pipeline: integration-tests
Step 5/9: Running integration test suite...
Waiting for service health check...
Process timed out after 600 seconds
Job exceeded timeout threshold and was terminated
Pipeline step deployment timeout after 30 minutes
ERROR: timeout waiting for container to become ready""",
    "CONFIGURATION_FAILURE": """\
CI pipeline: deploy-staging
Step 2/5: Load deployment configuration
ERROR: configuration error in deployment.yaml
Environment variable DATABASE_URL not found
Invalid config: missing required field api_key
Credentials missing for container registry
Secret missing: KUBECONFIG secret not found in vault
deployment configuration validation failed""",
    "MIXED_FAILURE": """\
CI pipeline: full-build
ERROR: ModuleNotFoundError: No module named 'numpy'
FAILED tests/test_api.py::test_health - AssertionError
Compilation failed in legacy module
Process timed out after 300 seconds
configuration error: env var API_ENDPOINT missing""",
}

_PASS_SNIPPETS = [
    "Pipeline finished successfully.\nBuild time: {bt}s\nAll tests passed {n}/{n}.",
    "GitLab CI job succeeded.\nDeploy to production complete.\nBuild time: {bt}s\nTest coverage: {cov}% covered.",
    "Jenkins build #{bid} SUCCESS.\nRunning pytest: 48 passed.\nDocker push complete.\nBuild time: {bt}s",
    "CircleCI workflow passed.\nnpm ci completed.\nnpm test: all suites green.\nBuild time: {bt}s",
]

_DEPENDENCY_SNIPPETS = [
    "ERROR: ModuleNotFoundError: No module named '{pkg}'\npip install failed.\nbuild terminated with exit code 1.",
    "ImportError: cannot import name '{pkg}'\npackage not found in registry.\ndependency resolution failed.",
    "ERROR: Could not find a version that satisfies the requirement {pkg}==9.9.9\nNo matching distribution found.",
]

_BUILD_SNIPPETS = [
    "ERROR: compilation failed at line {line}.\nBuild failed: syntax error.\nDocker build failed.",
    "Compilation failed: undefined reference to `main`\nBuild failed at step compile.\nexit code 1.",
    "ERROR: maven compilation failure\nBuild failed: cannot find symbol class Foo",
]

_TEST_SNIPPETS = [
    "FAILED tests/test_{t}.py::{t} - AssertionError: expected {a} got {b}\n{n} tests failed, {p} passed.",
    "pytest: {n} failed, {p} passed.\nAssertionError in test suite.\nTest stage exited with code 1.",
    "JUnit: Tests run: {total}, Failures: {n}\nTest FAILURE: integration suite",
]

_TIMEOUT_SNIPPETS = [
    "Process timed out after {sec} seconds.\nJob exceeded timeout threshold.\nPipeline terminated.",
    "ERROR: timeout waiting for health check ({sec}s).\nStep 'integration-test' timed out.",
    "Deployment step timeout after {sec} seconds.\nBuild agent lost connection.",
]

_CONFIG_SNIPPETS = [
    "ERROR: configuration error in {file}.\nEnvironment variable {var} not found.\nInvalid config.",
    "Credentials missing for {svc}.\nSecret missing: {secret} not found.\ndeployment configuration failed.",
    "config file missing: {file}\nenv var {var} is not set.\nconfiguration validation error.",
]


def _render(template: str, rng: random.Random, **kwargs) -> str:
    values = {
        "bt": rng.randint(8, 45),
        "n": rng.randint(5, 50),
        "cov": rng.randint(80, 99),
        "bid": rng.randint(100, 9999),
        "pkg": rng.choice(["requests", "numpy", "pandas", "flask", "django"]),
        "line": rng.randint(10, 200),
        "t": rng.choice(["api", "auth", "db", "unit"]),
        "a": rng.choice([200, 201]),
        "b": rng.choice([500, 404, 403]),
        "p": rng.randint(1, 10),
        "total": rng.randint(10, 100),
        "sec": rng.choice([300, 600, 900, 1800]),
        "file": rng.choice(["deployment.yaml", "app.config", "settings.json"]),
        "var": rng.choice(["DATABASE_URL", "API_KEY", "AWS_REGION", "KUBECONFIG"]),
        "secret": rng.choice(["REGISTRY_TOKEN", "DB_PASSWORD", "TLS_CERT"]),
        "svc": rng.choice(["docker registry", "kubernetes", "aws"]),
    }
    values.update(kwargs)
    return template.format(**{k: values[k] for k in values})


def generate_logs_for_class(class_name: str, count: int, seed: int = 42) -> List[str]:
    """Generate `count` realistic log strings for a failure class."""
    rng = random.Random(seed + hash(class_name) % 10000)
    logs: List[str] = []

    if class_name == "PASS":
        snippets = _PASS_SNIPPETS
    elif class_name == "DEPENDENCY_FAILURE":
        snippets = _DEPENDENCY_SNIPPETS
    elif class_name == "BUILD_FAILURE":
        snippets = _BUILD_SNIPPETS
    elif class_name == "TEST_FAILURE":
        snippets = _TEST_SNIPPETS
    elif class_name == "TIMEOUT_FAILURE":
        snippets = _TIMEOUT_SNIPPETS
    elif class_name == "CONFIGURATION_FAILURE":
        snippets = _CONFIG_SNIPPETS
    else:
        return logs

    for i in range(count):
        header = f"CI/CD pipeline run #{rng.randint(1000, 99999)}\n"
        body = _render(rng.choice(snippets), rng)
        logs.append(header + body)

    return logs


def generate_training_logs(n_per_class: int = 120, seed: int = 42) -> List[tuple]:
    """
    Returns list of (log_text, class_index) for all classes.
    Includes canonical logs plus generated variations.
    """
    rows: List[tuple] = []
    for idx, class_name in enumerate(CLASS_NAMES):
        # Always include canonical example
        rows.append((CANONICAL_LOGS[class_name], idx))
        generated = generate_logs_for_class(class_name, n_per_class - 1, seed=seed + idx)
        for log in generated:
            rows.append((log, idx))
    return rows
