"""
Validator Module
Validates raw CI/CD log text before passing it to the ML pipeline.
Prevents garbage-in / garbage-out by checking structure and CI/CD authenticity.
"""

# Standard library
import re
from typing import Tuple

# ── Named constants ──────────────────────────────────────────────────────────
MIN_LOG_LENGTH: int = 20          # Minimum character count for a plausible log

# If the log contains at least one of these patterns, it is treated as CI/CD-like
_CICD_PATTERNS = [
    r"\berror\b",
    r"\bwarning\b",
    r"\btest(s)?\b",
    r"\bbuild\b",
    r"\bdeploy(ment)?\b",
    r"\bpipeline\b",
    r"\bstep\b",
    r"\bfail(ed|ure)?\b",
    r"\bpass(ed)?\b",
    r"\bcommit\b",
    r"\bdocker\b",
    r"\bnpm\b",
    r"\bpip\b",
    r"\bpackage\b",
    r"\bimport\b",
    r"\bmodule\b",
    r"\btimeout\b",
    r"\bcompil(e|ation|ing)\b",
    r"\binstall\b",
    r"\brun(ning)?\b",
    r"\bstage\b",
    r"\bjob\b",
    r"\bstep\b",
    r"\bexecution\b",
    r"\bassert(ion)?\b",
    r"\bpytest\b",
    r"\bjunit\b",
    r"\bgrade\b",
    r"\bmake\b",
    r"\bci\b",
    r"\bcd\b",
    r"\bgithub\s*actions\b",
    r"\bjenkins\b",
    r"\bgitlab\b",
    r"\bcircle\s*ci\b",
]


def validate_log(log: str) -> Tuple[bool, str]:
    """
    Validates that the input string is a plausible CI/CD log.

    Checks:
        1. Is a non-empty string
        2. Meets minimum length requirement
        3. Contains at least one CI/CD-recognisable keyword/pattern

    Args:
        log: The raw input string from the user.

    Returns:
        Tuple of (is_valid: bool, message: str).
        If valid, message is an empty string.
        If invalid, message explains why.
    """
    # Check type
    if not isinstance(log, str):
        return False, "Input must be a text string."

    # Check not blank
    stripped = log.strip()
    if not stripped:
        return False, "Log input is empty. Please paste a CI/CD log."

    # Check minimum length
    if len(stripped) < MIN_LOG_LENGTH:
        return False, f"Log is too short ({len(stripped)} chars). Please paste a complete CI/CD log."

    # Check for CI/CD-recognisable patterns
    log_lower = stripped.lower()
    for pattern in _CICD_PATTERNS:
        if re.search(pattern, log_lower):
            return True, ""

    return (
        False,
        "Input does not look like a CI/CD log. "
        "Please paste a real build/pipeline log containing keywords like "
        "'error', 'build', 'test', 'fail', 'deploy', etc.",
    )
