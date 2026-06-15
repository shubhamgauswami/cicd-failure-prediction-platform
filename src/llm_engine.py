"""
LLM Engine Module
Calls the Groq API (llama-3.3-70b-versatile) to generate actionable fix suggestions
for CI/CD pipeline failures detected by the ML model.

Architecture note: This is a complementary Large Language Model component.
XGBoost (ML) classifies whether the pipeline will fail.
Llama 3 via Groq (LLM) explains *how* to fix it. Two models, different roles.
"""

# Standard library
import os
from typing import List

# Third-party
from dotenv import load_dotenv

# Load .env FIRST so GROQ_API_KEY is available before client initialisation
# override=True forces fresh read — prevents stale OS env var being used
load_dotenv(override=True)

from groq import Groq as _GroqClient

# ── Named constants ──────────────────────────────────────────────────────────
_MODEL_ID: str = "llama-3.3-70b-versatile"  # Current Groq model (llama3-8b-8192 decommissioned)
_MAX_TOKENS: int = 512
_SYSTEM_ROLE: str = (
    "You are a senior DevOps engineer. You give concise, numbered, "
    "actionable fix steps for CI/CD pipeline failures. No preamble, no sign-off."
)


def get_fix_suggestions(
    failed_features: List[str],
    log_excerpt: str = "",
    error_type: str = "Unknown",
) -> str:
    """
    Calls the Groq LLM API to generate 3-5 actionable fix steps for a failed
    CI/CD pipeline.

    Args:
        failed_features: List of feature names that triggered the FAIL prediction
                         (e.g. ["dependency_error", "test_failed"]).
        log_excerpt:     First 500 characters of the raw log for context.
        error_type:      Human-readable error category string.

    Returns:
        A formatted string with numbered fix steps.
        Returns a graceful warning string if the API is unavailable or fails.
    """
    # ── Guard: API key checks ─────────────────────────────────────────────────
    api_key: str = os.getenv("GROQ_API_KEY", "")

    if not api_key:
        return (
            "⚠️ **GROQ_API_KEY not found.**\n"
            "Create a `.env` file in the project root with:\n"
            "`GROQ_API_KEY=your_key_here`"
        )

    if api_key == "your_groq_api_key_here":
        return (
            "⚠️ **GROQ_API_KEY is still the placeholder.**\n"
            "Replace it with your real key from https://console.groq.com"
        )

    # ── Build prompt ──────────────────────────────────────────────────────────
    features_str = ", ".join(failed_features) if failed_features else "unknown"
    log_context = log_excerpt[:500] if log_excerpt else "(no log excerpt provided)"

    prompt = (
        f"A CI/CD pipeline has FAILED.\n\n"
        f"**Error Type:** {error_type}\n"
        f"**Triggered failure features:** {features_str}\n"
        f"**Log excerpt:**\n```\n{log_context}\n```\n\n"
        f"Provide exactly 3 to 5 numbered, specific, actionable fix steps "
        f"targeting the detected error type. Be concise and practical."
    )

    # ── API call ──────────────────────────────────────────────────────────────
    try:
        client = _GroqClient(api_key=api_key)
        response = client.chat.completions.create(
            model=_MODEL_ID,
            messages=[
                {"role": "system", "content": _SYSTEM_ROLE},
                {"role": "user",   "content": prompt},
            ],
            max_tokens=_MAX_TOKENS,
            temperature=0.3,   # Low temperature → deterministic, factual output
        )
        return response.choices[0].message.content.strip()

    except Exception as exc:
        return (
            f"⚠️ **Groq API call failed.**\n"
            f"Error: `{exc}`\n\n"
            f"**Manual fix hints based on detected features:**\n"
            + _fallback_hints(failed_features)
        )


# ── Private helpers ───────────────────────────────────────────────────────────

def _fallback_hints(features: List[str]) -> str:
    """
    Returns rule-based fix hints when the LLM API is unavailable.

    Args:
        features: List of failed feature names.

    Returns:
        A formatted string of fallback hints.
    """
    hints = []
    if "dependency_error" in features:
        hints.append("1. Run `pip install -r requirements.txt` to reinstall dependencies.")
        hints.append("2. Pin package versions in requirements.txt to avoid version conflicts.")
    if "test_failed" in features:
        hints.append("3. Run `pytest -v` locally to identify failing tests.")
        hints.append("4. Review recent commits for logic changes that broke test assertions.")
    if "timeout" in features:
        hints.append("5. Increase timeout limits in your CI config (e.g., `timeout-minutes: 30`).")
    if "build_failed" in features:
        hints.append("6. Check compiler version compatibility and Dockerfile syntax.")
    if not hints:
        hints.append("1. Review the full log output for specific error messages.")
        hints.append("2. Ensure all environment variables are correctly configured.")
        hints.append("3. Try a clean build by clearing caches.")
    return "\n".join(hints)
