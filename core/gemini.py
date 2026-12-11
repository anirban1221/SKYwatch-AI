"""Shared Gemini client setup and model fallback order."""
import os


def has_gemini():
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    model = os.environ.get("GEMINI_MODEL", "").strip()
    return bool(api_key and model and not model.startswith("gen-lang-client-"))


def model_chain():
    primary = os.environ.get("GEMINI_MODEL", "").strip()
    fallback = os.environ.get("GEMINI_FALLBACK_MODEL", "").strip()
    return list(dict.fromkeys(
        name for name in (primary, fallback)
        if name and not name.startswith("gen-lang-client-")
    ))


def is_quota_error(exc):
    msg = str(exc).lower()
    return any(tok in msg for tok in ("429", "resource_exhausted", "quotafailure", "quota", "rate limit"))


def client_with_retries(api_key):
    from google import genai
    from google.genai import types

    # Do not retry 429 multiple times: daily free-tier limits need instant provider failover.
    retry_options = types.HttpRetryOptions(
        attempts=2,
        initial_delay=1.0,
        max_delay=4.0,
        exp_base=2.0,
        jitter=0.5,
        http_status_codes=[408, 500, 502, 503, 504],
    )
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(retry_options=retry_options),
    )
    return client, types
