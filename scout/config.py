"""Settings read from environment variables (a local .env file is loaded if present).

Settings are read on every call to get_settings() rather than once at import time,
so tests and the CLI can change them without reloading modules.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

# Countries the Adzuna API covers, with the currency its salaries are quoted in.
ADZUNA_COUNTRIES: dict[str, str] = {
    "at": "EUR", "au": "AUD", "be": "EUR", "br": "BRL", "ca": "CAD", "ch": "CHF",
    "de": "EUR", "es": "EUR", "fr": "EUR", "gb": "GBP", "in": "INR", "it": "EUR",
    "mx": "MXN", "nl": "EUR", "nz": "NZD", "pl": "PLN", "sg": "SGD", "us": "USD",
    "za": "ZAR",
}


@dataclass(frozen=True)
class Settings:
    llm_model: str
    fallback_llm_model: str | None
    adzuna_app_id: str | None
    adzuna_app_key: str | None
    min_postings: int          # below this we broaden the search and fetch again
    max_fetch_retries: int     # how many times we may broaden (the spec says at most 2)
    max_clarify_rounds: int    # how many times we may pause to ask the user
    batch_size: int            # postings per LLM analysis call


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def get_settings() -> Settings:
    return Settings(
        llm_model=os.getenv("LLM_MODEL", "google_genai:gemini-3.5-flash-lite"),
        fallback_llm_model=os.getenv("FALLBACK_LLM_MODEL") or None,
        adzuna_app_id=os.getenv("ADZUNA_APP_ID") or None,
        adzuna_app_key=os.getenv("ADZUNA_APP_KEY") or None,
        min_postings=_int("MIN_POSTINGS", 30),
        max_fetch_retries=_int("MAX_FETCH_RETRIES", 2),
        max_clarify_rounds=_int("MAX_CLARIFY_ROUNDS", 2),
        batch_size=_int("BATCH_SIZE", 40),
    )
