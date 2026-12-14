"""Thin client for the Adzuna job search API, with retries for rate limits and timeouts.

Docs: https://developer.adzuna.com/docs/search
"""
from __future__ import annotations

import logging
import time
from typing import Any

import httpx

from .config import get_settings

log = logging.getLogger(__name__)

BASE_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
RESULTS_PER_PAGE = 50  # Adzuna's maximum
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class AdzunaError(RuntimeError):
    pass


def search_page(
    *,
    what: str,
    where: str,
    country: str,
    page: int = 1,
    max_days_old: int = 30,
    title_only: bool = True,
    max_attempts: int = 4,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Fetch one page of results. Retries with exponential backoff on 429/5xx/timeouts."""
    settings = get_settings()
    if not settings.adzuna_app_id or not settings.adzuna_app_key:
        raise AdzunaError("ADZUNA_APP_ID / ADZUNA_APP_KEY are not set (see .env.example)")

    params: dict[str, Any] = {
        "app_id": settings.adzuna_app_id,
        "app_key": settings.adzuna_app_key,
        "results_per_page": RESULTS_PER_PAGE,
        "max_days_old": max_days_old,
        "content-type": "application/json",
    }
    # title_only matches the words in the job title only (precise); `what` also searches descriptions (broad)
    params["title_only" if title_only else "what"] = what
    if where:
        params["where"] = where

    url = BASE_URL.format(country=country.lower(), page=page)
    for attempt in range(1, max_attempts + 1):
        try:
            resp = httpx.get(url, params=params, timeout=timeout)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            if attempt == max_attempts:
                raise AdzunaError(f"network error after {attempt} attempts: {exc}") from exc
            wait = 2**attempt
            log.warning("Adzuna network error (%s), retrying in %ss", exc, wait)
            time.sleep(wait)
            continue

        if resp.status_code == 200:
            return resp.json()
        if resp.status_code in RETRYABLE_STATUS and attempt < max_attempts:
            # Honour Retry-After if Adzuna sends it, otherwise back off exponentially
            wait = float(resp.headers.get("Retry-After") or 2**attempt)
            log.warning("Adzuna returned %s, retrying in %ss", resp.status_code, wait)
            time.sleep(min(wait, 30))
            continue
        raise AdzunaError(f"Adzuna returned HTTP {resp.status_code}: {resp.text[:200]}")
    raise AdzunaError("unreachable")


def search(
    *, what: str, where: str, country: str, max_days_old: int = 30, pages: int = 1, title_only: bool = True
) -> tuple[list[dict[str, Any]], int]:
    """Fetch up to `pages` pages. Returns (raw postings, Adzuna's total match count).

    If a later page fails we keep the pages we already have rather than losing them.
    """
    results: list[dict[str, Any]] = []
    total = 0
    for page in range(1, max(1, pages) + 1):
        try:
            data = search_page(
                what=what, where=where, country=country, page=page,
                max_days_old=max_days_old, title_only=title_only,
            )
        except AdzunaError:
            if results:
                log.warning("Stopping at page %d after an error; keeping %d postings", page, len(results))
                break
            raise
        total = int(data.get("count") or 0)
        batch = data.get("results") or []
        results.extend(batch)
        if len(batch) < RESULTS_PER_PAGE or len(results) >= total:
            break
    return results, total
