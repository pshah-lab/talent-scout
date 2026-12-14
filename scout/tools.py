"""The jobs API exposed as a LangChain tool.

The model sees the tool's name, docstring and argument types, and decides which
searches to run. `response_format="content_and_artifact"` lets the tool return two
things: a short text summary the model reads (content) and the full list of postings
(artifact). The artifact is kept on the ToolMessage for our own code and never sent
back to the model, which keeps its context small.
"""
from __future__ import annotations

from collections import Counter
from typing import Any

from langchain_core.tools import tool

from . import adzuna
from .config import ADZUNA_COUNTRIES
from .normalize import normalize_posting


@tool(response_format="content_and_artifact")
def search_jobs(
    title: str,
    where: str = "",
    country: str = "in",
    max_days_old: int = 30,
    pages: int = 2,
    title_only: bool = True,
) -> tuple[str, dict[str, Any]]:
    """Search live job postings on Adzuna.

    Args:
        title: Job title to search for, e.g. "data analyst". Use one title per call.
        where: City or region, e.g. "Bangalore" or "Texas". Empty string searches the whole country.
        country: Two-letter country code supported by Adzuna, e.g. "in", "us", "gb".
        max_days_old: Only return postings published in the last N days.
        pages: How many pages of 50 results to fetch (1-5). Use more pages for common roles.
        title_only: True matches the title only (precise). False also matches descriptions (broader).
    """
    country = (country or "in").lower()
    if country not in ADZUNA_COUNTRIES:
        msg = f"ERROR: country '{country}' is not supported. Use one of: {', '.join(sorted(ADZUNA_COUNTRIES))}."
        return msg, {"postings": [], "total": 0, "query": title, "error": msg}
    pages = max(1, min(int(pages), 5))
    try:
        raw, total = adzuna.search(
            what=title, where=where, country=country,
            max_days_old=max_days_old, pages=pages, title_only=title_only,
        )
    except adzuna.AdzunaError as exc:
        # Return the error as text instead of raising, so the model can adapt (e.g. try a
        # different title) and the run continues with whatever other searches returned.
        msg = f"ERROR: search for '{title}' in '{where or country}' failed: {exc}"
        return msg, {"postings": [], "total": 0, "query": title, "error": str(exc)}

    postings = [normalize_posting(r, country, title) for r in raw]
    top_titles = ", ".join(t for t, _ in Counter(p["title"] for p in postings).most_common(5))
    content = (
        f"'{title}' in '{where or country.upper()}': Adzuna reports {total} matching postings; "
        f"fetched {len(postings)}. Common titles: {top_titles or 'none'}."
    )
    return content, {"postings": postings, "total": total, "query": title, "where": where, "error": None}
