"""Pure-Python data cleaning: posting normalisation, de-duplication, salary
normalisation and skill-name merging. No LLM calls here, so every number the brief
reports can be recomputed from the raw postings.
"""
from __future__ import annotations

import re
import statistics
from datetime import datetime, timezone
from typing import Any

from .config import ADZUNA_COUNTRIES

HOURS_PER_YEAR = 2080   # 40 h x 52 weeks
WORKDAYS_PER_YEAR = 260


def _public_url(url: str | None) -> str | None:
    """Drop utm_source, which Adzuna fills with our app ID, so it isn't saved to disk."""
    return re.sub(r"(?<=[?&])utm_source=[^&]*&?", "", url).rstrip("?&") if url else url


def normalize_posting(raw: dict[str, Any], country: str, query: str) -> dict[str, Any]:
    """Keep only the fields we use, with stable names."""
    company = (raw.get("company") or {}).get("display_name") or "Unknown"
    location = (raw.get("location") or {}).get("display_name") or ""
    return {
        "id": str(raw.get("id") or ""),
        "title": (raw.get("title") or "").strip(),
        "company": company.strip(),
        "location": location.strip(),
        "created": raw.get("created"),
        "description": (raw.get("description") or "")[:700],
        "salary_min": _num(raw.get("salary_min")),
        "salary_max": _num(raw.get("salary_max")),
        # Adzuna estimates salaries for some ads; "1" means the number is Adzuna's guess, not the employer's
        "salary_is_predicted": str(raw.get("salary_is_predicted", "0")) == "1",
        "contract_time": raw.get("contract_time"),
        "url": _public_url(raw.get("redirect_url")),
        "country": country,
        "currency": ADZUNA_COUNTRIES.get(country, "?"),
        "source_query": query,
    }


def _num(value: Any) -> float | None:
    try:
        v = float(value)
        return v if v > 0 else None
    except (TypeError, ValueError):
        return None


def _key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _signature(p: dict) -> tuple[str, str, str, str]:
    # Same title, employer, location AND opening text = the same ad posted twice.
    # (Title + employer + location alone is not enough: one employer often has several
    # genuine openings with the same title in one city.)
    return _key(p["title"]), _key(p["company"]), _key(p["location"]), _key(p.get("description", ""))[:120]


def dedupe(existing: dict[str, dict], new: list[dict]) -> tuple[dict[str, dict], int]:
    """Merge new postings into existing ones. Two postings are duplicates if they share
    an Adzuna id (the same ad returned by two searches) or the same signature (the same
    ad syndicated under two ids). Returns (merged postings, number of duplicates dropped)."""
    merged = dict(existing)
    seen = {_signature(p) for p in merged.values()}
    dropped = 0
    for p in new:
        sig = _signature(p)
        if not p["id"] or p["id"] in merged or sig in seen:
            dropped += 1
            continue
        merged[p["id"]] = p
        seen.add(sig)
    return merged, dropped


# ------------------------------------------------------------------ salary
def annual_salary(p: dict[str, Any]) -> tuple[float | None, str]:
    """Midpoint salary converted to a yearly figure, plus the period we assumed.

    Adzuna mostly reports yearly pay, but some ads quote hourly, daily or monthly
    rates in the same field. We infer the period from the size of the number.
    Predicted (estimated) salaries are excluded: they are not evidence from employers.
    """
    if p.get("salary_is_predicted"):
        return None, "predicted"
    lo, hi = p.get("salary_min"), p.get("salary_max")
    if lo is None and hi is None:
        return None, "missing"
    mid = ((lo or hi) + (hi or lo)) / 2

    if p.get("currency") == "INR":
        # Indian ads: yearly figures are usually in lakhs (>= 1.5 lakh); smaller ones are monthly.
        if mid < 1_000:
            return mid * HOURS_PER_YEAR, "hourly"
        if mid < 150_000:
            return mid * 12, "monthly"
        return mid, "yearly"
    if mid < 300:
        return mid * HOURS_PER_YEAR, "hourly"
    if mid < 1_500:
        return mid * WORKDAYS_PER_YEAR, "daily"
    if mid < 12_000:
        return mid * 12, "monthly"
    return mid, "yearly"


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolation percentile (q between 0 and 1)."""
    s = sorted(values)
    if not s:
        raise ValueError("no values")
    if len(s) == 1:
        return s[0]
    pos = (len(s) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def median(values: list[float]) -> float:
    return statistics.median(values)


# ------------------------------------------------------------------ skills
# Spelling variants -> one canonical name. The LLM is also asked for canonical names;
# this table catches what it misses so counts are not split.
SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "postgre sql": "PostgreSQL",
    "js": "JavaScript", "javascript": "JavaScript", "ts": "TypeScript", "typescript": "TypeScript",
    "node": "Node.js", "nodejs": "Node.js", "node js": "Node.js",
    "react": "React", "reactjs": "React", "react js": "React",
    "py": "Python", "python": "Python", "python3": "Python",
    "ms excel": "Excel", "microsoft excel": "Excel", "excel": "Excel", "advanced excel": "Excel",
    "powerbi": "Power BI", "power bi": "Power BI", "microsoft power bi": "Power BI",
    "tableau": "Tableau", "sql": "SQL", "mysql": "MySQL", "ms sql": "SQL Server", "mssql": "SQL Server",
    "sql server": "SQL Server", "aws": "AWS", "amazon web services": "AWS",
    "gcp": "Google Cloud", "google cloud platform": "Google Cloud", "google cloud": "Google Cloud",
    "azure": "Azure", "microsoft azure": "Azure", "k8s": "Kubernetes", "kubernetes": "Kubernetes",
    "docker": "Docker", "ml": "Machine Learning", "machine learning": "Machine Learning",
    "golang": "Go", "go": "Go", "c sharp": "C#", "c#": "C#", "dotnet": ".NET", ".net": ".NET",
    "autocad": "AutoCAD", "ci cd": "CI/CD", "ci/cd": "CI/CD", "rest api": "REST APIs", "rest apis": "REST APIs",
    "gen ai": "Generative AI", "genai": "Generative AI", "generative ai": "Generative AI",
    "llm": "LLMs", "llms": "LLMs", "nlp": "NLP", "pandas": "pandas", "numpy": "NumPy",
}


def canonical_skill(name: str) -> str:
    cleaned = re.sub(r"\s+", " ", name.strip().lstrip(",;:").rstrip(".,;:")).strip()
    key = cleaned.lower().replace("-", " ")
    return SKILL_ALIASES.get(key) or SKILL_ALIASES.get(key.replace(" ", "")) or cleaned


def keyword_skills(text: str) -> list[str]:
    """Fallback skill extraction (used only if the LLM batch fails): match known skill names."""
    low = " " + _key(text) + " "
    found = {canon for alias, canon in SKILL_ALIASES.items() if f" {_key(alias)} " in low and len(alias) > 2}
    return sorted(found)


def age_days(created: str | None, now: datetime | None = None) -> float | None:
    if not created:
        return None
    try:
        dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
    except ValueError:
        return None
    now = now or datetime.now(timezone.utc)
    return max(0.0, (now - dt).total_seconds() / 86400)
