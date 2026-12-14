"""Turns postings + per-posting LLM extraction into market statistics.

All numbers in the brief come from here, computed in plain Python, so each one can be
traced to specific posting ids. The LLM's job is only to read each posting (is it
relevant, which skills does it ask for); counting and maths happen in code.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from typing import Any

from .normalize import age_days, annual_salary, canonical_skill, median, percentile

TOP_SKILLS = 15
TOP_EMPLOYERS = 8
EVIDENCE_IDS = 8  # how many example posting ids to keep per statistic


def money_display(value: float, currency: str) -> str:
    if currency == "INR":
        return f"₹{value / 100_000:.1f}L"  # lakh, how Indian salaries are usually quoted
    symbol = {"USD": "$", "GBP": "£", "EUR": "€", "AUD": "A$", "CAD": "C$", "SGD": "S$"}.get(currency, "")
    return f"{symbol}{value:,.0f}" if symbol else f"{value:,.0f} {currency}"


def compute_stats(
    postings: dict[str, dict[str, Any]],
    batch_results: list[dict[str, Any]],
    currency: str,
    now: datetime | None = None,
) -> dict[str, Any]:
    now = now or datetime.now(timezone.utc)
    by_id = {r["posting_id"]: r for r in batch_results}
    relevant = [p for pid, p in postings.items() if by_id.get(pid, {}).get("relevant")]
    n = len(relevant)
    stats: dict[str, Any] = {
        "postings_fetched": len(postings),
        "postings_analysed": len(by_id),
        "postings_relevant": n,
        "postings_irrelevant": len(by_id) - n,
        "keyword_fallback_used": sum(1 for r in batch_results if r.get("method") == "keyword"),
        "currency": currency,
    }
    if n == 0:
        stats.update(recency={}, employers={}, salary={"disclosed_count": 0, "disclosed_share": 0.0},
                     skills=[], seniority_mix={}, work_mode_mix={})
        return stats

    # ---- demand & recency
    ages = [a for a in (age_days(p.get("created"), now) for p in relevant) if a is not None]
    stats["recency"] = {
        "median_age_days": round(median(ages), 1) if ages else None,
        "posted_last_7_days": sum(a <= 7 for a in ages),
        "posted_last_30_days": sum(a <= 30 for a in ages),
    }
    companies = Counter(p["company"] for p in relevant if p["company"] and p["company"] != "Unknown")
    stats["employers"] = {
        "distinct_employers": len(companies),
        "top": [
            {"name": name, "postings": count,
             "posting_ids": [p["id"] for p in relevant if p["company"] == name][:EVIDENCE_IDS]}
            for name, count in companies.most_common(TOP_EMPLOYERS)
        ],
    }

    # ---- compensation (one currency, yearly)
    salaried, periods, predicted, missing = [], Counter(), 0, 0
    for p in relevant:
        value, period = annual_salary(p)
        if period == "predicted":
            predicted += 1
        elif period == "missing":
            missing += 1
        else:
            salaried.append((p["id"], value))
            periods[period] += 1
    salary: dict[str, Any] = {
        "currency": currency, "period": "year",
        "disclosed_count": 0, "disclosed_share": 0.0,
        "predicted_excluded": predicted, "no_salary": missing,
    }
    if salaried:
        mid = median([v for _, v in salaried])
        # drop obvious parsing outliers (more than 5x away from the median)
        kept = [(pid, v) for pid, v in salaried if mid / 5 <= v <= mid * 5]
        values = [v for _, v in kept]
        p25, p50, p75 = percentile(values, 0.25), percentile(values, 0.5), percentile(values, 0.75)
        salary.update(
            disclosed_count=len(kept),
            disclosed_share=round(len(kept) / n, 2),
            outliers_dropped=len(salaried) - len(kept),
            periods_detected=dict(periods),
            median=round(p50), p25=round(p25), p75=round(p75),
            min=round(min(values)), max=round(max(values)),
            median_display=money_display(p50, currency),
            p25_display=money_display(p25, currency),
            p75_display=money_display(p75, currency),
            posting_ids=[pid for pid, _ in kept][:EVIDENCE_IDS],
        )
    stats["salary"] = salary

    # ---- skills: each skill counted once per posting, spelling variants merged
    skill_postings: dict[str, list[str]] = {}
    spellings: dict[str, Counter[str]] = {}
    for p in relevant:
        skills = [canonical_skill(s) for s in by_id[p["id"]].get("skills", []) if s and s.strip()]
        spellings_here = {s.lower(): s for s in skills}  # "Excel" and "excel" are one skill
        for key, s in spellings_here.items():
            spellings.setdefault(key, Counter())[s] += 1
            skill_postings.setdefault(key, []).append(p["id"])
    # show each skill in its most common capitalisation; ties prefer the one with more capitals
    names = {k: max(c, key=lambda s: (c[s], sum(ch.isupper() for ch in s))) for k, c in spellings.items()}
    skill_postings = {names[k]: ids for k, ids in skill_postings.items()}
    ranked = sorted(skill_postings.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    stats["skills"] = [
        {"skill": s, "postings": len(ids), "share": round(len(ids) / n, 2), "posting_ids": ids[:EVIDENCE_IDS]}
        for s, ids in ranked[:TOP_SKILLS]
    ]

    stats["seniority_mix"] = dict(Counter(by_id[p["id"]].get("seniority", "unknown") for p in relevant))
    stats["work_mode_mix"] = dict(Counter(by_id[p["id"]].get("work_mode", "unknown") for p in relevant))
    stats["top_titles"] = [t for t, _ in Counter(p["title"] for p in relevant).most_common(6)]
    stats["relevant_posting_ids"] = [p["id"] for p in relevant]
    return stats
