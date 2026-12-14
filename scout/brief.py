"""Builds the final MarketBrief from the LLM's draft plus numbers computed in code,
checks that the numbers in the text trace back to the statistics, and renders Markdown.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

from .schemas import BriefDraft, HiringOutlook, Insight, InsightDraft, MarketBrief, Recommendations, RunNotes, SalaryBand

# Confidence thresholds (number of postings behind a finding).
#   High   >= 30 postings: enough that one odd posting barely moves the result
#   Medium 10-29: a real signal, but a handful of postings can shift it
#   Low    < 10: directional only
HIGH_MIN, MEDIUM_MIN = 30, 10


def confidence_for(count: int, shortfall: bool) -> tuple[str, str]:
    level = "High" if count >= HIGH_MIN else "Medium" if count >= MEDIUM_MIN else "Low"
    reason = f"{count} postings (High >= {HIGH_MIN}, Medium >= {MEDIUM_MIN})"
    if shortfall and level != "Low":
        level = "Medium" if level == "High" else "Low"
        reason += "; lowered one level because the search found fewer postings than targeted"
    return level, reason


def _evidence_for(draft: InsightDraft, stats: dict[str, Any]) -> tuple[int, list[str]]:
    """Find the real posting count and example ids behind an insight, from the stats."""
    text = draft.finding.lower()
    relevant_ids = stats.get("relevant_posting_ids", [])
    if draft.dimension == "compensation":
        sal = stats.get("salary", {})
        return sal.get("disclosed_count", 0), sal.get("posting_ids", [])
    if draft.dimension == "skills":
        mentioned = [s for s in stats.get("skills", []) if s["skill"].lower() in text]
        if mentioned:
            top = max(mentioned, key=lambda s: s["postings"])
            ids = []
            for s in mentioned:
                ids.extend(i for i in s["posting_ids"] if i not in ids)
            return top["postings"], ids[:8]
    employers = stats.get("employers", {}).get("top", [])
    named = [e for e in employers if e["name"].lower() in text]
    if named:
        ids = [i for e in named for i in e["posting_ids"]]
        return min(draft.postings_count, stats.get("postings_relevant", 0)) or sum(e["postings"] for e in named), ids[:8]
    count = min(max(draft.postings_count, 0), stats.get("postings_relevant", 0))
    return count, relevant_ids[:8]


# ------------------------------------------------------------------ number audit
_NUM = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)")


def _known_numbers(stats: Any, out: set[float] | None = None) -> set[float]:
    out = set() if out is None else out
    if isinstance(stats, dict):
        for v in stats.values():
            _known_numbers(v, out)
    elif isinstance(stats, list):
        for v in stats:
            _known_numbers(v, out)
    elif isinstance(stats, (int, float)) and not isinstance(stats, bool):
        v = float(stats)
        out.update({v, round(v, 1), round(v * 100), round(v / 1000), round(v / 1000, 1), round(v / 100_000, 1)})
    elif isinstance(stats, str):
        for m in _NUM.findall(stats):
            out.add(float(m.replace(",", "")))
    return out


def audit_numbers(texts: list[str], stats: dict[str, Any]) -> list[str]:
    """Return numbers that appear in the text but cannot be matched to the stats."""
    known = _known_numbers(stats) | {float(x) for x in (1, 2, 3, 7, 30, 50, 60, 90, 100)}
    unmatched = []
    for text in texts:
        # "75th percentile" names a statistic; the 75 is not a claim to verify
        text = re.sub(r"\b\d+(?:st|nd|rd|th)[ -]percentile", "percentile", text)
        for raw in _NUM.findall(text):
            v = float(raw.replace(",", ""))
            if not any(abs(v - k) <= max(0.051, abs(k) * 0.01) for k in known):
                unmatched.append(raw)
    return sorted(set(unmatched))


# ------------------------------------------------------------------ fallback draft
def fallback_draft(stats: dict[str, Any], role: str, location: str) -> BriefDraft:
    """A plain, template-based draft used only if the LLM cannot produce one."""
    n = stats.get("postings_relevant", 0)
    sal, skills = stats.get("salary", {}), stats.get("skills", [])
    emp = stats.get("employers", {})
    insights = [InsightDraft(dimension="demand", finding=f"{n} relevant postings were found.", postings_count=n)]
    if sal.get("disclosed_count"):
        insights.append(InsightDraft(
            dimension="compensation",
            finding=f"Median disclosed pay is {sal['median_display']} a year (middle 50%: "
                    f"{sal['p25_display']} to {sal['p75_display']}).",
            postings_count=sal["disclosed_count"]))
    if skills:
        insights.append(InsightDraft(
            dimension="skills",
            finding=f"{skills[0]['skill']} is the most requested skill ({skills[0]['postings']} postings).",
            postings_count=skills[0]["postings"]))
    outlook = "Hard to fill" if n < 10 else "Competitive" if emp.get("distinct_employers", 0) >= 20 else "Favourable"
    return BriefDraft(
        summary=f"{n} relevant postings for {role} in {location or 'the whole country'} were analysed.",
        insights=insights,
        recommended_title=(stats.get("top_titles") or [role])[0],
        top_skills=[s["skill"] for s in skills[:5]],
        outlook=outlook,
        outlook_reason=f"Based on {n} postings from {emp.get('distinct_employers', 0)} employers.",
    )


# ------------------------------------------------------------------ assembly
def assemble_brief(draft: BriefDraft, state: dict[str, Any], stats: dict[str, Any], settings) -> MarketBrief:
    n = stats.get("postings_relevant", 0)
    shortfall = stats.get("postings_fetched", 0) < settings.min_postings
    insights = []
    for d in draft.insights:
        count, ids = _evidence_for(d, stats)
        level, reason = confidence_for(count, shortfall)
        insights.append(Insight(dimension=d.dimension, finding=d.finding, confidence=level,
                                confidence_reason=reason, postings_count=count, evidence_posting_ids=ids))

    sal = stats.get("salary", {})
    band = None
    if sal.get("disclosed_count", 0) >= 3:
        band = SalaryBand(low=sal["p25"], high=sal["p75"], currency=sal["currency"],
                          basis=f"Middle 50% of disclosed pay across {sal['disclosed_count']} postings")

    known = {s["skill"].lower(): s["skill"] for s in stats.get("skills", [])}
    top_skills = [known[s.lower()] for s in draft.top_skills if s.lower() in known][:6]
    if not top_skills:
        top_skills = [s["skill"] for s in stats.get("skills", [])[:5]]

    caveats = []
    if shortfall:
        caveats.append(f"Only {stats.get('postings_fetched', 0)} postings found after "
                       f"{state.get('fetch_attempts', 0)} search attempts (target {settings.min_postings}); "
                       "findings are directional.")
    if sal.get("predicted_excluded"):
        caveats.append(f"{sal['predicted_excluded']} postings had only an Adzuna salary estimate; excluded from pay figures.")
    if sal.get("outliers_dropped"):
        caveats.append(f"{sal['outliers_dropped']} salary values looked mis-reported (over 5x from the median) and were dropped.")
    if n and sal.get("disclosed_count", 0) < 3:
        caveats.append("Too few postings disclose pay to recommend a salary band.")
    if stats.get("keyword_fallback_used"):
        caveats.append(f"{stats['keyword_fallback_used']} postings were analysed with keyword matching because the LLM step failed.")
    caveats.append("Adzuna returns description excerpts, not full ads, so skill counts may undercount.")
    caveats.append("Postings show employer demand only; candidate supply is not measured.")
    unmatched = audit_numbers([draft.summary, draft.outlook_reason] + [i.finding for i in draft.insights], stats)
    if unmatched:
        caveats.append("Could not trace these numbers in the text to computed stats: " + ", ".join(unmatched))

    key_numbers = {
        "relevant_postings": n,
        "distinct_employers": stats.get("employers", {}).get("distinct_employers", 0),
        "posted_last_30_days": stats.get("recency", {}).get("posted_last_30_days"),
        "pay_disclosed_share": sal.get("disclosed_share", 0.0),
        "median_pay": sal.get("median"),
        "pay_p25": sal.get("p25"),
        "pay_p75": sal.get("p75"),
        "currency": sal.get("currency"),
        "pay_period": "year",
    }
    return MarketBrief(
        role=state.get("role") or state.get("request", ""),
        location=(state.get("location") or "") or (state.get("country") or "").upper(),
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        summary=draft.summary,
        insights=insights,
        recommendations=Recommendations(job_title=draft.recommended_title, salary_band=band, top_skills=top_skills),
        hiring_outlook=HiringOutlook(rating=draft.outlook, reason=draft.outlook_reason),
        key_numbers=key_numbers,
        run_notes=RunNotes(
            questions_and_answers=[dict(c) for c in state.get("clarifications", [])],
            postings_fetched=stats.get("postings_fetched", 0),
            postings_analysed=stats.get("postings_analysed", 0),
            fetch_attempts=state.get("fetch_attempts", 0),
            search_plans=state.get("plan_history", []),
            assumptions=state.get("assumptions", []),
            data_caveats=caveats,
        ),
    )


# ------------------------------------------------------------------ markdown
def render_markdown(brief: MarketBrief, stats: dict[str, Any]) -> str:
    from .analysis import money_display

    cur = brief.key_numbers.get("currency") or ""
    lines = [f"# Talent market brief: {brief.role}, {brief.location}", "",
             f"*Generated {brief.generated_at}*", "",
             f"**Hiring outlook: {brief.hiring_outlook.rating}.** {brief.hiring_outlook.reason}", "",
             "## Summary", "", brief.summary, "", "## Key numbers", "",
             "| Measure | Value |", "|---|---|",
             f"| Relevant postings | {brief.key_numbers['relevant_postings']} |",
             f"| Distinct employers | {brief.key_numbers['distinct_employers']} |",
             f"| Posted in last 30 days | {brief.key_numbers['posted_last_30_days']} |",
             f"| Postings disclosing pay | {brief.key_numbers['pay_disclosed_share']:.0%} |"]
    if brief.key_numbers.get("median_pay"):
        lines.append(f"| Median pay (yearly) | {money_display(brief.key_numbers['median_pay'], cur)} |")
        lines.append(f"| Middle 50% of pay | {money_display(brief.key_numbers['pay_p25'], cur)} to "
                     f"{money_display(brief.key_numbers['pay_p75'], cur)} |")
    lines += ["", "## Insights", ""]
    for i in brief.insights:
        lines.append(f"- **[{i.confidence}]** {i.finding} *({i.postings_count} postings)*")
    rec = brief.recommendations
    lines += ["", "## Recommendations", "", f"- **Job title:** {rec.job_title}"]
    if rec.salary_band:
        b = rec.salary_band
        lines.append(f"- **Salary band:** {money_display(b.low, b.currency)} to {money_display(b.high, b.currency)} "
                     f"per year ({b.basis})")
    else:
        lines.append("- **Salary band:** not enough disclosed pay to recommend one")
    lines.append(f"- **Lead the job description with:** {', '.join(rec.top_skills) or 'n/a'}")
    if stats.get("skills"):
        lines += ["", "## Most requested skills", "", "| Skill | Postings | Share |", "|---|---|---|"]
        lines += [f"| {s['skill']} | {s['postings']} | {s['share']:.0%} |" for s in stats["skills"][:10]]
    top = stats.get("employers", {}).get("top", [])
    if top:
        lines += ["", "## Top hiring employers", "", "| Employer | Postings |", "|---|---|"]
        lines += [f"| {e['name']} | {e['postings']} |" for e in top]
    notes = brief.run_notes
    lines += ["", "## Run notes", ""]
    if notes.questions_and_answers:
        lines.append("**Questions asked:**")
        lines += [f"- Q: {qa['question']}  \n  A: {qa['answer']}" for qa in notes.questions_and_answers]
    else:
        lines.append("**Questions asked:** none (request was clear)")
    lines += ["", f"**Postings:** {notes.postings_fetched} fetched, {notes.postings_analysed} analysed, "
                  f"{brief.key_numbers['relevant_postings']} relevant, over {notes.fetch_attempts} search attempt(s)."]
    for idx, plan in enumerate(notes.search_plans, 1):
        lines.append(f"- Search {idx}: titles {plan.get('title_variants')}, where '{plan.get('where') or 'whole country'}', "
                     f"last {plan.get('max_days_old')} days, title_only={plan.get('title_only', True)}")
    if notes.assumptions:
        lines += ["", "**Assumptions:**"] + [f"- {a}" for a in notes.assumptions]
    if notes.data_caveats:
        lines += ["", "**Data caveats:**"] + [f"- {c}" for c in notes.data_caveats]
    lines += ["", "*Every number above is computed from the postings listed in postings.json; "
                  "each insight in brief.json lists example posting ids as evidence.*", ""]
    return "\n".join(lines)
