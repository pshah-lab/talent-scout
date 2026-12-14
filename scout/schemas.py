"""Pydantic models for every structured LLM output and for the final brief.

The LLM is never asked for free text that we then parse: each LLM call is bound to
one of these models with `with_structured_output`, so we get validated objects back.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Confidence = Literal["High", "Medium", "Low"]
OutlookRating = Literal["Favourable", "Competitive", "Hard to fill"]


# ---------------------------------------------------------------- intake / clarify
class IntakeResult(BaseModel):
    """How the LLM reads the hiring request (plus any clarification answers so far)."""

    role: str | None = Field(None, description="Specific job title, e.g. 'Data Analyst'. Null if unknown.")
    location: str | None = Field(
        None, description="City or region as the user means it. Empty string means the whole country."
    )
    country_code: str | None = Field(
        None, description="Two-letter Adzuna country code, e.g. 'in', 'us', 'gb'. Null if unknown."
    )
    seniority: str | None = Field(None, description="e.g. junior, mid, senior. Null if not given.")
    work_mode: Literal["remote", "hybrid", "onsite", "any"] = Field(
        "any", description="Work arrangement asked for; 'any' if not given."
    )
    currency: str | None = Field(None, description="ISO currency code if the user asked for one.")
    is_clear: bool = Field(description="True if we can run a useful job search without asking anything.")
    ambiguities: list[str] = Field(default_factory=list, description="What is unclear, one item each.")
    questions: list[str] = Field(
        default_factory=list, description="1-3 short, targeted questions that resolve the ambiguities."
    )
    assumptions: list[str] = Field(
        default_factory=list, description="Reasonable defaults chosen without asking (e.g. 'any seniority')."
    )


# ---------------------------------------------------------------- search plan
class SearchPlan(BaseModel):
    title_variants: list[str] = Field(description="1-5 job titles to search, most specific first.")
    where: str = Field(description="Location text for the jobs API. Empty string = whole country.")
    country_code: str = Field(description="Two-letter Adzuna country code.")
    max_days_old: int = Field(30, description="Only postings newer than this many days.")
    target_postings: int = Field(100, description="Roughly how many postings we want.")
    title_only: bool = Field(True, description="True: match titles only (precise). False: also descriptions.")
    rationale: str = Field("", description="One line on why this plan.")


# ---------------------------------------------------------------- batch analysis
class PostingAnalysis(BaseModel):
    posting_id: str
    relevant: bool = Field(description="Does this posting match the role being researched?")
    skills: list[str] = Field(
        default_factory=list,
        description="Skills/tools the posting asks for, canonical names (e.g. 'PostgreSQL', 'Power BI').",
    )
    seniority: Literal["intern", "junior", "mid", "senior", "lead", "unknown"] = "unknown"
    work_mode: Literal["remote", "hybrid", "onsite", "unknown"] = "unknown"


class BatchAnalysis(BaseModel):
    postings: list[PostingAnalysis]


# ---------------------------------------------------------------- brief
class InsightDraft(BaseModel):
    dimension: Literal["demand", "compensation", "skills", "other"]
    finding: str = Field(description="One specific sentence. Use only numbers from the STATS block.")
    stat_keys: list[str] = Field(
        default_factory=list, description="Which STATS fields support this finding, e.g. ['salary.median']."
    )
    postings_count: int = Field(description="How many postings this finding rests on.")


class BriefDraft(BaseModel):
    """What the LLM writes. Code then adds confidence tags, the salary band and run notes."""

    summary: str = Field(description="2-3 sentences on the market for this role and location.")
    insights: list[InsightDraft] = Field(description="4-6 findings across demand, pay and skills.")
    recommended_title: str
    top_skills: list[str] = Field(description="3-6 skills to lead the job description with, from STATS.skills.")
    outlook: OutlookRating
    outlook_reason: str = Field(description="One line, citing the numbers that drove the rating.")


class Insight(BaseModel):
    dimension: str
    finding: str
    confidence: Confidence
    confidence_reason: str
    postings_count: int
    evidence_posting_ids: list[str]


class SalaryBand(BaseModel):
    low: float
    high: float
    currency: str
    period: Literal["year"] = "year"
    basis: str


class Recommendations(BaseModel):
    job_title: str
    salary_band: SalaryBand | None
    top_skills: list[str]


class HiringOutlook(BaseModel):
    rating: OutlookRating
    reason: str


class RunNotes(BaseModel):
    questions_and_answers: list[dict[str, str]]
    postings_fetched: int
    postings_analysed: int
    fetch_attempts: int
    search_plans: list[dict]
    assumptions: list[str]
    data_caveats: list[str]


class MarketBrief(BaseModel):
    role: str
    location: str
    generated_at: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    key_numbers: dict
    run_notes: RunNotes
