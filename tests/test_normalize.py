from scout.analysis import compute_stats
from scout.brief import audit_numbers
from scout.normalize import annual_salary, canonical_skill, dedupe, percentile


def p(**kw):
    base = {"id": "1", "title": "Data Analyst", "company": "A", "location": "X", "currency": "USD",
            "salary_min": None, "salary_max": None, "salary_is_predicted": False, "created": None, "description": ""}
    return {**base, **kw}


def test_salary_periods():
    assert annual_salary(p(salary_min=30, salary_max=40)) == (35 * 2080, "hourly")
    assert annual_salary(p(salary_min=5000, salary_max=5000)) == (60000, "monthly")
    assert annual_salary(p(salary_min=80000, salary_max=100000)) == (90000, "yearly")
    assert annual_salary(p(salary_min=90000, salary_is_predicted=True)) == (None, "predicted")
    assert annual_salary(p()) == (None, "missing")
    assert annual_salary(p(currency="INR", salary_min=50000, salary_max=50000)) == (600000, "monthly")
    assert annual_salary(p(currency="INR", salary_min=600000, salary_max=900000)) == (750000, "yearly")


def test_skill_variants_merge():
    assert canonical_skill("Postgres") == canonical_skill("postgresql") == "PostgreSQL"
    assert canonical_skill("PowerBI") == canonical_skill("Power BI") == "Power BI"
    assert canonical_skill("Kafka") == "Kafka"
    assert canonical_skill(".NET") == canonical_skill(".net.") == ".NET"


def test_skills_counted_once_per_posting():
    postings = {"1": p(id="1"), "2": p(id="2", company="B")}
    batch = [{"posting_id": "1", "relevant": True, "skills": ["Postgres", "PostgreSQL", "SQL"]},
             {"posting_id": "2", "relevant": True, "skills": ["postgresql"]}]
    stats = compute_stats(postings, batch, "USD")
    pg = next(s for s in stats["skills"] if s["skill"] == "PostgreSQL")
    assert pg["postings"] == 2 and pg["share"] == 1.0


def test_dedupe_by_id_and_signature():
    a = p(id="1", description="Join our team as an analyst")
    b = p(id="2", description="Join our team as an analyst")  # same ad under another id
    c = p(id="3", description="Second opening, different text")  # same employer, real second opening
    merged, dropped = dedupe({}, [a, a, b, c])
    assert set(merged) == {"1", "3"} and dropped == 2


def test_percentile():
    assert percentile([1, 2, 3, 4], 0.5) == 2.5
    assert percentile([10], 0.25) == 10


def test_percentile_names_are_not_audited_as_claims():
    assert audit_numbers(["The 25th percentile and 75th percentile."], {}) == []
    assert audit_numbers(["There are 75 roles."], {}) == ["75"]


def test_skills_differing_only_in_capitals_are_counted_together():
    postings = {i: {"id": i, "title": "Analyst", "company": "Acme", "country": "in"} for i in ("a", "b")}
    batch = [
        {"posting_id": "a", "relevant": True, "skills": ["business intelligence", "Business Intelligence"]},
        {"posting_id": "b", "relevant": True, "skills": ["Business Intelligence"]},
    ]
    skills = compute_stats(postings, batch, "INR")["skills"]
    assert [(s["skill"], s["postings"]) for s in skills] == [("Business Intelligence", 2)]
