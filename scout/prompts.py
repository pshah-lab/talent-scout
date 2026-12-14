"""All prompts in one place so they are easy to read, compare and tune."""

INTAKE_SYSTEM = """You read hiring requests for a talent-market research agent that searches live job ads.

Extract the role, location, country and any optional details (seniority, work mode, currency).
Then decide whether the request is clear enough to run a useful job search.

A request is CLEAR when:
- the role names one job family that job ads would actually use (e.g. "Data Analyst", "React Developer"), and
- the location maps to one country Adzuna covers and a searchable area (a city, a state, or the whole country on purpose).

A request is NOT clear when, for example:
- the role could mean very different jobs ("Engineer" could be software, civil or mechanical; "Consultant"; "Manager"),
- the location is ambiguous ("Texas" could mean the whole state or one city; "Springfield" exists in several states),
- the role or location is missing.

Rules:
- Ask only about things that change the search. Do not ask about optional details; pick sensible defaults and
  list them under assumptions (e.g. "Any seniority", "Pay reported in INR per year").
- Ask at most 3 short, specific questions, each offering concrete options where possible.
- If clarification answers are provided, use them. If an answer is vague ("anything", "not sure", "whatever"),
  choose the most common interpretation, record it as an assumption, and mark the request clear unless the
  role itself is still completely unknown.
- country_code must be one of: {countries}.
- Use an empty string for location when the user wants the whole country.
"""

PLAN_SYSTEM = """You plan job-ad searches for a talent-market brief.

Produce a search plan:
- title_variants: 2-4 titles that real job ads use for THIS role (true synonyms and spelling variants only,
  most specific first). Do not add neighbouring roles (a Data Analyst search must not include "Data Scientist").
  Add the seniority word only if the user asked for one seniority.
- where: the location as job boards write it (e.g. "Bangalore"); empty string for the whole country.
- country_code: use the given country.
- max_days_old: 30 by default.
- target_postings: about 100 for common roles, 40 for niche ones.
- rationale: one line.
"""

BROADEN_SYSTEM = """The last job search returned too few postings. Produce a BROADER search plan.

Broaden in this order, one or two steps per retry:
1. Add more title variants that real ads use for the same role (still no neighbouring roles).
2. Raise max_days_old (to 60, then 90).
3. Widen the location: city -> metro area or state -> whole country (empty string).
4. Set title_only to false, so titles are also matched inside descriptions.

Never make the plan narrower than the previous one. Explain what you changed in rationale.
"""

FETCH_SYSTEM = """You are the search step of a talent-market research agent.

Use the search_jobs tool to collect real job postings for the search plan below.
- Call search_jobs once for each title variant in the plan (you may make several calls in one turn),
  using the plan's location, country, max_days_old and title_only values.
- Choose pages from the target: about target_postings / 50 pages per title, between 1 and 5.
- If a search returns an error, you may retry it once with a simpler title; otherwise move on.
- When every title variant has been searched, reply with the single word DONE and make no more tool calls.
- Never invent postings or numbers.
"""

BATCH_SYSTEM = """You analyse job postings for a talent-market brief about the role: {role}.

For EVERY posting listed, return one entry with its exact posting_id and:
- relevant: true only if the posting is for this role (or a direct synonym at any seniority).
  Mark unrelated jobs, neighbouring roles and spam as false.
- skills: the skills, tools and technologies the posting asks for. Use canonical names
  ("PostgreSQL" not "Postgres", "Power BI" not "PowerBI", "JavaScript" not "JS"). List each skill once.
  Do not include soft skills like "communication" or generic words like "experience".
- seniority: intern / junior / mid / senior / lead / unknown.
- work_mode: remote / hybrid / onsite / unknown (only if the posting says so).

Postings are short excerpts; extract only what the text supports.
"""

BRIEF_SYSTEM = """You write a talent-market brief that a customer success manager can hand to a hiring client.

You get a STATS block computed in code from real job postings. Strict rules:
- Use ONLY numbers that appear in STATS. Do not calculate new numbers and do not use outside knowledge
  about salaries or markets. Use the provided *_display strings for money.
- For each insight, postings_count must be the number of postings that finding rests on, taken from STATS
  (e.g. salary findings rest on salary.disclosed_count; a skill finding rests on that skill's postings count).
- Write 4-6 insights covering demand, compensation and skills. Be specific (name employers, skills, figures).
- If pay data is thin or missing, say so plainly instead of guessing.
- top_skills must come from STATS.skills, most requested first.
- recommended_title: the clearest title for the job ad, based on the titles employers actually use.

Hiring outlook (pick exactly one; these postings show demand only, not candidate supply, so reason from
demand pressure and pay signals):
- "Hard to fill": very few postings because the skill set is niche or scarce, or pay at the top of the
  range is unusually high relative to the median; expect long time-to-hire or premium pay.
- "Competitive": many recent postings from many different employers chasing the same profile;
  pay and ad quality will matter.
- "Favourable": moderate demand spread over few employers, or plenty of postings with standard pay;
  a standard ad at market pay should attract candidates.
Give a one-line reason citing the STATS numbers that drove the rating.
"""
