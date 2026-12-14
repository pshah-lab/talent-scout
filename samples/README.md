Sample runs, one folder per run (brief.json, brief.md, postings.json, run_log.md):

- `clear/`: "Data Analyst, Bangalore", a clear request with no questions
- `ambiguous/`: "Engineer, Texas", which pauses for clarification (answered "Software Engineer", "Statewide")

Regenerate them with:

    python -m scout "Data Analyst, Bangalore" --out samples/clear
    python -m scout "Engineer, Texas" --out samples/ambiguous
