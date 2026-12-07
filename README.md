# Hiring Planner

A Streamlit app for talent acquisition and internal mobility teams. It turns a hiring request into a plan and checks it against live San Francisco Bay Area market data for data analyst, data scientist and analytics engineer roles.

## What it does

Enter a role, the number of hires, a target start date, the planned base salary and the share to fill internally. Optionally paste or upload the job description first: the app reads the job title from it and picks the market data to use. You can also set your own funnel conversion rates. The app returns:

- **Any job title.** A title that names a tracked role (data analyst, data scientist, analytics engineer) uses the pipeline's collected postings. Any other title is searched on Adzuna live, for Bay Area postings with that title (cached for 6 hours), so pay, competition and skills work for roles the pipeline doesn't track. You can switch between them.
- **Sourcing tips.** Turns the job description's requirements into search keywords: title variants for the role, the skills to filter on (concrete tools and technologies first), seniority and exclusions. You pick which ones to use, and it writes a focused and a broader Boolean search for LinkedIn Recruiter or an ATS, plus a Google X-ray of public LinkedIn profiles. It also names the employers hiring most for the role, to use as a company filter.
- **Candidate funnel.** Applicants, screens, interviews, final loops and offers needed, worked back from accepted offers using the conversion rate you set for each stage.
- **Team load.** Recruiters needed for the sourcing window, and total interviewer hours.
- **When to open the req.** Worked back from the start date with a standard 63-day process. If that date has passed, it warns and shows the earliest realistic start.
- **Market check.** Competing employers and posting volume for the role, and where the offer ranks among employer-posted salaries.
- **Internal mobility.** Skill overlap between the role and the internal roles you pick (starting with the four closest), from the role skill lists in `taxonomy/`: the core skills each source role would need to build, what's already shared, and which role to source internal moves from.
- **Export.** The plan as a Markdown file.

## Role and skill taxonomy

`taxonomy/` holds a role and skill list for a typical tech company, written as rules of thumb (not measured):

- `roles.csv`: 70 roles in 13 families (engineering, data, product, design, security, IT, sales, marketing, customer, operations, finance, people, legal), each with a title pattern and the title variants to search for. A job title maps to the first role whose pattern matches, so specific titles come first in the file.
- `skills.csv`: 279 skills, each with a text pattern used to find it in job descriptions and postings. The first 23 are the pipeline's own skills, unchanged, so market shares line up.
- `role_skills.csv`: each role's core and nice-to-have skills.

They drive the role profile picked from the job title, the sourcing keywords, and internal mobility. Edit them to match your company's roles; the app reads them on start.

## Data

Market data comes from the dbt models built by **Job Posting Monitor**, a separate project that collects Adzuna postings every 6 hours into BigQuery. The planner reads `dim_postings`, `bridge_posting_roles` and `mart_skill_mentions`, plus the `skills` seed for the job description check (if it's missing, that check is skipped).

- **BigQuery:** set `BQ_PROJECT` and `GCP_SA_KEY` (a read-only service account's JSON key).
- **Live search (optional):** set `ADZUNA_APP_ID` and `ADZUNA_APP_KEY` to look up titles the pipeline doesn't track. Each new title costs 3 Adzuna API calls (cached for 6 hours).
- **Locally:** it reads `../job-posting-monitor/data/job_market.duckdb` by default, or the file named in `JOB_MARKET_DB`.

## Limitations

- **Planning assumptions are rules of thumb, not measurements.** Funnel conversion rates start from rough defaults; set them to your team's own numbers. Phase lengths (63 days in all), recruiter capacity (12 screens a week) and interview hours are fixed defaults in `app.py`, shown in each metric's tooltip.
- **Salary benchmarks use employer-posted base pay only.** Adzuna's estimates are excluded, samples can be small, and equity and bonus aren't included.
- **Live search is a snapshot.** Market size and 7-day counts are Adzuna's own; employers, pay and skills come from the newest ads titled with the exact phrase (up to 100 fetched), with no trend over time.
- **Role skill lists are rules of thumb.** The taxonomy was written from general knowledge of tech roles, not measured from postings; review it before relying on it. Skill overlap describes roles, not individual employees.
- **Market skill shares are a lower bound.** Adzuna returns only a description snippet, so skills listed further down a posting are missed.

## Run it locally

Requires Python 3.10+ (the local DuckDB file needs a recent DuckDB, which doesn't support macOS's built-in Python 3.9).

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy

Create a Streamlit Community Cloud app from this repository with main file `app.py`, and add `BQ_PROJECT` and `GCP_SA_KEY` as secrets (plus `ADZUNA_APP_ID` and `ADZUNA_APP_KEY` for live search) (`GCP_SA_KEY` wrapped in `'''` triple quotes).
