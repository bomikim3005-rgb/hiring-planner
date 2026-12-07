"""Hiring Planner - Streamlit app.

Turns a hiring request (role, headcount, start date, offer) into a plan: the
candidate funnel, recruiter and interviewer load, and a back-planned timeline,
checked against live Bay Area market data, plus internal-mobility options.

Market data comes from the Job Posting Monitor pipeline's dbt models (a separate
project): BigQuery when BQ_PROJECT and GCP_SA_KEY are set, otherwise a local
DuckDB file, JOB_MARKET_DB if set, else ../job-posting-monitor/data/job_market.duckdb.

Run locally:
    pip install -r requirements.txt
    streamlit run app.py
"""
import json
import math
import os
import re
import zlib
from datetime import date, timedelta
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

LOCAL_DB = Path(os.getenv("JOB_MARKET_DB") or Path(__file__).resolve().parent.parent
                / "job-posting-monitor" / "data" / "job_market.duckdb")
BQ_DATASET = "job_market"

# dbt models the planner reads ({name} is replaced per warehouse).
QUERIES = {
    "postings": """
        select job_id, company, posted_salary_mid, first_seen_at, last_seen_at
        from {dim_postings}""",
    "roles": "select job_id, role from {bridge_posting_roles}",
    "skills": "select skill, role, postings_mentioning from {mart_skill_mentions}",
}
TABLES = ["dim_postings", "bridge_posting_roles", "mart_skill_mentions"]

# Role and skill taxonomy for a tech company: ~70 roles, ~280 skills (name + regex),
# and each role's core and nice-to-have skills. Written as rules of thumb, not
# measured; edit the CSVs to match your company. The first 23 skills are the
# pipeline's own (job_market/seeds/skills.csv), so market shares line up.
TAXONOMY_DIR = Path(__file__).resolve().parent / "taxonomy"
WEIGHT = {"core": 1.0, "nice to have": 0.5}


# ---------------------------------------------------------------- helpers

def role_label(role: str) -> str:
    return role.replace("_", " ").capitalize()


def naive_utc(s: pd.Series) -> pd.Series:
    """Timestamps as tz-naive UTC, whichever warehouse they came from."""
    s = pd.to_datetime(s)
    return s.dt.tz_convert(None) if s.dt.tz is not None else s


def ranked_bar(df: pd.DataFrame, value: str, label: str, title: str, fmt: str = ","):
    """Horizontal bar chart sorted by value."""
    if df.empty:
        st.caption("No data yet.")
        return
    chart = alt.Chart(df).mark_bar().encode(
        x=alt.X(f"{value}:Q", title=title, axis=alt.Axis(format=fmt)),
        y=alt.Y(f"{label}:N", sort="-x", title=None),
        tooltip=[alt.Tooltip(f"{label}:N"), alt.Tooltip(f"{value}:Q", format=fmt)],
    )
    st.altair_chart(chart, width="stretch")


# ------------------------------------------------------------ market data

def secret(name: str):
    """An environment variable, or else a top-level Streamlit secret (None if neither)."""
    if os.getenv(name):
        return os.getenv(name)
    try:
        return st.secrets.get(name)
    except Exception:  # no secrets.toml, e.g. when running locally
        return None


def service_account_info(key) -> dict:
    """GCP_SA_KEY as a dict, whether it's a JSON string or a TOML table."""
    return json.loads(key) if isinstance(key, str) else dict(key)


@st.cache_data(ttl=900, show_spinner="Loading market data...")
def load_marts():
    """Return ({name: DataFrame}, source label), or (None, None) if not configured."""
    project, key = secret("BQ_PROJECT"), secret("GCP_SA_KEY")
    if project and key:
        from google.cloud import bigquery
        from google.oauth2 import service_account

        creds = service_account.Credentials.from_service_account_info(
            service_account_info(key))
        client = bigquery.Client(project=project, credentials=creds)
        names = {t: f"`{project}.{BQ_DATASET}.{t}`" for t in TABLES}

        def run(q):
            return client.query(q.format(**names)).to_dataframe(create_bqstorage_client=False)
        source = "BigQuery"
    elif LOCAL_DB.exists():
        import duckdb

        def run(q):
            with duckdb.connect(str(LOCAL_DB), read_only=True) as con:
                return con.sql(q.format(**{t: t for t in TABLES})).df()
        source = "local DuckDB"
    else:
        return None, None
    return {k: run(q) for k, q in QUERIES.items()}, source


TAXONOMY_FILES = ["roles.csv", "skills.csv", "role_skills.csv"]


def load_taxonomy() -> tuple:
    """(roles, skills, profiles), re-read whenever one of the CSVs changes."""
    return _load_taxonomy(tuple((TAXONOMY_DIR / f).stat().st_mtime for f in TAXONOMY_FILES))


@st.cache_data
def _load_taxonomy(mtimes: tuple) -> tuple:
    """(roles, skills, profiles): roles in title-match order, skills with patterns,
    and {role: {skill: importance}}. mtimes only keys the cache."""
    roles = pd.read_csv(TAXONOMY_DIR / "roles.csv")
    skills = pd.read_csv(TAXONOMY_DIR / "skills.csv")
    rs = pd.read_csv(TAXONOMY_DIR / "role_skills.csv")
    profiles = {r: dict(zip(g["skill"], g["importance"])) for r, g in rs.groupby("role", sort=False)}
    return roles, skills, profiles


def prepared_marts():
    """Load the marts with timestamps normalized, or show why not and return None."""
    try:
        data, source = load_marts()
    except Exception as e:  # show the kind of failure, never credentials
        st.error(f"Couldn't load market data ({type(e).__name__}). "
                 "Check the BQ_PROJECT and GCP_SA_KEY secrets.")
        return None
    if data is None:
        missing = [n for n in ("BQ_PROJECT", "GCP_SA_KEY") if not secret(n)]
        st.info(f"Not connected to market data yet: {' and '.join(missing)} not found. "
                "Set both for BigQuery (at the top of the app's secrets, not under a "
                "[section]), or run Job Posting Monitor's ./pipeline/run.sh locally "
                "(or point JOB_MARKET_DB at its DuckDB file).")
        return None
    if data["postings"].empty:
        st.info("The pipeline hasn't collected any postings yet.")
        return None
    data = {k: v.copy() for k, v in data.items()}
    for col in ("first_seen_at", "last_seen_at"):
        data["postings"][col] = naive_utc(data["postings"][col])
    return data, source


# --------------------------------------------------------------- planner

# Starting assumptions. These are rough rules of thumb, not numbers the pipeline
# measures, so every one is editable in the app.
FUNNEL_DEFAULTS = [  # (stage, share of the previous stage that reaches it)
    ("Applicants", None),
    ("Recruiter screens", 0.20),
    ("Hiring-manager interviews", 0.40),
    ("Final loops", 0.40),
    ("Offers", 0.35),
    ("Hired", 0.80),  # offers accepted
]
TIMELINE_DEFAULTS = [  # (phase, days), in order, ending on the start date
    ("Intake + posting", 7),
    ("Sourcing + screening", 21),
    ("Interviews", 14),
    ("Offer + close", 7),
    ("Notice period", 14),
]
HM_INTERVIEW_HOURS = 1
LOOP_HOURS = 4          # interviewer hours per final loop
SCREENS_PER_WEEK = 12   # recruiter screens one recruiter can run in a week


def skill_shares(skills: pd.DataFrame, roles: pd.DataFrame) -> pd.DataFrame:
    """Skill x role table of the share of each role's postings mentioning the skill."""
    totals = roles.groupby("role").size()
    s = skills.assign(share=skills["postings_mentioning"] / skills["role"].map(totals))
    return s.pivot_table(index="skill", columns="role", values="share", fill_value=0.0)


def cosine(a: pd.Series, b: pd.Series) -> float:
    denom = (a.pow(2).sum() * b.pow(2).sum()) ** 0.5
    return float((a * b).sum() / denom) if denom else 0.0


def jd_skills(text: str, patterns: pd.DataFrame) -> list:
    """Skills a job description mentions, matched with the pipeline's own patterns."""
    body = text.lower()
    found = []
    for row in patterns.itertuples():
        try:
            if re.search(row.pattern, body):
                found.append(row.skill)
        except re.error:  # a warehouse regex Python can't compile; skip that skill
            continue
    return found


# Seniority words, dropped so "Senior Data Analyst II" searches as "data analyst".
LEVEL_WORDS = (r"\b(senior|sr|junior|jr|lead|staff|principal|associate|entry[- ]level|"
               r"intern(ship)?|i{1,3}|iv|[1-4])\b\.?")
TITLE_PREFIX = r"^\s*(job title|position|role|title)\s*[:\-]\s*"


def jd_title(jd: str) -> str:
    """The job title from a job description: its first line, if that looks like one."""
    for line in jd.splitlines():
        line = re.sub(TITLE_PREFIX, "", line.strip().strip("#*_ ").strip(), flags=re.I)
        if line:
            return line if len(line) <= 80 else ""
    return ""


def core_title(title: str) -> str:
    """A title without seniority, team or location: what to search the market for."""
    t = re.split(r"\s[-–—|]\s|,|\(|:", title)[0]
    t = re.sub(LEVEL_WORDS, " ", t, flags=re.I)
    return re.sub(r"\s+", " ", t).strip().lower()


def title_profile(title: str, tax_roles: pd.DataFrame):
    """The taxonomy role a job title names (first match in file order), or None."""
    t = title.lower()
    for r in tax_roles.itertuples():
        if re.search(r.title_pattern, t):
            return r.role
    return None


def profile_vector(profile: dict) -> pd.Series:
    return pd.Series({s: WEIGHT.get(i, 0.5) for s, i in profile.items()}, dtype=float)


def best_profile_for(found: list, profiles: dict):
    """The role whose skill list best covers the skills a job description names,
    and every role's fit (0-1)."""
    if not found:
        return None, {}
    jd = pd.Series(1.0, index=found)
    fit = {}
    for r, p in profiles.items():
        v = profile_vector(p)
        idx = jd.index.union(v.index)
        fit[r] = cosine(jd.reindex(idx, fill_value=0), v.reindex(idx, fill_value=0))
    return max(fit, key=fit.get), fit


# ------------------------------------------------------------ live lookup

# Same market as the pipeline's searches.yml: Adzuna US, 80 km around San Francisco.
ADZUNA_URL = "https://api.adzuna.com/v1/api/jobs/us/search/{page}"
LIVE_WHERE, LIVE_DISTANCE_KM, LIVE_PAGES, LIVE_PER_PAGE = "San Francisco", 80, 2, 50
LIVE = "__live__"  # Role option: search Adzuna for the job title instead of tracked data


def live_ok() -> bool:
    return bool(secret("ADZUNA_APP_ID") and secret("ADZUNA_APP_KEY"))


@st.cache_data(ttl=6 * 3600, show_spinner="Searching Adzuna for live postings...")
def live_postings(title: str) -> tuple:
    """Bay Area postings whose title contains `title`, fetched from Adzuna now.

    Returns (postings, open_ads, new_ads): postings is a sample of the newest ads,
    with the columns the planner reads from dim_postings plus `body` (lowercase
    title + snippet); open_ads and new_ads (last 7 days) are Adzuna's own counts
    of ads with the title's words. 3 API calls per title.
    """
    import requests

    params = {
        "app_id": secret("ADZUNA_APP_ID"), "app_key": secret("ADZUNA_APP_KEY"),
        "results_per_page": LIVE_PER_PAGE, "title_only": title, "where": LIVE_WHERE,
        "distance": LIVE_DISTANCE_KM, "sort_by": "date", "content-type": "application/json",
    }

    def get(page, **extra):
        resp = requests.get(ADZUNA_URL.format(page=page), params={**params, **extra}, timeout=30)
        if resp.status_code != 200:  # never show the URL: it carries app_key
            raise RuntimeError(f"Adzuna returned HTTP {resp.status_code}")
        return resp.json()

    jobs, open_ads = [], 0
    for page in range(1, LIVE_PAGES + 1):
        d = get(page)
        open_ads = open_ads or d.get("count", 0)
        jobs += d.get("results", [])
        if len(d.get("results", [])) < LIVE_PER_PAGE:
            break
    new_ads = get(1, results_per_page=1, max_days_old=7).get("count", 0)
    now = pd.Timestamp.now(tz="UTC").tz_convert(None).floor("s")
    rows = []
    for j in {str(j["id"]): j for j in jobs}.values():
        name = re.sub(r"<[^>]+>", "", j.get("title") or "").strip()
        desc = re.sub(r"<[^>]+>", "", j.get("description") or "").strip()
        predicted = str(j.get("salary_is_predicted")) == "1"
        lo, hi = j.get("salary_min"), j.get("salary_max")
        rows.append({
            "job_id": str(j["id"]), "title": name,
            "company": ((j.get("company") or {}).get("display_name") or "").strip() or None,
            "posted_salary_mid": (lo + hi) / 2 if lo and hi and not predicted else None,
            "first_seen_at": pd.to_datetime(j.get("created"), utc=True).tz_convert(None)
                             if j.get("created") else now,
            "last_seen_at": now, "body": f"{name} {desc}".lower(),
        })
    df = pd.DataFrame(rows, columns=["job_id", "title", "company", "posted_salary_mid",
                                     "first_seen_at", "last_seen_at", "body"])
    # title_only matches the words in any order ("product marketing manager");
    # keep the ads titled with the phrase itself.
    titled = df[df["title"].str.contains(rf"\b{re.escape(title)}\b", case=False, regex=True)]
    return titled.reset_index(drop=True), open_ads, new_ads


def funnel_counts(hires: int, rates: list) -> list:
    """Work back from accepted offers to how many people each stage needs."""
    counts = [hires]
    for rate in reversed(rates):  # rates[i] = share moving from stage i to stage i+1
        counts.append(math.ceil(counts[-1] / rate) if rate else 0)
    return counts[::-1]


def back_plan(start: date, phases: list) -> pd.DataFrame:
    """Lay the phases end to end so the last one ends on the start date."""
    rows, end = [], start
    for name, days in reversed(phases):
        rows.append({"phase": name, "start": end - timedelta(days=days), "end": end, "days": days})
        end -= timedelta(days=days)
    return pd.DataFrame(rows[::-1])


LEVEL_TERMS = ["senior", "sr", "staff", "principal", "lead"]
LEVEL_SYNONYMS = {"senior": ["senior", "sr"], "sr": ["senior", "sr"]}
# Skill groups that name concrete tools or tech: the words candidates put on profiles.
SEARCHABLE_GROUPS = {"language", "tool", "BI", "data stack", "cloud", "frontend", "backend",
                     "mobile", "infrastructure", "library", "IT"}


def skill_terms(skill: str) -> list:
    """Search terms for a skill: "ERP (NetSuite, SAP)" -> ERP, NetSuite, SAP."""
    m = re.match(r"^(.*?)\s*\((.*)\)\s*$", skill)
    base, examples = (m.group(1), [x.strip() for x in m.group(2).split(",")]) if m else (skill, [])
    return [b.strip() for b in base.split(" / ")] + examples


def any_of(terms: list) -> str:
    """Boolean OR group, quoting multi-word terms."""
    quoted = list(dict.fromkeys(f'"{t}"' if re.search(r"[^A-Za-z0-9+#]", t) else t for t in terms))
    return quoted[0] if len(quoted) == 1 else "(" + " OR ".join(quoted) + ")"


def boolean_searches(titles: list, must: list, levels: list, exclude: list) -> dict:
    """Search strings for LinkedIn Recruiter / ATS and a Google X-ray of LinkedIn."""
    title_q = any_of(titles) if titles else ""
    must_q = [any_of(skill_terms(s)) for s in must]
    level_q = any_of(levels) if levels else ""
    not_q = f" NOT {any_of(exclude)}" if exclude else ""
    focused = " AND ".join(x for x in [title_q, level_q, *must_q] if x) + not_q
    broad_skills = any_of([t for s in must for t in skill_terms(s)]) if must else ""
    broad = " AND ".join(x for x in [title_q, broad_skills] if x) + not_q
    xray = " ".join(x for x in ["site:linkedin.com/in", title_q,
                                *must_q[:3], '"San Francisco Bay Area"'] if x)
    xray += "".join(f" -{t}" if " " not in t else f' -"{t}"' for t in exclude)
    return {"focused": focused, "broad": broad, "xray": xray}


def section(number: int, title: str, color: str, blurb: str):
    """A numbered page section: space above, a colored rule, and one line on what it shows."""
    st.space("large")
    st.header(f"{number}. {title}", divider=color, anchor=False)
    st.caption(blurb)


def mobility_options(profile: str, sources: list, profiles: dict) -> list:
    """How close each source role's skill list is to the target role's, closest first.

    Overlap is the cosine similarity of the two skill lists (core skills weigh 1,
    nice-to-have 0.5). Skills to build are the target's skills the source lacks,
    core ones first.
    """
    target = profiles.get(profile, {})
    tv = profile_vector(target)
    out = []
    for src in sources:
        have = profiles.get(src, {})
        sv = profile_vector(have)
        idx = tv.index.union(sv.index)
        order = sorted((s for s in target if s not in have), key=lambda s: target[s] != "core")
        out.append({
            "role": src,
            "similarity": cosine(tv.reindex(idx, fill_value=0), sv.reindex(idx, fill_value=0)),
            "build": order,
            "core_gap": [s for s in order if target[s] == "core"],
            "shared": [s for s in target if s in have],
        })
    return sorted(out, key=lambda m: m["similarity"], reverse=True)


def render_planner():
    loaded = prepared_marts()
    if loaded is None:
        return
    data, source = loaded
    postings, roles, skills = data["postings"], data["roles"], data["skills"]
    all_roles = sorted(roles["role"].unique())
    today = date.today()
    shares = skill_shares(skills, roles)
    tax_roles, patterns, profiles = load_taxonomy()
    role_name = dict(zip(tax_roles["role"], tax_roles["name"]))
    role_family = dict(zip(tax_roles["role"], tax_roles["family"]))
    state = st.session_state

    st.caption("Turn a hiring request into a plan: the candidate funnel and timeline it needs, "
               "checked against what the Bay Area market is doing right now, plus which "
               "adjacent roles could fill it through internal mobility.")

    # ================================================= 1. hiring request
    section(1, "Hiring request", "blue",
            "What the recruiter fills in. Everything below is worked out from these.")
    with st.container(border=True):
        jd_col, req_col = st.columns([3, 2], gap="large")

    with jd_col:
        st.markdown("**Job description**")
        upload = st.file_uploader("Upload a job description (.txt or .md)", type=["txt", "md"],
                                  key="plan_jd_file")
        if upload is not None and state.get("plan_jd_loaded") != upload.file_id:
            state["plan_jd"] = upload.getvalue().decode("utf-8", errors="replace")
            state["plan_jd_loaded"] = upload.file_id
        jd = st.text_area("Or paste it here", key="plan_jd", height=200,
                          placeholder="Paste the full job description, title first...")
        found = jd_skills(jd, patterns) if jd.strip() else []
        if jd != state.get("plan_jd_seen"):  # new job description: take its title
            state["plan_jd_seen"] = jd
            if jd_title(jd):
                state["plan_title"] = jd_title(jd)

        c1, c2, c3 = st.columns(3)
        title = c1.text_input("Job title", key="plan_title",
                              help="Read from the job description's first line; edit if needed.")
        core = core_title(title)
        best_fit, _ = best_profile_for(found, profiles)
        if title != state.get("plan_title_seen"):  # new title: pick the role profile for it
            state["plan_title_seen"] = title
            named = title_profile(title, tax_roles) if title.strip() else None
            if named:
                state["plan_profile"], state["plan_profile_why"] = named, (named, "the job title")
            elif best_fit:
                state["plan_profile"] = best_fit
                state["plan_profile_why"] = (best_fit, "the skills in the job description")
        state.setdefault("plan_profile", all_roles[0] if all_roles[0] in role_name
                         else tax_roles["role"].iloc[0])
        profile = c2.selectbox(
            "Role profile", list(tax_roles["role"]), key="plan_profile",
            format_func=lambda r: f"{role_name[r]} · {role_family[r]}",
            help="Which of ~70 tech-company roles this is. Sets the skills the job description "
                 "is checked against and the internal-mobility comparison.")
        why = state.get("plan_profile_why")
        if why and why[0] == profile:
            c2.caption(f":material/auto_awesome: Set from {why[1]}.")

        can_live = bool(core) and live_ok()
        options = all_roles + ([LIVE] if can_live else [])
        skill_fit = {r: sum(float(shares.at[s, r]) for s in found
                            if s in shares.index and r in shares.columns) for r in all_roles}
        if (title, profile) != state.get("plan_market_seen"):  # pick market data for the role
            state["plan_market_seen"] = (title, profile)
            if profile in all_roles:
                pick, reason = profile, "the role profile, which the pipeline tracks"
            elif can_live:
                pick, reason = LIVE, "the job title, which the pipeline doesn't track"
            elif found and max(skill_fit.values()) > 0:
                pick, reason = max(skill_fit, key=skill_fit.get), "the closest tracked role"
            else:
                pick, reason = None, None
            if pick:
                state["plan_role"], state["plan_role_why"] = pick, (pick, reason)
        if state.get("plan_role") not in options:
            state["plan_role"] = all_roles[0]
        role = c3.selectbox(
            "Market data", options, key="plan_role",
            format_func=lambda r: f"Live Adzuna search: “{core}”" if r == LIVE
            else f"{role_label(r)} (tracked)",
            help="Tracked roles use the pipeline's collected postings. A live search looks up "
                 "the job title on Adzuna now, for roles the pipeline doesn't track.")
        auto = state.get("plan_role_why")
        if auto and auto[0] == role:
            c3.caption(f":material/auto_awesome: Set from {auto[1]}.")
        if core and not live_ok() and profile not in all_roles:
            c3.caption("Add ADZUNA_APP_ID and ADZUNA_APP_KEY to the app's secrets to search "
                       "the market for titles the pipeline doesn't track.")

        # market data for the role: tracked postings, or a live search
        if role == LIVE:
            try:
                p, n_open, n_new = live_postings(core)
            except Exception as e:  # show the kind of failure, never the key
                st.error(f"Couldn't search Adzuna ({type(e).__name__}: {e}). Pick a tracked "
                         "role, or check the ADZUNA_APP_ID and ADZUNA_APP_KEY secrets.")
                return
            label = core.capitalize()
            market_note = (f"Live Adzuna search, fetched within the last 6 hours: {n_open:,} "
                           f"Bay Area ads with the words “{core}” in the title; employers, pay "
                           f"and skills come from the {len(p)} newest titled exactly that.")
            if p.empty:
                st.info(f"Adzuna has no Bay Area postings titled “{core}” right now. Try a "
                        "broader job title.", icon=":material/search_off:")
        else:
            p = postings[postings["job_id"].isin(roles.loc[roles["role"] == role, "job_id"])]
            label = role_label(role)
            updated = postings["last_seen_at"].max()
            market_note = f"Tracked postings from the pipeline ({source})."
            n_open = len(p)
            n_new = int((p["first_seen_at"] >= updated - timedelta(days=7)).sum())
        pay = p["posted_salary_mid"].dropna()

    with req_col:
        st.markdown("**The request**")
        hires = st.number_input("Number of hires", 1, 200, 3, key="plan_hires")
        start = st.date_input("Target start date", today + timedelta(days=90), min_value=today,
                              key="plan_start")
        default_offer = int(round(pay.median(), -4)) if len(pay) else 150_000
        offer = st.number_input("Planned base salary (USD)", 0, 1_000_000, default_offer,
                                step=5_000, key=f"plan_offer_{core if role == LIVE else role}",
                                help="Starts at the market median for the role.")
        internal_pct = st.slider("Filled internally", 0, 100, 20, step=5, format="%d%%",
                                 key="plan_internal",
                                 help="Share of the hires you expect to fill through "
                                      "internal mobility rather than external hiring.")

    # ---- the numbers every later section uses
    internal = round(hires * internal_pct / 100)
    external = hires - internal
    defaults = {f"plan_rate_{s}": int(r * 100) for s, r in FUNNEL_DEFAULTS[1:]}
    for k, v in defaults.items():
        state.setdefault(k, v)
    stages = [s for s, _ in FUNNEL_DEFAULTS]
    # Read the sliders' current values first: every row's count depends on the rates below it.
    rates = [state[f"plan_rate_{s}"] / 100 for s in stages[1:]]
    counts = funnel_counts(external, rates)
    funnel = dict(zip(stages, counts))
    phases = TIMELINE_DEFAULTS
    plan = back_plan(start, phases)
    open_by = plan["start"].iloc[0]
    total_days = int(plan["days"].sum())
    sourcing_weeks = dict(phases)["Sourcing + screening"] / 7
    recruiters = (math.ceil(funnel["Recruiter screens"] / (SCREENS_PER_WEEK * sourcing_weeks))
                  if sourcing_weeks and external else 0)
    interviewer_hours = (funnel["Hiring-manager interviews"] * HM_INTERVIEW_HOURS
                         + funnel["Final loops"] * LOOP_HOURS)
    profile_name = role_name[profile]
    pct_rank = (pay < offer).mean() if len(pay) >= 3 else None

    # ================================================= 2. funnel + timeline
    section(2, "Funnel and timeline", "green",
            "How many candidates each stage needs, and when each phase has to happen to hit "
            "the start date.")
    funnel_col, time_col = st.columns([3, 2], gap="large")
    with funnel_col:
        head, reset = st.columns([3, 1], vertical_alignment="bottom")
        head.subheader("Candidate funnel", anchor=False)
        reset.button("Reset rates", icon=":material/restart_alt:", key="plan_rate_reset",
                     width="stretch", on_click=lambda: state.update(defaults))
        with st.container(border=True):
            st.caption("Drag each bar to set the percent of the stage above that reaches it. "
                       "The counts work back from the hires you need. Defaults are rough "
                       "rules of thumb; replace them with your team's own conversion data.")
            for i, (stage, n) in enumerate(zip(stages, counts)):
                if i:  # the conversion from the stage above into this one
                    prev = stages[i - 1]
                    c1, c2, c3 = st.columns([2, 5, 2], vertical_alignment="center")
                    c1.caption(f":material/arrow_downward: {rates[i - 1]:.0%} move on")
                    c2.slider(f"{prev} to {stage.lower()}", 1, 100, format="%d%%",
                              key=f"plan_rate_{stage}", label_visibility="collapsed",
                              help=f"Percent of {prev.lower()} who reach {stage.lower()}.")
                    c3.caption(f"of {counts[i - 1]:,} {prev.lower()}")
                with st.container(border=True):
                    c1, c2 = st.columns([7, 2], vertical_alignment="center")
                    name = "Hired externally" if stage == "Hired" and internal else stage
                    c1.markdown(f"**{name}**")
                    c2.markdown(f"**{n:,}** {'people' if n != 1 else 'person'}")
            overall = math.prod(rates)
            note = (f" The other {internal} of your {hires} hires are filled internally; set "
                    "Filled internally to 0% to plan all of them as external."
                    if internal else "")
            st.caption(f"Overall, **{overall:.2%}** of applicants are hired (about 1 in "
                       f"{1 / overall:,.0f}).{note}")
    with time_col:
        st.subheader("Back-planned timeline", anchor=False)
        with st.container(border=True):
            gantt = alt.Chart(plan.assign(start=pd.to_datetime(plan["start"]),
                                          end=pd.to_datetime(plan["end"]))).mark_bar().encode(
                x=alt.X("start:T", title=None, axis=alt.Axis(format="%b %d")),
                x2="end:T",
                y=alt.Y("phase:N", sort=list(plan["phase"]), title=None),
                color=alt.Color("phase:N", legend=None, sort=list(plan["phase"])),
                tooltip=["phase", alt.Tooltip("start:T", format="%b %d"),
                         alt.Tooltip("end:T", format="%b %d"), "days"],
            )
            today_rule = alt.Chart(pd.DataFrame({"today": [pd.Timestamp(today)]})).mark_rule(
                strokeDash=[4, 4]).encode(
                x="today:T", tooltip=[alt.Tooltip("today:T", format="%b %d")])
            st.altair_chart((gantt + today_rule).properties(height=260), width="stretch",
                            alt="Hiring phases laid out backwards from the target start date")
            st.table(pd.DataFrame({
                "Phase": plan["phase"],
                "Dates": [f"{r.start:%b %d} – {r.end:%b %d}" for r in plan.itertuples()],
                "Days": plan["days"],
            }).set_index("Phase"))
            st.caption(f"{total_days} days from intake to a {start:%b} {start.day} start, using "
                       "standard phase lengths. The dashed line is today.")

    # ================================================= 3. plan at a glance
    section(3, "Plan at a glance", "orange", "The headline numbers to take to the hiring manager.")
    with st.container(border=True):
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("External hires / internal moves", f"{external} / {internal}")
        m2.metric("Applicants needed", f"{funnel['Applicants']:,}")
        m3.metric("Open the req by", f"{open_by:%b} {open_by.day}",
                  delta=f"{(open_by - today).days} days from today", delta_color="off",
                  help="Works back from the start date; see the timeline above.")
        m4.metric("Recruiters needed", recruiters,
                  help=f"Recruiter screens ÷ ({SCREENS_PER_WEEK} a week per recruiter × "
                       f"{sourcing_weeks:.1f} weeks of sourcing).")
        m5.metric("Interviewer hours", f"{interviewer_hours:,}",
                  help=f"{HM_INTERVIEW_HOURS} h per hiring-manager interview + "
                       f"{LOOP_HOURS} h per final loop.")
    if open_by < today:
        earliest = today + timedelta(days=total_days)
        st.warning(f"Behind schedule: a {start:%b} {start.day} start needed the req open "
                   f"{(today - open_by).days} days ago. Opening today, the earliest "
                   f"realistic start is **{earliest:%b} {earliest.day}, {earliest.year}**, "
                   f"assuming the usual {total_days}-day process.")

    # ================================================= 4. market data
    section(4, "Market data", "violet",
            f"What the Bay Area market looks like for {label} roles. {market_note}")
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Competition for this talent", anchor=False)
        a, b, c = st.columns(3)
        a.metric("Open ads" if role == LIVE else "Open postings tracked", f"{n_open:,}")
        b.metric("New in last 7 days", f"{n_new:,}")
        companies = p["company"].dropna()
        top5 = companies.value_counts().head(5).sum() / len(companies) if len(companies) else 0
        c.metric("Employers hiring", f"{companies.nunique():,}",
                 help=f"Among the {len(p)} newest ads titled “{core}”. " * (role == LIVE)
                      + f"The 5 busiest employers hold {top5:.0%} of these postings.")
        top = (companies.value_counts().head(8)
               .rename_axis("company").reset_index(name="postings"))
        ranked_bar(top, "postings", "company", f"{label} postings")
        st.caption("The employers you're most likely competing with for candidates, and "
                   "where experienced candidates may be coming from.")
    with right:
        st.subheader("Pay positioning", anchor=False)
        if pct_rank is None:
            st.caption("Too few employer-posted salaries for this role yet.")
        else:
            q25, q50 = pay.quantile([0.25, 0.5])
            a, b, c = st.columns(3)
            a.metric("Market 25th pct", f"${q25:,.0f}")
            b.metric("Market median", f"${q50:,.0f}")
            c.metric("Your offer ranks", f"{pct_rank:.0%}",
                     help="Share of employer-posted salary midpoints below your offer.")
            hist = alt.Chart(pd.DataFrame({"salary": pay})).mark_bar(opacity=0.7).encode(
                x=alt.X("salary:Q", bin=alt.Bin(maxbins=12), title="Posted salary midpoint",
                        axis=alt.Axis(format="$,.0f")),
                y=alt.Y("count():Q", title="Postings"),
            )
            rule = alt.Chart(pd.DataFrame({"offer": [offer]})).mark_rule(
                color="#d62728", strokeWidth=2).encode(
                x="offer:Q", tooltip=[alt.Tooltip("offer:Q", title="Your offer", format="$,.0f")])
            st.altair_chart(hist + rule, width="stretch")
            if pct_rank < 0.25:
                st.warning("Your offer is in the bottom quarter of posted pay. Expect fewer "
                           "applicants and a lower offer-accept rate than assumed.")
            elif pct_rank < 0.5:
                st.info("Your offer is below the market median. Strong close plans "
                        "(mission, growth, flexibility) will matter.")
            else:
                st.success("Your offer is at or above the market median.")
            st.caption(f"Based on {len(pay)} employer-posted ranges (Adzuna estimates excluded). "
                       "Base salary only; equity and bonus aren't in the data.")

    # ================================================= 5. sourcing tips
    section(5, "Sourcing tips", "yellow",
            "Keywords from the job description's requirements, ready to filter candidates in "
            "LinkedIn Recruiter, your ATS or a Google search.")
    prof = profiles.get(profile, {})
    group_of = dict(zip(patterns["skill"], patterns["skill_group"]))

    def searchable(skill):  # a tool or technology, or a skill named with examples
        return group_of.get(skill) in SEARCHABLE_GROUPS or "(" in skill

    pool = found if found else list(prof)
    skill_pool = sorted(pool, key=lambda s: (not searchable(s), prof.get(s) != "core"))
    picked = skill_pool[:3]
    if found:
        st.caption(f"From the {len(found)} requirements found in the job description. Concrete "
                   "tools and technologies come first, because those are the words candidates "
                   "put on their profiles.")
    else:
        st.caption(f"No job description yet, so these come from the typical "
                   f"{profile_name.lower()} skill list. Paste one in section 1 for keywords from "
                   "your actual requirements.")
    titles_pool = list(dict.fromkeys(
        ([core] if core else []) + [t.strip() for t in str(
            tax_roles.set_index("role").at[profile, "search_titles"]).split(";")]))
    title_levels = [w for w in LEVEL_TERMS if re.search(rf"\b{w}\b", title, flags=re.I)]
    levels_default = list(dict.fromkeys(
        x for w in title_levels for x in LEVEL_SYNONYMS.get(w, [w])))
    sig = zlib.crc32("|".join([profile, title, *skill_pool]).encode())

    kw_col, out_col = st.columns([2, 3], gap="large")
    with kw_col, st.container(border=True):
        sel_titles = st.pills("Job titles", titles_pool, selection_mode="multi",
                              default=titles_pool, key=f"plan_src_titles_{sig}",
                              help="Titles candidates use for this role. Any of them matches.")
        sel_skills = st.pills("Skills to filter on", skill_pool, selection_mode="multi",
                              default=picked, key=f"plan_src_skills_{sig}",
                              help="Each one you select is required in the focused search; the "
                                   "broader search needs any one of them.")
        sel_levels = st.pills("Seniority", LEVEL_TERMS, selection_mode="multi",
                              default=levels_default, key=f"plan_src_levels_{sig}",
                              help="Adds a seniority filter. Set from the job title.")
        is_intern = bool(re.search(r"intern|new grad|graduate", title, flags=re.I))
        exclude = ([] if is_intern else ["intern", "internship"]) + \
                  ([] if role_family[profile] == "People" else ["recruiter", "talent acquisition"])
        sel_exclude = st.pills("Exclude", exclude, selection_mode="multi", default=exclude,
                               key=f"plan_src_exclude_{sig}",
                               help="Drops profiles that mention these, like recruiters who "
                                    "list the roles they hire for.")
    searches = boolean_searches(sel_titles, sel_skills, sel_levels, sel_exclude)
    with out_col:
        st.markdown("**Focused search** · LinkedIn Recruiter or your ATS")
        st.code(searches["focused"], language=None, wrap_lines=True)
        st.markdown("**Broader search** · any one of the skills, for a bigger pool")
        st.code(searches["broad"], language=None, wrap_lines=True)
        st.markdown("**Google X-ray** · public LinkedIn profiles in the Bay Area")
        st.code(searches["xray"], language=None, wrap_lines=True)
        tips = []
        if len(sel_skills) > 4:
            tips.append(f"{len(sel_skills)} required skills will shrink results fast. Filter on "
                        "the 2–4 that matter most and screen for the rest.")
        soft = [s for s in sel_skills if not searchable(s)]
        if soft:
            tips.append(f"{', '.join(soft)} {'is' if len(soft) == 1 else 'are'} hard to find by "
                        "keyword: few profiles use those words. Screen for "
                        f"{'it' if len(soft) == 1 else 'them'} on calls instead.")
        top_cos = p["company"].dropna().value_counts().head(5).index.tolist()
        if top_cos:
            tips.append("Employers hiring the most for this role right now: "
                        f"{', '.join(top_cos)}. Use them as a current or past company filter.")
        if internal:
            tips.append(f"{internal} of the {hires} hires are planned as internal moves; see "
                        "section 6 for which teams to look at.")
        for t in tips:
            st.markdown(f"- {t}")

    # ================================================= 6. internal mobility
    section(6, "Internal mobility", "red",
            f"Which roles in your company could grow into {profile_name.lower()}, and the "
            "skills they'd need to build.")
    ranked = mobility_options(profile, [r for r in tax_roles["role"] if r != profile], profiles)
    sources = st.multiselect(
        "Internal roles to compare", [m["role"] for m in ranked],
        default=[m["role"] for m in ranked[:4]], key=f"plan_mob_{profile}",
        format_func=lambda r: f"{role_name[r]} · {role_family[r]}",
        help="Starts with the four closest roles by skill overlap. Add the roles your company "
             "actually has.")
    mobility = [m for m in ranked if m["role"] in sources]
    if not mobility:
        st.caption("Pick at least one internal role to compare.")
    for i in range(0, len(mobility), 4):
        for col, m in zip(st.columns(4), mobility[i:i + 4]):
            with col, st.container(border=True, height="stretch"):
                st.metric(f"From {role_name[m['role']]}", f"{m['similarity']:.0%} skill overlap")
                nice_gap = [s for s in m["build"] if s not in m["core_gap"]]
                st.markdown("**Core skills to build:** " + (", ".join(m["core_gap"]) or "none"))
                if nice_gap:
                    st.markdown("**Also useful:** " + ", ".join(nice_gap))
                st.markdown("**Already shared:** " + (", ".join(m["shared"]) or "none"))
    if internal and mobility:
        top_src = mobility[0]
        st.info(f"For the {internal} internal move{'s' if internal > 1 else ''}, start with "
                f"**{role_name[top_src['role']]}** employees, the closest skill match. A "
                "development plan could focus on "
                f"{', '.join(top_src['core_gap'][:3] or top_src['build'][:3]) or 'role-specific domain knowledge'}.")
    st.caption("Overlap compares the two roles' skill lists in taxonomy/role_skills.csv (cosine "
               "similarity; core skills count double). The lists are rules of thumb for a "
               "typical tech company, not measured, and describe roles, not individual "
               "employees.")

    # ---- export
    lines = [
        f"# Hiring plan: {hires} × {title.strip() or profile_name}",
        f"Role profile: {profile_name} ({role_family[profile]})",
        f"Target start: {start:%b} {start.day}, {start.year} · planned base ${offer:,.0f}",
        "",
        f"- External hires: {external} · internal moves: {internal}",
        f"- Open the req by {open_by:%b} {open_by.day}, {open_by.year} ({total_days} days to start)",
        f"- Recruiters needed: {recruiters} · interviewer hours: {interviewer_hours:,}",
        "",
        "## Funnel",
        *[f"- {s}: {n:,}" + (f" ({r:.0%} of the stage before)" if r else "")
          for s, n, r in zip(stages, counts, [None, *rates])],
        "",
        "## Timeline",
        *[f"- {r.phase}: {r.start:%b %d} – {r.end:%b %d} ({r.days} days)"
          for r in plan.itertuples()],
        "",
        "## Market",
        f"- {market_note}",
        (f"- {n_open:,} postings, {n_new:,} new in the last 7 days, "
         f"{p['company'].nunique():,} employers"),
    ]
    if found:
        lines.append(f"- Job description asks for: {', '.join(found)}")
    if pct_rank is not None:
        lines.append(f"- Offer is above {pct_rank:.0%} of {len(pay)} employer-posted salaries")
    lines += ["", "## Sourcing", f"- Focused search: `{searches['focused']}`",
              f"- Broader search: `{searches['broad']}`"]
    if mobility:
        lines += ["", "## Internal mobility"]
    for m in mobility:
        lines.append(f"- From {role_name[m['role']]}: {m['similarity']:.0%} skill overlap; "
                     f"build {', '.join(m['core_gap'] or m['build']) or 'n/a'}")
    lines += ["", "_Market data: Adzuna postings, San Francisco + 80 km._"]
    slug = re.sub(r"[^a-z0-9]+", "_", (core if role == LIVE else role)).strip("_") or "role"
    st.space("medium")
    st.download_button("Download plan (Markdown)", "\n".join(lines), f"hiring_plan_{slug}.md",
                       "text/markdown", key="plan_md", icon=":material/download:")


# ------------------------------------------------------------------- page

st.set_page_config(page_title="Hiring Planner", layout="wide")
st.title("Hiring Planner")
render_planner()
