from __future__ import annotations

import io
import os
import zipfile
from typing import Optional

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from src.ingestion.parsers import (
    BUSINESS_GOAL_COLUMNS,
    DEV_PLAN_COLUMNS,
    SURVEY_COLUMNS,
    TALENT_REVIEW_COLUMNS,
    detect_columns,
    merge_employee_data,
    parse_business_goals,
    parse_competency_doc,
    parse_dev_plans,
    parse_survey,
    parse_talent_review,
)
from src.outputs.csv_writer import export_all_as_zip, export_skill_gaps, export_skills_by_role, export_lateral_moves, export_org_health, export_role_summaries
from src.outputs.excel_writer import write_skills_report
from src.outputs.json_exporter import export_copilot_json
from src.processing.analyzer import SkillAnalyzer

# ── Page config ────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Skills Intelligence Engine",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Session state defaults ─────────────────────────────────────────────────────

DEFAULTS = {
    "page": "upload",
    "talent_df": None,
    "talent_map": None,
    "survey_df": None,
    "survey_map": None,
    "dev_df": None,
    "dev_map": None,
    "goals_df": None,
    "goals_map": None,
    "competency_text": "",
    "api_key": os.getenv("ANTHROPIC_API_KEY", ""),
    "rating_max": 5,
    "high_threshold": 4.0,
    "avg_threshold": 2.5,
    "top_n": 6,
    "model": "claude-sonnet-4-6",
    "anonymize": True,
    "analysis_result": None,
    "analysis_errors": [],
}

for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ── Sidebar ────────────────────────────────────────────────────────────────────

def _sidebar() -> None:
    with st.sidebar:
        st.title("🧠 Skills Intelligence")
        st.caption("Powered by Claude AI")
        st.divider()

        pages = {
            "upload": "📁 Upload Data",
            "configure": "⚙️ Configure",
            "analyze": "🔬 Analyze",
            "results": "📊 Results",
        }

        has_talent = st.session_state.talent_df is not None
        has_survey = st.session_state.survey_df is not None
        has_api = bool(st.session_state.api_key)
        has_results = st.session_state.analysis_result is not None

        status = {
            "upload": "✅" if (has_talent and has_survey) else "🔴",
            "configure": "✅" if has_api else "🔴",
            "analyze": "✅" if has_results else ("🟡" if (has_talent and has_survey and has_api) else "⬜"),
            "results": "✅" if has_results else "⬜",
        }

        for page_key, label in pages.items():
            disabled = page_key == "results" and not has_results
            if st.button(
                f"{status[page_key]} {label}",
                key=f"nav_{page_key}",
                use_container_width=True,
                disabled=disabled,
                type="primary" if st.session_state.page == page_key else "secondary",
            ):
                st.session_state.page = page_key
                st.rerun()

        st.divider()
        st.caption("Required: Talent Review + Survey CSV\nOptional: Dev Plans, Business Goals, Competency Docs")


# ── Column mapper component ────────────────────────────────────────────────────

def _column_mapper(
    df: pd.DataFrame,
    canonical: dict[str, list[str]],
    key_prefix: str,
    required_fields: list[str],
) -> dict[str, Optional[str]]:
    """Render a selectbox per canonical field. Returns mapping dict."""
    auto = detect_columns(df, canonical)
    col_options = ["(not in this file)"] + list(df.columns)

    result: dict[str, Optional[str]] = {}
    cols = st.columns(3)
    fields = [f for f in canonical if f not in ("skill", "behavior", "outcome")]  # skip long-format synonyms

    for i, field in enumerate(fields):
        label = field.replace("_", " ").title()
        is_required = field in required_fields
        default_idx = col_options.index(auto[field]) if auto.get(field) in col_options else 0
        with cols[i % 3]:
            chosen = st.selectbox(
                f"{'*' if is_required else ''}{label}",
                options=col_options,
                index=default_idx,
                key=f"{key_prefix}_{field}",
            )
        result[field] = chosen if chosen != "(not in this file)" else None

    return result


# ── Pages ──────────────────────────────────────────────────────────────────────

def page_upload() -> None:
    st.header("📁 Upload Data")
    st.write("Upload your HR data files. Talent Review and Survey are required.")

    # ── Talent Review ──────────────────────────────────────────────────────────
    with st.expander("📋 Talent Review (Required)", expanded=st.session_state.talent_df is None):
        st.caption("CSV with columns for employee name/ID, role, performance rating, potential rating, flight risk, impact of loss, and criticality.")

        col1, col2 = st.columns([2, 1])
        with col1:
            talent_file = st.file_uploader(
                "Upload Talent Review CSV",
                type=["csv"],
                key="talent_upload",
                help="Required. One row per employee.",
            )
        with col2:
            if st.button("Load sample data", key="load_talent_sample"):
                try:
                    st.session_state.talent_df = pd.read_csv("sample_data/talent_review_sample.csv")
                    st.session_state.talent_map = detect_columns(st.session_state.talent_df, TALENT_REVIEW_COLUMNS)
                    st.success("Sample talent review loaded.")
                except FileNotFoundError:
                    st.error("Sample file not found.")

        if talent_file:
            st.session_state.talent_df = pd.read_csv(talent_file)

        if st.session_state.talent_df is not None:
            df = st.session_state.talent_df
            st.success(f"✅ {len(df)} rows loaded.")
            st.dataframe(df.head(3), use_container_width=True)
            st.write("**Map your columns:**")
            st.session_state.talent_map = _column_mapper(
                df,
                TALENT_REVIEW_COLUMNS,
                "tr",
                ["name", "role", "performance_rating"],
            )

    # ── Survey ─────────────────────────────────────────────────────────────────
    with st.expander("📝 Skill Survey (Required)", expanded=st.session_state.survey_df is None):
        st.caption(
            "CSV with survey responses. Supports **wide format** (skill_1/behavior_1/outcome_1 … skill_5/…) "
            "or **long format** (one row per skill entry with columns: skill, behavior, outcome)."
        )
        col1, col2 = st.columns([2, 1])
        with col1:
            survey_file = st.file_uploader("Upload Survey CSV", type=["csv"], key="survey_upload")
        with col2:
            if st.button("Load sample data", key="load_survey_sample"):
                try:
                    st.session_state.survey_df = pd.read_csv("sample_data/survey_sample.csv")
                    st.session_state.survey_map = detect_columns(st.session_state.survey_df, SURVEY_COLUMNS)
                    st.success("Sample survey loaded.")
                except FileNotFoundError:
                    st.error("Sample file not found.")

        if survey_file:
            st.session_state.survey_df = pd.read_csv(survey_file)

        if st.session_state.survey_df is not None:
            df = st.session_state.survey_df
            st.success(f"✅ {len(df)} rows loaded.")
            st.dataframe(df.head(3), use_container_width=True)
            st.write("**Map your columns:**")
            st.session_state.survey_map = _column_mapper(
                df,
                SURVEY_COLUMNS,
                "sv",
                ["name", "role"],
            )

    # ── Development Plans ──────────────────────────────────────────────────────
    with st.expander("🎯 Development Plans (Optional)"):
        st.caption("CSV with individual development goals.")
        col1, col2 = st.columns([2, 1])
        with col1:
            dev_file = st.file_uploader("Upload Development Plans CSV", type=["csv"], key="dev_upload")
        with col2:
            if st.button("Load sample data", key="load_dev_sample"):
                try:
                    st.session_state.dev_df = pd.read_csv("sample_data/dev_plans_sample.csv")
                    st.session_state.dev_map = detect_columns(st.session_state.dev_df, DEV_PLAN_COLUMNS)
                    st.success("Sample dev plans loaded.")
                except FileNotFoundError:
                    st.error("Sample file not found.")

        if dev_file:
            st.session_state.dev_df = pd.read_csv(dev_file)

        if st.session_state.dev_df is not None:
            df = st.session_state.dev_df
            st.success(f"✅ {len(df)} rows loaded.")
            st.dataframe(df.head(3), use_container_width=True)
            st.write("**Map your columns:**")
            st.session_state.dev_map = _column_mapper(
                df, DEV_PLAN_COLUMNS, "dp", ["name", "role"]
            )

    # ── Business Goals ─────────────────────────────────────────────────────────
    with st.expander("🏆 Business Goals (Optional)"):
        st.caption("CSV with annual business goals per employee.")
        col1, col2 = st.columns([2, 1])
        with col1:
            goals_file = st.file_uploader("Upload Business Goals CSV", type=["csv"], key="goals_upload")
        with col2:
            if st.button("Load sample data", key="load_goals_sample"):
                try:
                    st.session_state.goals_df = pd.read_csv("sample_data/business_goals_sample.csv")
                    st.session_state.goals_map = detect_columns(st.session_state.goals_df, BUSINESS_GOAL_COLUMNS)
                    st.success("Sample business goals loaded.")
                except FileNotFoundError:
                    st.error("Sample file not found.")

        if goals_file:
            st.session_state.goals_df = pd.read_csv(goals_file)

        if st.session_state.goals_df is not None:
            df = st.session_state.goals_df
            st.success(f"✅ {len(df)} rows loaded.")
            st.dataframe(df.head(3), use_container_width=True)
            st.write("**Map your columns:**")
            st.session_state.goals_map = _column_mapper(
                df, BUSINESS_GOAL_COLUMNS, "bg", ["name", "role"]
            )

    # ── Competency Frameworks ──────────────────────────────────────────────────
    with st.expander("📚 Competency Frameworks (Optional)"):
        st.caption("Upload Word (.docx), PDF, or text files describing your competency frameworks, people leader behaviors, or role-specific standards.")
        comp_files = st.file_uploader(
            "Upload competency documents",
            type=["docx", "pdf", "txt"],
            accept_multiple_files=True,
            key="comp_upload",
        )
        if comp_files:
            texts = []
            for f in comp_files:
                text = parse_competency_doc(f.read(), f.name)
                texts.append(f"=== {f.name} ===\n{text}")
                st.write(f"✅ {f.name} — {len(text):,} characters extracted")
            st.session_state.competency_text = "\n\n".join(texts)

    # ── Continue button ────────────────────────────────────────────────────────
    st.divider()
    ready = st.session_state.talent_df is not None and st.session_state.survey_df is not None
    if st.button("Validate & Continue →", type="primary", disabled=not ready):
        st.session_state.page = "configure"
        st.rerun()
    if not ready:
        st.caption("Upload Talent Review and Survey CSV files to continue.")


def page_configure() -> None:
    st.header("⚙️ Configure")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("API Configuration")
        api_key = st.text_input(
            "Anthropic API Key",
            value=st.session_state.api_key,
            type="password",
            help="Your key from console.anthropic.com. Set ANTHROPIC_API_KEY in .env to skip this.",
        )
        st.session_state.api_key = api_key
        if api_key and api_key.startswith("sk-ant-"):
            st.success("✅ API key looks valid")
        elif api_key:
            st.warning("Key doesn't match expected format (sk-ant-…) — verify before running")

        st.divider()
        st.subheader("Model")
        model_choice = st.selectbox(
            "Claude model",
            options=[
                "claude-sonnet-4-6 (Recommended — balanced speed and quality)",
                "claude-haiku-4-5-20251001 (Fastest — lower cost)",
            ],
        )
        st.session_state.model = "claude-sonnet-4-6" if "sonnet" in model_choice else "claude-haiku-4-5-20251001"

        st.divider()
        st.subheader("Privacy")
        st.session_state.anonymize = st.checkbox(
            "Anonymize employee names before sending to Claude API",
            value=st.session_state.anonymize,
            help="Replaces names with Employee_1, Employee_2, etc. Strongly recommended.",
        )
        if st.session_state.anonymize:
            st.success("✅ Names will be anonymized. Role, performance level, and behavioral data will be sent.")
        else:
            st.warning("⚠️ Employee names will be included in API calls. Ensure this complies with your data governance policy.")

    with col2:
        st.subheader("Performance Rating Configuration")
        st.caption("Configure how to classify High, Average, and Low performers based on your rating scale.")

        rating_max = st.number_input(
            "Rating scale maximum",
            min_value=2,
            max_value=20,
            value=st.session_state.rating_max,
            step=1,
        )
        st.session_state.rating_max = rating_max

        high_threshold = st.slider(
            "High performer threshold (rating ≥)",
            min_value=float(rating_max) * 0.4,
            max_value=float(rating_max),
            value=min(st.session_state.high_threshold, float(rating_max)),
            step=0.5,
        )
        st.session_state.high_threshold = high_threshold

        avg_threshold = st.slider(
            "Average performer threshold (rating ≥)",
            min_value=1.0,
            max_value=high_threshold,
            value=min(st.session_state.avg_threshold, high_threshold),
            step=0.5,
        )
        st.session_state.avg_threshold = avg_threshold

        # Preview performance distribution
        if st.session_state.talent_df is not None and st.session_state.talent_map:
            perf_col = st.session_state.talent_map.get("performance_rating")
            if perf_col and perf_col in st.session_state.talent_df.columns:
                ratings = pd.to_numeric(
                    st.session_state.talent_df[perf_col], errors="coerce"
                ).dropna()
                if not ratings.empty:
                    high = (ratings >= high_threshold).sum()
                    avg = ((ratings >= avg_threshold) & (ratings < high_threshold)).sum()
                    low = (ratings < avg_threshold).sum()
                    total = len(ratings)
                    st.write("**Estimated distribution with current thresholds:**")
                    c1, c2, c3 = st.columns(3)
                    c1.metric("High Performers", f"{high} ({100*high//total}%)")
                    c2.metric("Average Performers", f"{avg} ({100*avg//total}%)")
                    c3.metric("Low Performers", f"{low} ({100*low//total}%)")

        st.divider()
        st.subheader("Analysis Settings")
        st.session_state.top_n = st.slider(
            "Critical skills per role",
            min_value=3,
            max_value=10,
            value=st.session_state.top_n,
            help="How many top skills to identify for each role. 6 is the default.",
        )

        # Cost estimate
        if st.session_state.talent_df is not None:
            n_employees = len(st.session_state.talent_df)
            n_roles = st.session_state.talent_df.get(
                st.session_state.talent_map.get("role", "role"), pd.Series()
            ).nunique() if st.session_state.talent_map else 1
            est_tokens = n_employees * 300 + n_roles * 500
            model_cost = 3.0 if "sonnet" in st.session_state.model else 0.25
            est_cost = (est_tokens / 1_000_000) * model_cost * 3  # input + output rough factor
            st.info(f"💰 Estimated API cost: ~${est_cost:.2f} for {n_employees} employees across ~{n_roles} roles")

    st.divider()
    if st.button("Save & Continue →", type="primary", disabled=not st.session_state.api_key):
        st.session_state.page = "analyze"
        st.rerun()


def page_analyze() -> None:
    st.header("🔬 Analyze")

    # Build dataset preview
    if st.session_state.talent_df is not None and st.session_state.talent_map:
        df = st.session_state.talent_df
        role_col = st.session_state.talent_map.get("role")
        n_roles = df[role_col].nunique() if role_col and role_col in df.columns else "?"
        n_employees = len(df)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Employees", n_employees)
        col2.metric("Roles", n_roles)
        col3.metric("Survey responses", len(st.session_state.survey_df) if st.session_state.survey_df is not None else 0)
        col4.metric("Skills per role", st.session_state.top_n)

    # Data quality warnings
    warnings = _check_data_quality()
    if warnings:
        st.subheader("⚠️ Data Quality Notices")
        for w in warnings:
            st.warning(w)

    st.divider()

    if st.session_state.analysis_result:
        st.success("✅ Analysis complete. Go to **📊 Results** to view and download outputs.")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("View Results →", type="primary"):
                st.session_state.page = "results"
                st.rerun()
        with col2:
            if st.button("Re-run Analysis", type="secondary"):
                st.session_state.analysis_result = None
                st.rerun()
        return

    if st.button("🔬 Run Analysis", type="primary", use_container_width=True):
        _run_analysis()


def _check_data_quality() -> list[str]:
    warnings = []
    if st.session_state.talent_df is None or st.session_state.talent_map is None:
        return warnings

    df = st.session_state.talent_df
    role_col = st.session_state.talent_map.get("role")
    perf_col = st.session_state.talent_map.get("performance_rating")

    if role_col and role_col in df.columns:
        role_counts = df[role_col].value_counts()
        small_roles = role_counts[role_counts < 5]
        if not small_roles.empty:
            warnings.append(
                f"Roles with fewer than 5 employees (results less reliable): {', '.join(small_roles.index[:5])}"
            )

    if perf_col and perf_col in df.columns:
        rated = pd.to_numeric(df[perf_col], errors="coerce").dropna()
        if rated.std() < 0.3 and len(rated) > 5:
            warnings.append(
                "Performance ratings have very low variance — high vs. average performer analysis may be limited."
            )

    if st.session_state.survey_df is not None and st.session_state.talent_df is not None:
        survey_n = len(st.session_state.survey_df)
        talent_n = len(st.session_state.talent_df)
        coverage = survey_n / talent_n if talent_n > 0 else 0
        if coverage < 0.6:
            warnings.append(
                f"Survey covers ~{int(coverage*100)}% of employees in talent review. "
                "Results will be more reliable with higher coverage."
            )

    return warnings


def _run_analysis() -> None:
    progress_bar = st.progress(0.0)
    status_text = st.empty()

    def update_progress(msg: str, pct: float) -> None:
        progress_bar.progress(min(pct, 1.0))
        status_text.write(f"⏳ {msg}")

    try:
        update_progress("Parsing and normalizing talent data...", 0.02)

        talent_records = parse_talent_review(
            st.session_state.talent_df,
            st.session_state.talent_map or {},
        )

        survey_records = parse_survey(
            st.session_state.survey_df,
            st.session_state.survey_map or {},
        ) if st.session_state.survey_df is not None else {}

        dev_records = parse_dev_plans(
            st.session_state.dev_df,
            st.session_state.dev_map or {},
        ) if st.session_state.dev_df is not None else {}

        goal_records = parse_business_goals(
            st.session_state.goals_df,
            st.session_state.goals_map or {},
        ) if st.session_state.goals_df is not None else {}

        update_progress("Merging data sources...", 0.04)

        dataset = merge_employee_data(
            talent_records,
            survey_records,
            dev_records,
            goal_records,
            high_threshold=st.session_state.high_threshold,
            avg_threshold=st.session_state.avg_threshold,
        )
        dataset.competency_text = st.session_state.competency_text

        update_progress("Starting role analysis...", 0.05)

        analyzer = SkillAnalyzer(
            api_key=st.session_state.api_key,
            model=st.session_state.model,
        )

        result = analyzer.analyze(
            dataset,
            top_n_skills=st.session_state.top_n,
            progress_callback=update_progress,
        )

        st.session_state.analysis_result = result
        update_progress("Analysis complete!", 1.0)
        status_text.success("✅ Analysis complete!")

        if result.metadata.get("errors"):
            st.warning("Some roles had errors and were skipped: " + "; ".join(result.metadata["errors"]))

        st.balloons()

        if st.button("View Results →", type="primary"):
            st.session_state.page = "results"
            st.rerun()

    except Exception as e:
        status_text.error(f"Analysis failed: {e}")
        st.exception(e)


def page_results() -> None:
    result = st.session_state.analysis_result
    if result is None:
        st.warning("No results yet. Run the analysis first.")
        return

    st.header("📊 Results")

    meta = result.metadata
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Employees analyzed", meta.get("total_employees"))
    c2.metric("Roles analyzed", meta.get("total_roles"))
    c3.metric("High performers", meta.get("high_performers"))
    c4.metric("Analysis date", meta.get("analysis_date", "")[:10])

    tabs = st.tabs(["📋 Skills by Role", "📉 Skill Gaps", "↔️ Lateral Moves", "🏢 Org Health", "⬇️ Downloads"])

    # ── Tab 1: Skills by Role ──────────────────────────────────────────────────
    with tabs[0]:
        roles = [p.get("role", "") for p in result.role_profiles]
        selected_role = st.selectbox("Select a role", options=roles, key="role_selector")

        profile = next((p for p in result.role_profiles if p.get("role") == selected_role), None)
        if not profile:
            st.info("No data for this role.")
        else:
            skills = profile.get("skills", [])
            st.caption(f"{profile.get('employee_count', '?')} employees analyzed")

            for skill in skills:
                with st.container():
                    gap = float(skill.get("skill_gap_score") or 0)
                    if gap >= 7:
                        badge = "🔴"
                    elif gap >= 5:
                        badge = "🟡"
                    else:
                        badge = "🟢"

                    col1, col2 = st.columns([3, 1])
                    with col1:
                        st.subheader(f"{skill.get('rank')}. {skill.get('skill_name')} {badge}")
                        st.write(f"**Definition:** {skill.get('definition', '')}")
                        indicators = skill.get("behavioral_indicators", [])
                        if indicators:
                            st.write("**What this looks like day-to-day:**")
                            for ind in indicators:
                                st.write(f"• {ind}")
                        st.write(f"**Why it drives success:** {skill.get('impact_statement', '')}")
                    with col2:
                        st.metric("Gap Score", f"{gap:.1f}/10")
                        hp = int(skill.get("high_performer_prevalence", 0) * 100)
                        ap = int(skill.get("average_performer_prevalence", 0) * 100)
                        st.write(f"High performers: **{hp}%**")
                        st.write(f"Avg performers: **{ap}%**")
                        st.write(f"Evidence points: {skill.get('evidence_count', '?')}")
                    st.divider()

    # ── Tab 2: Skill Gaps ──────────────────────────────────────────────────────
    with tabs[1]:
        st.subheader("Skills ranked by gap between high and average performers")
        st.caption("🔴 Critical gap (7+) · 🟡 High gap (5–7) · 🟢 Moderate gap (<5)")

        all_skills = []
        for p in result.role_profiles:
            for s in p.get("skills", []):
                all_skills.append({
                    "Role": p.get("role", ""),
                    "Skill": s.get("skill_name", ""),
                    "Gap Score": round(float(s.get("skill_gap_score") or 0), 1),
                    "High Performer %": f"{int(s.get('high_performer_prevalence', 0)*100)}%",
                    "Avg Performer %": f"{int(s.get('average_performer_prevalence', 0)*100)}%",
                    "Definition": s.get("definition", ""),
                })

        if all_skills:
            gap_df = pd.DataFrame(all_skills).sort_values("Gap Score", ascending=False)
            filter_roles = st.multiselect("Filter by role", options=roles, default=[], key="gap_filter")
            if filter_roles:
                gap_df = gap_df[gap_df["Role"].isin(filter_roles)]
            st.dataframe(gap_df.drop(columns=["Definition"]), use_container_width=True, height=400)

            if not gap_df.empty:
                top3 = gap_df.head(3)
                st.subheader("Top 3 critical gaps")
                for _, row in top3.iterrows():
                    st.error(f"**{row['Skill']}** in *{row['Role']}* — Gap score {row['Gap Score']}")
                    full = next(
                        (s for p in result.role_profiles if p["role"] == row["Role"] for s in p.get("skills", []) if s.get("skill_name") == row["Skill"]),
                        None,
                    )
                    if full:
                        st.write(f"_{full.get('definition', '')}_")

    # ── Tab 3: Lateral Moves ───────────────────────────────────────────────────
    with tabs[2]:
        st.subheader("Cross-role lateral move opportunities")
        moves = result.lateral_moves.get("lateral_moves", [])
        if not moves:
            st.info("No lateral move opportunities identified, or lateral analysis was not completed.")
        else:
            source_filter = st.selectbox("Filter by source role", options=["All roles"] + roles, key="lateral_filter")
            filtered_moves = moves if source_filter == "All roles" else [m for m in moves if m.get("source_role") == source_filter]
            filtered_moves = sorted(filtered_moves, key=lambda m: int(m.get("overlap_score") or 0), reverse=True)

            for move in filtered_moves:
                overlap = int(move.get("overlap_score") or 0)
                color = "green" if overlap >= 75 else "orange" if overlap >= 60 else "gray"
                with st.expander(f"**{move.get('source_role')}** → **{move.get('target_role')}** · Overlap: {overlap}/100"):
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Overlap Score", f"{overlap}/100")
                    col2.write(f"**Timeline:** {move.get('development_time_estimate', 'N/A')}")
                    col3.write(" ")

                    c1, c2 = st.columns(2)
                    with c1:
                        st.write("**✅ Skills that transfer:**")
                        for s in move.get("transferable_skills", []):
                            st.write(f"• {s}")
                    with c2:
                        st.write("**📈 Skills to develop:**")
                        for s in move.get("skills_to_develop", []):
                            st.write(f"• {s}")

                    st.write(f"**Context:** {move.get('lateral_move_narrative', '')}")

            notes = result.lateral_moves.get("analysis_notes", "")
            if notes:
                st.info(f"**Analysis notes:** {notes}")

    # ── Tab 4: Org Health ──────────────────────────────────────────────────────
    with tabs[3]:
        health = result.org_health

        summary = health.get("executive_summary", "")
        if summary:
            st.subheader("Executive Summary")
            st.info(summary)

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("🔑 Critical Org Skills")
            for item in health.get("critical_org_skills", []):
                with st.expander(item.get("skill_name", "")):
                    st.write(f"**Required in:** {', '.join(item.get('roles_requiring', []))}")
                    st.write(item.get("strategic_importance", ""))

            st.subheader("⚡ Future-Proof Risks")
            urgency_icon = {"immediate": "🔴", "near-term": "🟡", "long-term": "🟢"}
            for item in health.get("future_proof_risks", []):
                urg = item.get("urgency", "").lower()
                icon = urgency_icon.get(urg, "⬜")
                st.write(f"{icon} **{urg.title()}:** {item.get('risk_description', '')}")
                st.caption(f"Roles: {', '.join(item.get('affected_roles', []))}")

        with col2:
            st.subheader("📉 Top Skill Gaps")
            sev_icon = {"critical": "🔴", "high": "🟡", "medium": "🟢"}
            for item in health.get("top_skill_gaps", []):
                sev = item.get("gap_severity", "").lower()
                icon = sev_icon.get(sev, "⬜")
                with st.expander(f"{icon} {item.get('skill_name', '')}"):
                    st.write(f"**Severity:** {sev.title()}")
                    st.write(f"**Roles affected:** {', '.join(item.get('affected_roles', []))}")
                    st.write(item.get("gap_narrative", ""))

            st.subheader("🚀 Development Priorities")
            for i, item in enumerate(health.get("development_priorities", []), 1):
                st.write(f"**{i}. {item.get('priority', '')}**")
                st.caption(f"{item.get('rationale', '')} · Roles: {', '.join(item.get('target_roles', []))}")

    # ── Tab 5: Downloads ───────────────────────────────────────────────────────
    with tabs[4]:
        st.subheader("Download Results")

        date_str = meta.get("analysis_date", "")[:10]

        # ── Primary: CSV bundle for Copilot ───────────────────────────────────
        st.write("### 📦 Full CSV Bundle (for MS Copilot agent)")
        st.caption("All 5 CSVs zipped. Upload to SharePoint, connect as Copilot knowledge source.")
        try:
            zip_bytes = export_all_as_zip(result)
            st.download_button(
                "📥 Download All CSVs (ZIP)",
                data=zip_bytes,
                file_name=f"skills_intelligence_{date_str}.zip",
                mime="application/zip",
                type="primary",
                use_container_width=True,
            )
        except Exception as e:
            st.error(f"Error generating ZIP: {e}")

        st.divider()
        st.write("### 📄 Individual CSVs")
        c1, c2, c3 = st.columns(3)
        csv_exports = [
            ("Skills by Role", export_skills_by_role, f"skills_by_role_{date_str}.csv", c1),
            ("Skill Gap Analysis", export_skill_gaps, f"skill_gap_analysis_{date_str}.csv", c2),
            ("Lateral Moves", export_lateral_moves, f"lateral_moves_{date_str}.csv", c3),
            ("Org Health", export_org_health, f"org_health_{date_str}.csv", c1),
            ("Role Summaries", export_role_summaries, f"role_summaries_{date_str}.csv", c2),
        ]
        for label, fn, fname, col in csv_exports:
            with col:
                try:
                    col.download_button(
                        f"📥 {label}",
                        data=fn(result),
                        file_name=fname,
                        mime="text/csv",
                        use_container_width=True,
                    )
                except Exception as e:
                    col.error(f"{label}: {e}")

        st.divider()
        st.write("### 📊 Excel Report + Copilot JSON")
        col1, col2 = st.columns(2)
        with col1:
            try:
                excel_bytes = write_skills_report(result)
                st.download_button(
                    "📥 Excel Report (formatted)",
                    data=excel_bytes,
                    file_name=f"skills_intelligence_{date_str}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                )
            except Exception as e:
                st.error(f"Error generating Excel: {e}")
        with col2:
            try:
                json_str = export_copilot_json(result)
                st.download_button(
                    "📥 Copilot Knowledge Base (JSON)",
                    data=json_str,
                    file_name=f"skills_knowledge_base_{date_str}.json",
                    mime="application/json",
                    use_container_width=True,
                )
            except Exception as e:
                st.error(f"Error generating JSON: {e}")

        st.divider()
        st.subheader("📋 How to back your Copilot agent with these CSVs")
        st.write("""
1. Download the **CSV ZIP** above
2. Upload all 5 CSVs to a **SharePoint document library** (e.g. `Skills Intelligence`)
3. In **Microsoft Copilot Studio**, create or edit your HRBP agent
4. Add a **knowledge source** → SharePoint → select your library
5. Add a system prompt such as:
   > *"You are an HRBP assistant with deep knowledge of role skill requirements. Use the skills knowledge base to answer questions about what skills a role requires, how to develop for a next role, lateral move potential, and organizational skill gaps. Always cite the specific skills and gap scores from the data."*
6. HRBPs can then ask:
   - *"What does a Buyer need to develop to become a Category Manager?"*
   - *"What are our biggest skill gaps across the organization?"*
   - *"What skills would [Store Manager] need to move into a District Manager role?"*
   - *"Which roles have the most lateral move options?"*

**Refresh cycle:** Re-run this analysis annually (or after each talent review cycle) and re-upload the CSVs to refresh the Copilot agent's knowledge.
""")


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    _sidebar()

    page = st.session_state.page
    if page == "upload":
        page_upload()
    elif page == "configure":
        page_configure()
    elif page == "analyze":
        page_analyze()
    elif page == "results":
        page_results()


if __name__ == "__main__":
    main()
