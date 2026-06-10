"""
CSV export for Skills Intelligence results.
These CSVs are the primary format for MS Copilot agent backing via SharePoint.
"""
from __future__ import annotations

import csv
import io
import zipfile

from src.processing.analyzer import AnalysisResult


def _csv_bytes(headers: list[str], rows: list[list]) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(headers)
    w.writerows(rows)
    return buf.getvalue().encode("utf-8")


def export_skills_by_role(result: AnalysisResult) -> bytes:
    headers = [
        "role", "skill_rank", "skill_name", "definition",
        "behavioral_indicator_1", "behavioral_indicator_2",
        "behavioral_indicator_3", "behavioral_indicator_4",
        "impact_statement",
        "high_performer_prevalence_pct", "avg_performer_prevalence_pct",
        "skill_gap_score", "skill_gap_severity",
    ]
    rows = []
    for profile in result.role_profiles:
        role = profile.get("role", "")
        for s in profile.get("skills", []):
            gap = float(s.get("skill_gap_score") or 0)
            sev = "Critical" if gap >= 8 else "High" if gap >= 6 else "Moderate"
            indicators = s.get("behavioral_indicators", [])
            rows.append([
                role, s.get("rank", ""), s.get("skill_name", ""), s.get("definition", ""),
                indicators[0] if len(indicators) > 0 else "",
                indicators[1] if len(indicators) > 1 else "",
                indicators[2] if len(indicators) > 2 else "",
                indicators[3] if len(indicators) > 3 else "",
                s.get("impact_statement", ""),
                int((s.get("high_performer_prevalence") or 0) * 100),
                int((s.get("average_performer_prevalence") or 0) * 100),
                gap, sev,
            ])
    return _csv_bytes(headers, rows)


def export_skill_gaps(result: AnalysisResult) -> bytes:
    headers = [
        "role", "skill_name", "gap_score", "gap_severity",
        "high_performer_pct", "avg_performer_pct", "gap_narrative",
    ]
    rows = []
    for profile in result.role_profiles:
        role = profile.get("role", "")
        for s in profile.get("skills", []):
            gap = float(s.get("skill_gap_score") or 0)
            sev = "Critical" if gap >= 8 else "High" if gap >= 6 else "Moderate"
            hp = int((s.get("high_performer_prevalence") or 0) * 100)
            ap = int((s.get("average_performer_prevalence") or 0) * 100)
            narrative = (
                f"High performers demonstrate this skill {hp}% of the time vs {ap}% for average performers "
                f"— a {hp - ap}pp gap. {s.get('impact_statement', '')}"
            )
            rows.append([role, s.get("skill_name", ""), gap, sev, hp, ap, narrative])
    rows.sort(key=lambda r: r[2], reverse=True)
    return _csv_bytes(headers, rows)


def export_lateral_moves(result: AnalysisResult) -> bytes:
    headers = [
        "source_role", "target_role", "overlap_score",
        "transferable_skills", "skills_to_develop",
        "development_timeline", "narrative",
    ]
    rows = []
    for move in result.lateral_moves.get("lateral_moves", []):
        rows.append([
            move.get("source_role", ""),
            move.get("target_role", ""),
            move.get("overlap_score", ""),
            " | ".join(move.get("transferable_skills", [])),
            " | ".join(move.get("skills_to_develop", [])),
            move.get("development_time_estimate", ""),
            move.get("lateral_move_narrative", ""),
        ])
    rows.sort(key=lambda r: int(r[2] or 0), reverse=True)
    return _csv_bytes(headers, rows)


def export_org_health(result: AnalysisResult) -> bytes:
    headers = ["category", "item", "description", "affected_roles", "severity_urgency"]
    health = result.org_health
    rows = []

    summary = health.get("executive_summary", "")
    if summary:
        rows.append(["Executive Summary", "Org Skills Health Overview", summary, "All roles", "Informational"])

    for item in health.get("critical_org_skills", []):
        rows.append([
            "Critical Org Skill", item.get("skill_name", ""),
            item.get("strategic_importance", ""),
            " | ".join(item.get("roles_requiring", [])),
            "Strategic Priority",
        ])
    for item in health.get("top_skill_gaps", []):
        rows.append([
            "Top Skill Gap", item.get("skill_name", ""),
            item.get("gap_narrative", ""),
            " | ".join(item.get("affected_roles", [])),
            item.get("gap_severity", "").title(),
        ])
    for item in health.get("future_proof_risks", []):
        rows.append([
            "Future-Proof Risk", item.get("risk_description", "")[:80],
            item.get("risk_description", ""),
            " | ".join(item.get("affected_roles", [])),
            item.get("urgency", "").title(),
        ])
    for item in health.get("organizational_strengths", []):
        rows.append([
            "Organizational Strength", item.get("strength_description", "")[:60],
            item.get("evidence", ""), "", "Strength",
        ])
    for item in health.get("development_priorities", []):
        rows.append([
            "Development Priority", item.get("priority", ""),
            item.get("rationale", ""),
            " | ".join(item.get("target_roles", [])),
            "Priority",
        ])
    return _csv_bytes(headers, rows)


def export_role_summaries(result: AnalysisResult) -> bytes:
    headers = [
        "role", "employee_count", "top_3_skills",
        "biggest_skill_gap", "biggest_gap_score",
        "copilot_summary",
    ]
    rows = []
    for profile in result.role_profiles:
        skills = profile.get("skills", [])
        top3 = " | ".join(s.get("skill_name", "") for s in skills[:3])
        if skills:
            biggest = max(skills, key=lambda s: float(s.get("skill_gap_score") or 0))
            big_name = biggest.get("skill_name", "")
            big_score = biggest.get("skill_gap_score", "")
        else:
            big_name = big_score = ""
        summary_parts = []
        if top3:
            summary_parts.append(f"Critical skills: {top3}.")
        if big_name:
            summary_parts.append(f"Biggest differentiator vs. average performers: {big_name} (gap score {big_score}/10).")
        rows.append([
            profile.get("role", ""),
            profile.get("employee_count", ""),
            top3, big_name, big_score,
            " ".join(summary_parts),
        ])
    return _csv_bytes(headers, rows)


def export_all_as_zip(result: AnalysisResult) -> bytes:
    """Bundle all CSVs into a single ZIP for download."""
    files = {
        "skills_by_role.csv": export_skills_by_role(result),
        "skill_gap_analysis.csv": export_skill_gaps(result),
        "lateral_moves.csv": export_lateral_moves(result),
        "org_health.csv": export_org_health(result),
        "role_summaries.csv": export_role_summaries(result),
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return buf.getvalue()
