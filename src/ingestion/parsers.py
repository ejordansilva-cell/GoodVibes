from __future__ import annotations

import io
import re
from enum import Enum
from typing import Optional

import pandas as pd
from pydantic import BaseModel, Field


class PerformanceLevel(str, Enum):
    HIGH = "high"
    AVERAGE = "average"
    LOW = "low"


class SkillEntry(BaseModel):
    skill: str
    behavior: str
    outcome: str


class EmployeeRecord(BaseModel):
    employee_id: Optional[str] = None
    name: Optional[str] = None
    role: str
    department: Optional[str] = None
    performance_rating: Optional[float] = None
    potential_rating: Optional[float] = None
    flight_risk: Optional[str] = None
    impact_of_loss: Optional[str] = None
    criticality_of_role: Optional[str] = None
    performance_level: Optional[PerformanceLevel] = None
    survey_entries: list[SkillEntry] = Field(default_factory=list)
    dev_goals: list[str] = Field(default_factory=list)
    business_goals: list[str] = Field(default_factory=list)


class ParsedDataset(BaseModel):
    employees: list[EmployeeRecord]
    competency_text: str = ""
    roles: list[str]
    total_employees: int
    high_performers: int
    average_performers: int
    low_performers: int


# ── Column name heuristics ─────────────────────────────────────────────────────

TALENT_REVIEW_COLUMNS: dict[str, list[str]] = {
    "employee_id": ["employee_id", "emp_id", "staff_id", "id", "employee #", "emp #"],
    "name": ["name", "employee_name", "full_name", "employee", "colleague"],
    "role": ["role", "job_title", "title", "position", "job_role", "job", "function_title"],
    "department": ["department", "dept", "team", "function", "business_unit", "division", "bu"],
    "performance_rating": [
        "performance_rating", "performance", "perf_rating", "perf", "rating",
        "overall_rating", "performance score", "yr rating", "annual rating",
    ],
    "potential_rating": ["potential_rating", "potential", "pot_rating", "pot", "potential score"],
    "flight_risk": ["flight_risk", "retention_risk", "risk", "attrition_risk", "flight risk"],
    "impact_of_loss": ["impact_of_loss", "impact", "loss_impact", "retention_impact", "impact of loss"],
    "criticality_of_role": ["criticality_of_role", "role_criticality", "criticality", "role criticality"],
}

SURVEY_COLUMNS: dict[str, list[str]] = {
    "employee_id": ["employee_id", "emp_id", "id"],
    "name": ["name", "employee_name", "full_name", "respondent"],
    "role": ["role", "job_title", "title", "position"],
    **{
        f"{field}_{i}": [f"{field}_{i}", f"{field} {i}", f"{field}{i}"]
        for i in range(1, 6)
        for field in ("skill", "behavior", "outcome")
    },
    "skill": ["skill", "skill_name", "competency"],
    "behavior": ["behavior", "behaviour", "what i do", "daily behavior"],
    "outcome": ["outcome", "result", "impact", "business outcome"],
}

DEV_PLAN_COLUMNS: dict[str, list[str]] = {
    "employee_id": ["employee_id", "emp_id", "id"],
    "name": ["name", "employee_name", "full_name"],
    "role": ["role", "job_title", "title", "position"],
    "goal_1": ["goal_1", "goal 1", "development_goal_1", "development goal 1", "goal1"],
    "goal_2": ["goal_2", "goal 2", "development_goal_2", "development goal 2", "goal2"],
    "goal_3": ["goal_3", "goal 3", "development_goal_3", "development goal 3", "goal3"],
    "goals": ["goals", "development_goals", "development goals", "all goals", "objectives"],
}

BUSINESS_GOAL_COLUMNS: dict[str, list[str]] = {
    "employee_id": ["employee_id", "emp_id", "id"],
    "name": ["name", "employee_name", "full_name"],
    "role": ["role", "job_title", "title", "position"],
    "goal_1": ["goal_1", "goal 1", "business_goal_1", "business goal 1", "goal1"],
    "goal_2": ["goal_2", "goal 2", "business_goal_2", "business goal 2", "goal2"],
    "goal_3": ["goal_3", "goal 3", "business_goal_3", "business goal 3", "goal3"],
    "goals": ["goals", "business_goals", "business goals", "annual goals", "objectives"],
}


def detect_columns(df: pd.DataFrame, canonical: dict[str, list[str]]) -> dict[str, Optional[str]]:
    """Return best-guess mapping of canonical field → actual column name."""
    actual_lower = {c.lower().strip(): c for c in df.columns}
    result: dict[str, Optional[str]] = {}
    for field, variants in canonical.items():
        matched = None
        for variant in variants:
            if variant in actual_lower:
                matched = actual_lower[variant]
                break
        if matched is None:
            for col_lower, col_actual in actual_lower.items():
                for variant in variants:
                    if variant in col_lower or col_lower in variant:
                        matched = col_actual
                        break
                if matched:
                    break
        result[field] = matched
    return result


def _norm_key(employee_id: Optional[str], name: Optional[str], role: str) -> str:
    if employee_id and str(employee_id).strip():
        return str(employee_id).strip().lower()
    parts = [str(name or "").strip().lower(), role.strip().lower()]
    return "|".join(parts)


def _safe_str(val) -> Optional[str]:
    if pd.isna(val) if hasattr(val, "__float__") else val is None:
        return None
    s = str(val).strip()
    return s if s and s.lower() not in ("nan", "none", "") else None


def _safe_float(val) -> Optional[float]:
    try:
        f = float(val)
        return f if not pd.isna(f) else None
    except (TypeError, ValueError):
        return None


# ── Parsers ───────────────────────────────────────────────────────────────────

def parse_talent_review(
    df: pd.DataFrame,
    column_map: dict[str, Optional[str]],
) -> dict[str, EmployeeRecord]:
    records: dict[str, EmployeeRecord] = {}
    for _, row in df.iterrows():
        role_col = column_map.get("role")
        if not role_col:
            continue
        role = _safe_str(row.get(role_col))
        if not role:
            continue

        emp_id = _safe_str(row.get(column_map["employee_id"])) if column_map.get("employee_id") else None
        name = _safe_str(row.get(column_map["name"])) if column_map.get("name") else None
        key = _norm_key(emp_id, name, role)

        rec = EmployeeRecord(
            employee_id=emp_id,
            name=name,
            role=role,
            department=_safe_str(row.get(column_map["department"])) if column_map.get("department") else None,
            performance_rating=_safe_float(row.get(column_map["performance_rating"])) if column_map.get("performance_rating") else None,
            potential_rating=_safe_float(row.get(column_map["potential_rating"])) if column_map.get("potential_rating") else None,
            flight_risk=_safe_str(row.get(column_map["flight_risk"])) if column_map.get("flight_risk") else None,
            impact_of_loss=_safe_str(row.get(column_map["impact_of_loss"])) if column_map.get("impact_of_loss") else None,
            criticality_of_role=_safe_str(row.get(column_map["criticality_of_role"])) if column_map.get("criticality_of_role") else None,
        )
        records[key] = rec
    return records


def parse_survey(
    df: pd.DataFrame,
    column_map: dict[str, Optional[str]],
) -> dict[str, list[SkillEntry]]:
    """Return mapping of employee key → list of SkillEntry."""
    result: dict[str, list[SkillEntry]] = {}

    # Detect wide vs long format
    has_skill_1 = column_map.get("skill_1") is not None
    has_skill_col = column_map.get("skill") is not None and not has_skill_1

    for _, row in df.iterrows():
        role_col = column_map.get("role")
        role = _safe_str(row.get(role_col)) if role_col else "Unknown"
        emp_id = _safe_str(row.get(column_map["employee_id"])) if column_map.get("employee_id") else None
        name = _safe_str(row.get(column_map["name"])) if column_map.get("name") else None
        key = _norm_key(emp_id, name, role or "")

        entries: list[SkillEntry] = []

        if has_skill_col:
            # Long format: one skill entry per row
            skill = _safe_str(row.get(column_map["skill"]))
            behavior = _safe_str(row.get(column_map["behavior"])) if column_map.get("behavior") else None
            outcome = _safe_str(row.get(column_map["outcome"])) if column_map.get("outcome") else None
            if skill:
                entries.append(SkillEntry(
                    skill=skill,
                    behavior=behavior or "",
                    outcome=outcome or "",
                ))
        else:
            # Wide format: skill_1/behavior_1/outcome_1 ... skill_5/...
            for i in range(1, 6):
                s_col = column_map.get(f"skill_{i}")
                b_col = column_map.get(f"behavior_{i}")
                o_col = column_map.get(f"outcome_{i}")
                skill = _safe_str(row.get(s_col)) if s_col else None
                if not skill:
                    continue
                behavior = _safe_str(row.get(b_col)) if b_col else ""
                outcome = _safe_str(row.get(o_col)) if o_col else ""
                entries.append(SkillEntry(skill=skill, behavior=behavior or "", outcome=outcome or ""))

        if entries:
            result.setdefault(key, []).extend(entries)

    return result


def _extract_goals(row, column_map: dict[str, Optional[str]], prefix: str) -> list[str]:
    goals: list[str] = []
    combined_col = column_map.get("goals")
    if combined_col:
        raw = _safe_str(row.get(combined_col))
        if raw:
            for sep in (";", "\n", "|"):
                if sep in raw:
                    goals.extend([g.strip() for g in raw.split(sep) if g.strip()])
                    break
            else:
                goals.append(raw)
    for i in range(1, 4):
        col = column_map.get(f"goal_{i}")
        if col:
            val = _safe_str(row.get(col))
            if val:
                goals.append(val)
    return goals


def parse_dev_plans(
    df: pd.DataFrame,
    column_map: dict[str, Optional[str]],
) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    for _, row in df.iterrows():
        role_col = column_map.get("role")
        role = _safe_str(row.get(role_col)) if role_col else "Unknown"
        emp_id = _safe_str(row.get(column_map["employee_id"])) if column_map.get("employee_id") else None
        name = _safe_str(row.get(column_map["name"])) if column_map.get("name") else None
        key = _norm_key(emp_id, name, role or "")
        goals = _extract_goals(row, column_map, "goal")
        if goals:
            result.setdefault(key, []).extend(goals)
    return result


def parse_business_goals(
    df: pd.DataFrame,
    column_map: dict[str, Optional[str]],
) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    for _, row in df.iterrows():
        role_col = column_map.get("role")
        role = _safe_str(row.get(role_col)) if role_col else "Unknown"
        emp_id = _safe_str(row.get(column_map["employee_id"])) if column_map.get("employee_id") else None
        name = _safe_str(row.get(column_map["name"])) if column_map.get("name") else None
        key = _norm_key(emp_id, name, role or "")
        goals = _extract_goals(row, column_map, "goal")
        if goals:
            result.setdefault(key, []).extend(goals)
    return result


def parse_competency_doc(file_bytes: bytes, filename: str) -> str:
    """Extract plain text from .docx, .pdf, or .txt files."""
    ext = filename.lower().rsplit(".", 1)[-1]
    try:
        if ext == "docx":
            import docx
            doc = docx.Document(io.BytesIO(file_bytes))
            return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        elif ext == "pdf":
            import pdfplumber
            text_parts: list[str] = []
            with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
                for page in pdf.pages:
                    t = page.extract_text()
                    if t:
                        text_parts.append(t)
            return "\n".join(text_parts)
        else:
            return file_bytes.decode("utf-8", errors="replace")
    except Exception as e:
        return f"[Could not parse {filename}: {e}]"


def merge_employee_data(
    talent_records: dict[str, EmployeeRecord],
    survey_records: dict[str, list[SkillEntry]],
    dev_records: dict[str, list[str]],
    goal_records: dict[str, list[str]],
    high_threshold: float = 4.0,
    avg_threshold: float = 2.5,
) -> ParsedDataset:
    """Merge all sources, classify performance levels, return ParsedDataset."""

    # Merge survey, dev, goals into talent records
    all_keys = set(talent_records) | set(survey_records) | set(dev_records) | set(goal_records)

    employees: list[EmployeeRecord] = []

    for key in all_keys:
        if key in talent_records:
            rec = talent_records[key].model_copy()
        else:
            # Build a minimal record from whatever source has it
            role = "Unknown"
            for src in (survey_records, dev_records, goal_records):
                if key in src:
                    # Try to extract role from key
                    parts = key.split("|")
                    if len(parts) >= 2:
                        role = parts[-1].title()
                    break
            rec = EmployeeRecord(role=role)

        rec.survey_entries = survey_records.get(key, [])
        rec.dev_goals = dev_records.get(key, [])
        rec.business_goals = goal_records.get(key, [])

        # Classify performance level
        if rec.performance_rating is not None:
            if rec.performance_rating >= high_threshold:
                rec.performance_level = PerformanceLevel.HIGH
            elif rec.performance_rating >= avg_threshold:
                rec.performance_level = PerformanceLevel.AVERAGE
            else:
                rec.performance_level = PerformanceLevel.LOW

        employees.append(rec)

    roles = sorted({e.role for e in employees if e.role and e.role != "Unknown"})
    high = sum(1 for e in employees if e.performance_level == PerformanceLevel.HIGH)
    avg = sum(1 for e in employees if e.performance_level == PerformanceLevel.AVERAGE)
    low = sum(1 for e in employees if e.performance_level == PerformanceLevel.LOW)

    return ParsedDataset(
        employees=employees,
        roles=roles,
        total_employees=len(employees),
        high_performers=high,
        average_performers=avg,
        low_performers=low,
    )
