from __future__ import annotations

import json
import random
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Callable, Optional

import anthropic

from src.ingestion.parsers import EmployeeRecord, ParsedDataset, PerformanceLevel
from src.processing.prompts import (
    LATERAL_MOVE_ANALYSIS_PROMPT,
    ORG_HEALTH_SUMMARY_PROMPT,
    ROLE_SKILL_SYNTHESIS_PROMPT,
)

MAX_EMPLOYEES_PER_ROLE = 50
MAX_CONCURRENT_REQUESTS = 3


class AnalysisResult:
    def __init__(
        self,
        role_profiles: list[dict],
        lateral_moves: dict,
        org_health: dict,
        metadata: dict,
    ):
        self.role_profiles = role_profiles
        self.lateral_moves = lateral_moves
        self.org_health = org_health
        self.metadata = metadata


class SkillAnalyzer:
    def __init__(self, api_key: str, model: str = "claude-sonnet-4-6"):
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model

    def analyze(
        self,
        dataset: ParsedDataset,
        top_n_skills: int = 6,
        progress_callback: Optional[Callable[[str, float], None]] = None,
    ) -> AnalysisResult:
        def progress(msg: str, pct: float) -> None:
            if progress_callback:
                progress_callback(msg, pct)

        # Group employees by role
        by_role: dict[str, list[EmployeeRecord]] = {}
        for emp in dataset.employees:
            if emp.role and emp.role != "Unknown":
                by_role.setdefault(emp.role, []).append(emp)

        roles = sorted(by_role.keys())
        role_profiles: list[dict] = []
        errors: list[str] = []

        progress("Analyzing roles...", 0.05)
        total_roles = len(roles)

        # Process roles in parallel batches
        with ThreadPoolExecutor(max_workers=MAX_CONCURRENT_REQUESTS) as executor:
            futures = {
                executor.submit(
                    self._analyze_role,
                    role,
                    by_role[role],
                    dataset.competency_text,
                    top_n_skills,
                ): role
                for role in roles
            }
            completed = 0
            for future in as_completed(futures):
                role = futures[future]
                completed += 1
                try:
                    profile = future.result()
                    role_profiles.append(profile)
                    progress(
                        f"Analyzed role: {role} ({completed}/{total_roles})",
                        0.05 + 0.60 * (completed / total_roles),
                    )
                except Exception as e:
                    errors.append(f"{role}: {e}")
                    progress(f"Warning — skipped {role}: {e}", 0.05 + 0.60 * (completed / total_roles))

        # Sort profiles by role name for consistency
        role_profiles.sort(key=lambda p: p.get("role", ""))

        progress("Mapping lateral move opportunities...", 0.68)
        try:
            lateral = self._analyze_lateral_moves(role_profiles)
        except Exception as e:
            lateral = {"lateral_moves": [], "analysis_notes": f"Could not complete analysis: {e}"}

        progress("Generating organizational health summary...", 0.85)
        try:
            org_health = self._analyze_org_health(role_profiles, dataset)
        except Exception as e:
            org_health = {"executive_summary": f"Could not complete analysis: {e}"}

        progress("Finalizing results...", 0.97)

        metadata = {
            "analysis_date": datetime.now().isoformat(),
            "total_employees": dataset.total_employees,
            "total_roles": len(role_profiles),
            "high_performers": dataset.high_performers,
            "average_performers": dataset.average_performers,
            "low_performers": dataset.low_performers,
            "top_n_skills": top_n_skills,
            "model": self.model,
            "errors": errors,
        }

        return AnalysisResult(
            role_profiles=role_profiles,
            lateral_moves=lateral,
            org_health=org_health,
            metadata=metadata,
        )

    # ── Role analysis ──────────────────────────────────────────────────────────

    def _analyze_role(
        self,
        role: str,
        employees: list[EmployeeRecord],
        competency_text: str,
        top_n: int,
    ) -> dict:
        sampled, was_sampled = _sample_employees(employees)

        high = [e for e in sampled if e.performance_level == PerformanceLevel.HIGH]
        avg = [e for e in sampled if e.performance_level == PerformanceLevel.AVERAGE]
        low = [e for e in sampled if e.performance_level == PerformanceLevel.LOW]

        employee_data = _format_employee_data(sampled)

        prompt = ROLE_SKILL_SYNTHESIS_PROMPT.format(
            role=role,
            employee_count=len(employees),
            high_count=len(high),
            avg_count=len(avg),
            low_count=len(low),
            competency_text=competency_text[:3000] if competency_text else "Not provided.",
            employee_data=employee_data,
            top_n=top_n,
        )

        response = self.client.messages.create(
            model=self.model,
            max_tokens=4096,
            temperature=0,
            messages=[{"role": "user", "content": prompt}],
        )

        raw = response.content[0].text
        parsed = _extract_json(raw)
        if was_sampled:
            parsed["sampled"] = True
            parsed["original_employee_count"] = len(employees)
        return parsed

    # ── Lateral move analysis ──────────────────────────────────────────────────

    def _analyze_lateral_moves(self, role_profiles: list[dict]) -> dict:
        # Build a compact summary of each role's top skills for the prompt
        summaries = []
        for profile in role_profiles:
            skills = [s["skill_name"] for s in profile.get("skills", [])]
            summaries.append(f"**{profile['role']}**: {', '.join(skills)}")

        role_profiles_text = "\n".join(summaries)

        prompt = LATERAL_MOVE_ANALYSIS_PROMPT.format(
            role_count=len(role_profiles),
            role_profiles=role_profiles_text,
        )

        response = self.client.messages.create(
            model=self.model,
            max_tokens=8192,
            temperature=0,
            messages=[{"role": "user", "content": prompt}],
        )

        raw = response.content[0].text
        return _extract_json(raw)

    # ── Org health summary ─────────────────────────────────────────────────────

    def _analyze_org_health(self, role_profiles: list[dict], dataset: ParsedDataset) -> dict:
        # Build compact summary per role: role name + top 3 skills + gap scores
        summaries = []
        for profile in role_profiles:
            top_skills = profile.get("skills", [])[:3]
            skill_lines = [
                f"  - {s['skill_name']} (gap score: {s.get('skill_gap_score', 'N/A')})"
                for s in top_skills
            ]
            summaries.append(f"**{profile['role']}** ({profile.get('employee_count', '?')} employees):\n" + "\n".join(skill_lines))

        role_profiles_summary = "\n\n".join(summaries)

        total = dataset.total_employees or 1
        high_pct = round(100 * dataset.high_performers / total)
        avg_pct = round(100 * dataset.average_performers / total)
        low_pct = round(100 * dataset.low_performers / total)

        prompt = ORG_HEALTH_SUMMARY_PROMPT.format(
            total_employees=dataset.total_employees,
            total_roles=len(role_profiles),
            role_profiles_summary=role_profiles_summary,
            high_count=dataset.high_performers,
            avg_count=dataset.average_performers,
            low_count=dataset.low_performers,
            high_pct=high_pct,
            avg_pct=avg_pct,
            low_pct=low_pct,
        )

        response = self.client.messages.create(
            model=self.model,
            max_tokens=4096,
            temperature=0,
            messages=[{"role": "user", "content": prompt}],
        )

        raw = response.content[0].text
        return _extract_json(raw)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _sample_employees(employees: list[EmployeeRecord]) -> tuple[list[EmployeeRecord], bool]:
    """Keep all high performers + sample others up to MAX_EMPLOYEES_PER_ROLE."""
    if len(employees) <= MAX_EMPLOYEES_PER_ROLE:
        return employees, False

    highs = [e for e in employees if e.performance_level == PerformanceLevel.HIGH]
    others = [e for e in employees if e.performance_level != PerformanceLevel.HIGH]

    remaining = MAX_EMPLOYEES_PER_ROLE - len(highs)
    if remaining > 0 and others:
        sampled_others = random.sample(others, min(remaining, len(others)))
    else:
        sampled_others = []

    return highs + sampled_others, True


def _format_employee_data(employees: list[EmployeeRecord]) -> str:
    """Format employees as anonymized text for the Claude prompt."""
    lines: list[str] = []
    for i, emp in enumerate(employees, 1):
        level = emp.performance_level.value.upper() if emp.performance_level else "UNKNOWN"
        lines.append(f"\n--- Employee_{i} | Performance Level: {level} ---")

        if emp.survey_entries:
            lines.append("Survey — Skills & Behaviors:")
            for entry in emp.survey_entries:
                lines.append(f"  Skill: {entry.skill}")
                if entry.behavior:
                    lines.append(f"  Behavior: {entry.behavior}")
                if entry.outcome:
                    lines.append(f"  Outcome: {entry.outcome}")

        if emp.dev_goals:
            lines.append("Development Goals:")
            for g in emp.dev_goals:
                lines.append(f"  - {g}")

        if emp.business_goals:
            lines.append("Business Goals:")
            for g in emp.business_goals:
                lines.append(f"  - {g}")

        if emp.flight_risk:
            lines.append(f"Flight Risk: {emp.flight_risk}")
        if emp.impact_of_loss:
            lines.append(f"Impact of Loss: {emp.impact_of_loss}")

    return "\n".join(lines)


def _extract_json(text: str) -> dict:
    """Extract the first JSON object from a Claude response."""
    # Try direct parse first
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass

    # Strip markdown code fences
    cleaned = re.sub(r"```(?:json)?", "", text).strip().rstrip("`").strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Extract with regex — find outermost {...}
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    # Return raw text wrapped in error dict so the app doesn't crash
    return {"_parse_error": True, "_raw": text[:500]}
