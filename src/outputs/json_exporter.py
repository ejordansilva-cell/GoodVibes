from __future__ import annotations

import json
from datetime import datetime

from src.processing.analyzer import AnalysisResult


def export_copilot_json(result: AnalysisResult) -> str:
    """
    Generate a structured JSON knowledge base optimized for MS Copilot agent ingestion.

    The format is a list of self-contained "documents" so the Copilot agent can answer:
    - "What skills does a Store Manager need?"
    - "What does someone need to move from BSM to GM?"
    - "What are our org-level skill gaps?"
    """
    meta = result.metadata

    role_frameworks = []
    for profile in result.role_profiles:
        role = profile.get("role", "Unknown")
        skills = profile.get("skills", [])

        # Build a plain-English summary for direct Copilot responses
        top_skill_names = [s["skill_name"] for s in skills[:3]]
        copilot_summary = (
            f"Success in the {role} role is primarily driven by "
            f"{', '.join(top_skill_names[:-1]) + ' and ' + top_skill_names[-1] if len(top_skill_names) > 1 else top_skill_names[0] if top_skill_names else 'various skills'}. "
            f"The highest-performing {role}s distinguish themselves through strong "
            f"{skills[0]['skill_name'] if skills else 'capability'} — "
            f"{skills[0].get('impact_statement', '') if skills else ''}."
        )

        # Build role-to-role development path hints from lateral moves
        inbound_moves = [
            m for m in result.lateral_moves.get("lateral_moves", [])
            if m.get("target_role") == role
        ]
        outbound_moves = [
            m for m in result.lateral_moves.get("lateral_moves", [])
            if m.get("source_role") == role
        ]

        role_frameworks.append({
            "role": role,
            "employee_count": profile.get("employee_count"),
            "copilot_summary": copilot_summary,
            "critical_skills": [
                {
                    "rank": s.get("rank"),
                    "skill_name": s.get("skill_name"),
                    "definition": s.get("definition"),
                    "behavioral_indicators": s.get("behavioral_indicators", []),
                    "impact_statement": s.get("impact_statement"),
                    "skill_gap_score": s.get("skill_gap_score"),
                    "high_vs_average_gap": {
                        "high_performer_prevalence_pct": int((s.get("high_performer_prevalence") or 0) * 100),
                        "average_performer_prevalence_pct": int((s.get("average_performer_prevalence") or 0) * 100),
                    },
                }
                for s in skills
            ],
            "skill_gap_priority": sorted(
                skills,
                key=lambda s: float(s.get("skill_gap_score") or 0),
                reverse=True,
            )[:3] if skills else [],
            "lateral_paths_into_role": [
                {
                    "from_role": m["source_role"],
                    "overlap_score": m.get("overlap_score"),
                    "transferable_skills": m.get("transferable_skills", []),
                    "skills_to_develop": m.get("skills_to_develop", []),
                    "timeline": m.get("development_time_estimate"),
                }
                for m in inbound_moves
            ],
            "lateral_paths_from_role": [
                {
                    "to_role": m["target_role"],
                    "overlap_score": m.get("overlap_score"),
                    "transferable_skills": m.get("transferable_skills", []),
                    "skills_to_develop": m.get("skills_to_develop", []),
                    "timeline": m.get("development_time_estimate"),
                }
                for m in outbound_moves
            ],
        })

    knowledge_base = {
        "knowledge_base": {
            "title": "Organizational Skills Intelligence",
            "generated_date": meta.get("analysis_date", datetime.now().isoformat())[:10],
            "organization_stats": {
                "total_employees_analyzed": meta.get("total_employees"),
                "total_roles_analyzed": meta.get("total_roles"),
                "high_performers": meta.get("high_performers"),
                "average_performers": meta.get("average_performers"),
                "low_performers": meta.get("low_performers"),
            },
            "role_skill_frameworks": role_frameworks,
            "lateral_move_guide": {
                "summary": result.lateral_moves.get("analysis_notes", ""),
                "moves": result.lateral_moves.get("lateral_moves", []),
            },
            "org_health": {
                "executive_summary": result.org_health.get("executive_summary", ""),
                "critical_org_skills": result.org_health.get("critical_org_skills", []),
                "top_skill_gaps": result.org_health.get("top_skill_gaps", []),
                "future_proof_risks": result.org_health.get("future_proof_risks", []),
                "organizational_strengths": result.org_health.get("organizational_strengths", []),
                "development_priorities": result.org_health.get("development_priorities", []),
            },
            "hrbp_quick_reference": _build_hrbp_reference(role_frameworks, result),
        }
    }

    return json.dumps(knowledge_base, indent=2, ensure_ascii=False)


def _build_hrbp_reference(role_frameworks: list[dict], result: AnalysisResult) -> dict:
    """
    Pre-computed answers to the most common HRBP questions.
    Makes the Copilot agent faster for frequent lookups.
    """
    # Top gaps across all roles
    all_gaps = []
    for profile in result.role_profiles:
        for skill in profile.get("skills", []):
            gap = float(skill.get("skill_gap_score") or 0)
            if gap >= 7:
                all_gaps.append({
                    "role": profile.get("role"),
                    "skill": skill.get("skill_name"),
                    "gap_score": gap,
                    "severity": "critical",
                })
            elif gap >= 5:
                all_gaps.append({
                    "role": profile.get("role"),
                    "skill": skill.get("skill_name"),
                    "gap_score": gap,
                    "severity": "high",
                })

    all_gaps.sort(key=lambda g: g["gap_score"], reverse=True)

    # Role with highest mobility (most lateral move connections)
    move_count: dict[str, int] = {}
    for move in result.lateral_moves.get("lateral_moves", []):
        move_count[move.get("source_role", "")] = move_count.get(move.get("source_role", ""), 0) + 1

    highest_mobility = sorted(move_count.items(), key=lambda x: x[1], reverse=True)[:5]

    return {
        "top_critical_skill_gaps_org_wide": all_gaps[:10],
        "roles_with_highest_lateral_mobility": [
            {"role": r, "lateral_move_options": c} for r, c in highest_mobility
        ],
        "how_to_use": (
            "Ask me: 'What skills does a [Role] need?', "
            "'How can someone move from [Role A] to [Role B]?', "
            "'What are our biggest skill gaps?', "
            "'What should [Role] focus on to grow?'"
        ),
    }
