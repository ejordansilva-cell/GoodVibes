ROLE_SKILL_SYNTHESIS_PROMPT = """\
You are an expert talent strategist and organizational psychologist. \
Analyze talent data from {employee_count} employees in the role of "{role}" to identify \
the critical skills that drive success in this role.

PERFORMANCE DISTRIBUTION:
- High performers ({high_count} employees): Consistently exceed expectations
- Average performers ({avg_count} employees): Meet expectations
- Low performers ({low_count} employees): Below expectations

COMPANY COMPETENCY FRAMEWORK:
{competency_text}

EMPLOYEE DATA:
{employee_data}

Each employee entry shows:
- Performance level (high/average/low)
- Survey responses: skills they say they perform, specific behaviors, outcomes achieved
- Development goals: what they want to grow in
- Business goals: what they are working toward this year

TASK:
Identify the TOP {top_n} CRITICAL SKILLS for the "{role}" role. \
Prioritize skills that differentiate high performers from average performers, \
appear frequently across multiple data sources, and directly drive business results.

Return a JSON object with exactly this structure — no extra text:
{{
  "role": "{role}",
  "employee_count": {employee_count},
  "skills": [
    {{
      "rank": 1,
      "skill_name": "<clear, professional 2-4 word skill name>",
      "definition": "<2-3 sentences defining this skill in context of the {role} role>",
      "behavioral_indicators": [
        "<specific day-to-day behavior that demonstrates this skill>",
        "<another specific behavior>",
        "<another specific behavior>"
      ],
      "impact_statement": "<1-2 sentences on why this skill drives success in the {role} role>",
      "high_performer_prevalence": 0.0,
      "average_performer_prevalence": 0.0,
      "skill_gap_score": 0.0,
      "evidence_sources": ["survey", "dev_plans", "business_goals"],
      "evidence_count": 0
    }}
  ]
}}

Rules:
- high_performer_prevalence and average_performer_prevalence are 0.0–1.0 (estimated fraction)
- skill_gap_score is 1.0–10.0 where 10 = largest gap between high and average performers
- evidence_count is the number of distinct data points (survey entries + goals) supporting this skill
- behavioral_indicators must be 3–4 items, written as first-person observable actions
- Return only the JSON object, nothing else
"""

LATERAL_MOVE_ANALYSIS_PROMPT = """\
You are an expert talent strategist specializing in career mobility and organizational design. \
Analyze the skill profiles across {role_count} roles to identify lateral move opportunities \
and cross-functional transfer potential.

ROLE SKILL PROFILES:
{role_profiles}

TASK:
Identify all meaningful lateral move opportunities — role pairs where:
- Skill overlap score is 50 or higher
- At least 3 skills transfer directly
- Roles are at comparable organizational levels

For each opportunity, return a JSON object in this array:
{{
  "lateral_moves": [
    {{
      "source_role": "<role>",
      "target_role": "<role>",
      "overlap_score": 0,
      "transferable_skills": ["<skill name>"],
      "skills_to_develop": ["<skill name>"],
      "development_time_estimate": "quick (< 6 months) | medium (6–12 months) | significant (12–24 months)",
      "lateral_move_narrative": "<2–3 sentences: what transfers well, what development is needed, why this move makes sense>"
    }}
  ],
  "analysis_notes": "<observations about cross-functional mobility patterns in this organization>"
}}

Rules:
- overlap_score is 0–100 (100 = near-identical skill profiles)
- Include both directions only if both directions are genuinely viable moves
- Return only the JSON object, nothing else
"""

ORG_HEALTH_SUMMARY_PROMPT = """\
You are a Chief People Officer-level strategist. \
You have analyzed {total_employees} employees across {total_roles} roles. \
Synthesize a strategic organizational skills health assessment.

ROLE SKILL PROFILES SUMMARY:
{role_profiles_summary}

PERFORMANCE DISTRIBUTION:
- High performers: {high_count} ({high_pct}% of workforce)
- Average performers: {avg_count} ({avg_pct}% of workforce)
- Low performers: {low_count} ({low_pct}% of workforce)

TASK:
Generate a comprehensive organizational skills health summary. \
Return only this JSON object:
{{
  "critical_org_skills": [
    {{
      "skill_name": "<skill>",
      "roles_requiring": ["<role>"],
      "strategic_importance": "<why this skill is critical across the organization>"
    }}
  ],
  "top_skill_gaps": [
    {{
      "skill_name": "<skill>",
      "affected_roles": ["<role>"],
      "gap_severity": "critical | high | medium",
      "gap_narrative": "<what this gap looks like and its business impact>"
    }}
  ],
  "future_proof_risks": [
    {{
      "risk_description": "<specific risk>",
      "affected_roles": ["<role>"],
      "urgency": "immediate | near-term | long-term"
    }}
  ],
  "organizational_strengths": [
    {{
      "strength_description": "<what the org does consistently well>",
      "evidence": "<where this shows up in the data>"
    }}
  ],
  "development_priorities": [
    {{
      "priority": "<recommended org-wide skill investment>",
      "rationale": "<why this should be a focus>",
      "target_roles": ["<role>"]
    }}
  ],
  "executive_summary": "<4–5 sentence narrative for senior leadership: org skill health, top gaps, key strengths, strategic recommendations>"
}}

Return only the JSON object, nothing else.
"""
