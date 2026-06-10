from __future__ import annotations

import io
from datetime import datetime

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from src.processing.analyzer import AnalysisResult

# Palette
DARK_BLUE = "1E3A5F"
MID_BLUE = "2D6A9F"
LIGHT_BLUE = "D6E4F0"
LIGHT_GRAY = "F5F5F5"
WHITE = "FFFFFF"
RED_FILL = "FFCCCC"
YELLOW_FILL = "FFF3CC"
GREEN_FILL = "CCFFCC"


def _header_font(bold: bool = True, color: str = WHITE) -> Font:
    return Font(name="Calibri", bold=bold, color=color, size=11)


def _body_font(bold: bool = False) -> Font:
    return Font(name="Calibri", bold=bold, size=10)


def _fill(hex_color: str) -> PatternFill:
    return PatternFill(fill_type="solid", fgColor=hex_color)


def _thin_border() -> Border:
    side = Side(style="thin", color="CCCCCC")
    return Border(left=side, right=side, top=side, bottom=side)


def _set_header_row(ws, row: int, values: list[str], bg: str = DARK_BLUE) -> None:
    for col, val in enumerate(values, 1):
        cell = ws.cell(row=row, column=col, value=val)
        cell.font = _header_font()
        cell.fill = _fill(bg)
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        cell.border = _thin_border()


def _auto_width(ws, min_width: int = 12, max_width: int = 50) -> None:
    for col in ws.columns:
        max_len = max_width
        col_letter = get_column_letter(col[0].column)
        for cell in col:
            if cell.value:
                max_len = min(max(max_len, len(str(cell.value))), max_width)
        ws.column_dimensions[col_letter].width = max(min_width, max_len * 0.9)


def write_skills_report(result: AnalysisResult) -> bytes:
    wb = openpyxl.Workbook()
    wb.remove(wb.active)

    _write_data_summary(wb, result)
    _write_skills_by_role(wb, result)
    _write_skill_gap_analysis(wb, result)
    _write_lateral_move_matrix(wb, result)
    _write_org_health(wb, result)

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


# ── Sheet: Data Summary ────────────────────────────────────────────────────────

def _write_data_summary(wb: openpyxl.Workbook, result: AnalysisResult) -> None:
    ws = wb.create_sheet("📊 Data Summary")
    ws.sheet_view.showGridLines = False
    ws.column_dimensions["A"].width = 30
    ws.column_dimensions["B"].width = 20

    meta = result.metadata
    rows = [
        ("Analysis Date", meta.get("analysis_date", "")[:10]),
        ("Total Employees Analyzed", meta.get("total_employees", "")),
        ("Total Roles Analyzed", meta.get("total_roles", "")),
        ("High Performers", meta.get("high_performers", "")),
        ("Average Performers", meta.get("average_performers", "")),
        ("Low Performers", meta.get("low_performers", "")),
        ("Skills Per Role", meta.get("top_n_skills", "")),
        ("Model Used", meta.get("model", "")),
    ]

    _set_header_row(ws, 1, ["Metric", "Value"])
    ws.row_dimensions[1].height = 25

    for i, (label, val) in enumerate(rows, 2):
        ws.cell(row=i, column=1, value=label).font = _body_font(bold=True)
        ws.cell(row=i, column=2, value=val).font = _body_font()
        bg = LIGHT_GRAY if i % 2 == 0 else WHITE
        for col in range(1, 3):
            ws.cell(row=i, column=col).fill = _fill(bg)
            ws.cell(row=i, column=col).border = _thin_border()

    errors = meta.get("errors", [])
    if errors:
        row = len(rows) + 3
        ws.cell(row=row, column=1, value="Analysis Warnings:").font = _body_font(bold=True)
        for j, err in enumerate(errors):
            ws.cell(row=row + 1 + j, column=1, value=f"• {err}").font = _body_font()


# ── Sheet: Skills by Role ──────────────────────────────────────────────────────

def _write_skills_by_role(wb: openpyxl.Workbook, result: AnalysisResult) -> None:
    ws = wb.create_sheet("📋 Skills by Role")
    ws.sheet_view.showGridLines = False
    ws.freeze_panes = "A2"

    headers = [
        "Role", "Employees", "Rank", "Skill Name", "Definition",
        "Behavioral Indicators", "Impact Statement",
        "High Performer Prevalence", "Avg Performer Prevalence",
        "Skill Gap Score", "Evidence Count",
    ]
    _set_header_row(ws, 1, headers)
    ws.row_dimensions[1].height = 30

    row = 2
    for profile in result.role_profiles:
        role = profile.get("role", "Unknown")
        emp_count = profile.get("employee_count", "")
        skills = profile.get("skills", [])

        # Role header row
        ws.cell(row=row, column=1, value=role).font = _header_font()
        ws.cell(row=row, column=2, value=emp_count).font = _header_font()
        for col in range(1, len(headers) + 1):
            ws.cell(row=row, column=col).fill = _fill(MID_BLUE)
            ws.cell(row=row, column=col).border = _thin_border()
        row += 1

        for i, skill in enumerate(skills):
            bg = LIGHT_GRAY if i % 2 == 0 else WHITE
            indicators = skill.get("behavioral_indicators", [])
            indicator_text = "\n• ".join(indicators)
            if indicator_text:
                indicator_text = "• " + indicator_text

            values = [
                role,
                emp_count,
                skill.get("rank", i + 1),
                skill.get("skill_name", ""),
                skill.get("definition", ""),
                indicator_text,
                skill.get("impact_statement", ""),
                f"{int(skill.get('high_performer_prevalence', 0) * 100)}%",
                f"{int(skill.get('average_performer_prevalence', 0) * 100)}%",
                skill.get("skill_gap_score", ""),
                skill.get("evidence_count", ""),
            ]
            for col, val in enumerate(values, 1):
                cell = ws.cell(row=row, column=col, value=val)
                cell.font = _body_font()
                cell.fill = _fill(bg)
                cell.border = _thin_border()
                cell.alignment = Alignment(wrap_text=True, vertical="top")

            row += 1

    _auto_width(ws)
    ws.column_dimensions["E"].width = 45
    ws.column_dimensions["F"].width = 55
    ws.column_dimensions["G"].width = 45


# ── Sheet: Skill Gap Analysis ──────────────────────────────────────────────────

def _write_skill_gap_analysis(wb: openpyxl.Workbook, result: AnalysisResult) -> None:
    ws = wb.create_sheet("📉 Skill Gap Analysis")
    ws.sheet_view.showGridLines = False
    ws.freeze_panes = "A2"

    headers = [
        "Role", "Skill Name", "Gap Score", "High Performer %",
        "Avg Performer %", "Gap Severity", "Definition",
    ]
    _set_header_row(ws, 1, headers)
    ws.row_dimensions[1].height = 30

    # Flatten all skills, sort by gap score desc
    all_skills = []
    for profile in result.role_profiles:
        for skill in profile.get("skills", []):
            all_skills.append({
                "role": profile.get("role", ""),
                **skill,
            })
    all_skills.sort(key=lambda s: float(s.get("skill_gap_score") or 0), reverse=True)

    for i, skill in enumerate(all_skills, 2):
        gap = float(skill.get("skill_gap_score") or 0)
        if gap >= 7:
            bg = RED_FILL
            severity = "Critical"
        elif gap >= 5:
            bg = YELLOW_FILL
            severity = "High"
        else:
            bg = GREEN_FILL
            severity = "Moderate"

        values = [
            skill.get("role", ""),
            skill.get("skill_name", ""),
            gap,
            f"{int(skill.get('high_performer_prevalence', 0) * 100)}%",
            f"{int(skill.get('average_performer_prevalence', 0) * 100)}%",
            severity,
            skill.get("definition", ""),
        ]
        for col, val in enumerate(values, 1):
            cell = ws.cell(row=i, column=col, value=val)
            cell.font = _body_font()
            cell.fill = _fill(bg)
            cell.border = _thin_border()
            cell.alignment = Alignment(wrap_text=True, vertical="top")

    _auto_width(ws)
    ws.column_dimensions["G"].width = 50


# ── Sheet: Lateral Move Matrix ─────────────────────────────────────────────────

def _write_lateral_move_matrix(wb: openpyxl.Workbook, result: AnalysisResult) -> None:
    ws = wb.create_sheet("↔️ Lateral Moves")
    ws.sheet_view.showGridLines = False
    ws.freeze_panes = "A2"

    headers = [
        "Source Role", "Target Role", "Overlap Score",
        "Transferable Skills", "Skills to Develop",
        "Development Timeline", "Narrative",
    ]
    _set_header_row(ws, 1, headers)
    ws.row_dimensions[1].height = 30

    moves = result.lateral_moves.get("lateral_moves", [])
    moves_sorted = sorted(moves, key=lambda m: int(m.get("overlap_score") or 0), reverse=True)

    for i, move in enumerate(moves_sorted, 2):
        bg = LIGHT_GRAY if i % 2 == 0 else WHITE
        values = [
            move.get("source_role", ""),
            move.get("target_role", ""),
            move.get("overlap_score", ""),
            ", ".join(move.get("transferable_skills", [])),
            ", ".join(move.get("skills_to_develop", [])),
            move.get("development_time_estimate", ""),
            move.get("lateral_move_narrative", ""),
        ]
        for col, val in enumerate(values, 1):
            cell = ws.cell(row=i, column=col, value=val)
            cell.font = _body_font()
            cell.fill = _fill(bg)
            cell.border = _thin_border()
            cell.alignment = Alignment(wrap_text=True, vertical="top")

    notes = result.lateral_moves.get("analysis_notes", "")
    if notes and moves_sorted:
        note_row = len(moves_sorted) + 3
        ws.cell(row=note_row, column=1, value="Analysis Notes:").font = _body_font(bold=True)
        ws.cell(row=note_row, column=2, value=notes).font = _body_font()

    _auto_width(ws)
    ws.column_dimensions["D"].width = 40
    ws.column_dimensions["E"].width = 40
    ws.column_dimensions["G"].width = 55


# ── Sheet: Org Health Summary ──────────────────────────────────────────────────

def _write_org_health(wb: openpyxl.Workbook, result: AnalysisResult) -> None:
    ws = wb.create_sheet("🏢 Org Health")
    ws.sheet_view.showGridLines = False
    ws.column_dimensions["A"].width = 28
    ws.column_dimensions["B"].width = 60

    health = result.org_health
    row = 1

    def section_header(title: str) -> None:
        nonlocal row
        ws.cell(row=row, column=1, value=title).font = _header_font()
        ws.cell(row=row, column=2, value="").font = _header_font()
        for col in range(1, 3):
            ws.cell(row=row, column=col).fill = _fill(DARK_BLUE)
            ws.cell(row=row, column=col).border = _thin_border()
        ws.row_dimensions[row].height = 25
        row += 1

    def body_row(label: str, value: str, bg: str = WHITE) -> None:
        nonlocal row
        ws.cell(row=row, column=1, value=label).font = _body_font(bold=True)
        ws.cell(row=row, column=2, value=value).font = _body_font()
        for col in range(1, 3):
            ws.cell(row=row, column=col).fill = _fill(bg)
            ws.cell(row=row, column=col).border = _thin_border()
            ws.cell(row=row, column=col).alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[row].height = 40
        row += 1

    # Executive Summary
    section_header("Executive Summary")
    summary = health.get("executive_summary", "")
    ws.cell(row=row, column=1, value=summary)
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=2)
    ws.cell(row=row, column=1).font = _body_font()
    ws.cell(row=row, column=1).fill = _fill(LIGHT_BLUE)
    ws.cell(row=row, column=1).alignment = Alignment(wrap_text=True, vertical="top")
    ws.cell(row=row, column=1).border = _thin_border()
    ws.row_dimensions[row].height = 80
    row += 2

    # Critical Org Skills
    section_header("Critical Organizational Skills")
    for j, item in enumerate(health.get("critical_org_skills", [])):
        bg = LIGHT_GRAY if j % 2 == 0 else WHITE
        roles_txt = ", ".join(item.get("roles_requiring", []))
        body_row(
            item.get("skill_name", ""),
            f"Required in: {roles_txt}\n{item.get('strategic_importance', '')}",
            bg,
        )
    row += 1

    # Top Skill Gaps
    section_header("Top Skill Gaps")
    severity_colors = {"critical": RED_FILL, "high": YELLOW_FILL, "medium": GREEN_FILL}
    for item in health.get("top_skill_gaps", []):
        sev = item.get("gap_severity", "").lower()
        bg = severity_colors.get(sev, WHITE)
        affected = ", ".join(item.get("affected_roles", []))
        body_row(
            f"[{sev.upper()}] {item.get('skill_name', '')}",
            f"Affected roles: {affected}\n{item.get('gap_narrative', '')}",
            bg,
        )
    row += 1

    # Future-Proof Risks
    section_header("Future-Proof Risks")
    urgency_colors = {"immediate": RED_FILL, "near-term": YELLOW_FILL, "long-term": GREEN_FILL}
    for item in health.get("future_proof_risks", []):
        urg = item.get("urgency", "").lower()
        bg = urgency_colors.get(urg, WHITE)
        affected = ", ".join(item.get("affected_roles", []))
        body_row(
            f"[{urg.upper()}]",
            f"{item.get('risk_description', '')}\nRoles: {affected}",
            bg,
        )
    row += 1

    # Organizational Strengths
    section_header("Organizational Strengths")
    for j, item in enumerate(health.get("organizational_strengths", [])):
        bg = LIGHT_GRAY if j % 2 == 0 else WHITE
        body_row(item.get("strength_description", ""), item.get("evidence", ""), bg)
    row += 1

    # Development Priorities
    section_header("Development Priorities")
    for j, item in enumerate(health.get("development_priorities", [])):
        bg = LIGHT_GRAY if j % 2 == 0 else WHITE
        roles_txt = ", ".join(item.get("target_roles", []))
        body_row(
            item.get("priority", ""),
            f"{item.get('rationale', '')}\nTarget roles: {roles_txt}",
            bg,
        )
