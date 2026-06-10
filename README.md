# Skills Intelligence Engine

An AI-powered tool that analyzes your organization's talent data to identify critical skills per role, uncover performance gaps, map lateral move potential, and generate a knowledge base for MS Copilot agent integration.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# Add your Anthropic API key to .env
streamlit run app.py
```

## What it does

**Inputs:**
- Talent review CSV (performance, potential, flight risk, impact, criticality)
- Skill survey CSV (skill / behavior / outcome triplets per employee)
- Development plans CSV (individual growth goals)
- Business goals CSV (annual objectives)
- Competency framework documents (.docx, .pdf)

**Outputs:**
- Excel report: Skills by Role, Gap Analysis, Lateral Move Matrix, Org Health Summary
- JSON knowledge base: structured for MS Copilot agent ingestion via SharePoint

## Quickstart with sample data

1. Run `streamlit run app.py`
2. On the Upload page, click "Load sample data" for each section
3. Configure your API key and thresholds
4. Run the analysis

## MS Copilot Integration

After analysis, download the JSON knowledge base and upload it to your SharePoint document library. Connect it as a knowledge source in Microsoft Copilot Studio. HRBPs can then ask natural language questions about role requirements, development paths, and skill gaps.
