"""Executive HR intelligence dashboard.

Launch from the project root:
    python -m streamlit run dashboard/app.py
"""
from __future__ import annotations

from datetime import datetime
from html import escape
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.analytics import (  # noqa: E402
    add_analytics_features,
    load_raw_data,
    portfolio_kpis,
    validate_and_clean,
)

# ---------------------------------------------------------------------------
# Page configuration and visual system
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="People Intelligence | HR Analytics",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Resolve the active Streamlit theme, including the System setting.
try:
    ACTIVE_THEME = str(st.context.theme).lower()
except Exception:
    try:
        ACTIVE_THEME = str(st.get_option("theme.base") or "light").lower()
    except Exception:
        ACTIVE_THEME = "light"
IS_DARK = ACTIVE_THEME == "dark"

# Theme-aware semantic colours.
if IS_DARK:
    NAVY, BLUE, TEAL, AMBER, RED, MUTED = (
        "#E8EEF5", "#78A9D4", "#56B8AA", "#E7B85B", "#E27A82", "#AAB6C5"
    )
    RISK_COLORS = {"Low Risk": TEAL, "Medium Risk": AMBER, "High Risk": RED}
    ENGAGEMENT_COLORS = {
        "Low Engagement": RED, "Moderate Engagement": AMBER,
        "Good Engagement": BLUE, "High Engagement": TEAL,
    }
    PLOT_TEMPLATE, PLOT_FONT, PLOT_GRID = "plotly_dark", "#E8EEF5", "#344252"
else:
    NAVY, BLUE, TEAL, AMBER, RED, MUTED = (
        "#14283F", "#3977A8", "#218C83", "#D99A2B", "#C65B62", "#718096"
    )
    RISK_COLORS = {"Low Risk": TEAL, "Medium Risk": AMBER, "High Risk": RED}
    ENGAGEMENT_COLORS = {
        "Low Engagement": RED, "Moderate Engagement": AMBER,
        "Good Engagement": BLUE, "High Engagement": TEAL,
    }
    PLOT_TEMPLATE, PLOT_FONT, PLOT_GRID = "plotly_white", "#14283F", "#EDF1F5"

CSS_TEXT = "var(--text-color)"
CSS_BG = "var(--background-color)"
CSS_PANEL = "var(--secondary-background-color)"
CSS_BORDER = "var(--border-color, rgba(128, 128, 128, .22))"

st.markdown(
    f"""
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');
      html, body, [class*="css"] {{ font-family: 'DM Sans', sans-serif; }}

      /* Respect Light, Dark and resolved System theme colours. */
      .stApp, [data-testid="stAppViewContainer"], [data-testid="stAppViewContainer"] .main {{
        background: {CSS_BG} !important;
        color: {CSS_TEXT} !important;
      }}
      [data-testid="stHeader"] {{ background: {CSS_BG} !important; }}
      [data-testid="stAppViewContainer"] .stMarkdown,
      [data-testid="stAppViewContainer"] .stMarkdown p,
      [data-testid="stAppViewContainer"] .stMarkdown li,
      [data-testid="stAppViewContainer"] label,
      [data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"] {{
        color: {CSS_TEXT};
      }}

      /* Keep the navigation sidebar consistently dark in every theme. */
      [data-testid="stSidebar"] {{
        background: #14283F !important;
        border-right: 1px solid rgba(255,255,255,.08);
      }}
      [data-testid="stSidebar"] * {{ color: #E8EEF5 !important; }}
      [data-testid="stSidebar"] [data-baseweb="select"] *,
      [data-testid="stSidebar"] input,
      [data-testid="stSidebar"] [data-baseweb="tag"] * {{
        color: #14283F !important;
      }}
      [data-testid="stSidebar"] [data-baseweb="select"] svg {{
        fill: #14283F !important;
      }}

      .brand-kicker {{ color: {BLUE}; text-transform: uppercase; letter-spacing: .14em;
        font-size: .72rem; font-weight: 700; margin-bottom: .35rem; }}
      .hero-title {{ color: {CSS_TEXT}; font-size: 2rem; font-weight: 700;
        letter-spacing: -.035em; line-height: 1.15; margin: 0; }}
      .hero-subtitle {{ color: {MUTED}; font-size: .96rem; margin-top: .45rem; }}
      .section-title {{ color: {CSS_TEXT}; font-size: 1.12rem; font-weight: 700;
        margin: .25rem 0 .2rem 0; }}
      .section-note {{ color: {MUTED}; font-size: .82rem; margin-bottom: .8rem; }}

      .metric-card, .insight-card {{
        background: {CSS_PANEL}; color: {CSS_TEXT};
        border: 1px solid {CSS_BORDER}; border-radius: 13px;
        box-shadow: 0 2px 8px rgba(0,0,0,.06);
      }}
      .metric-card {{ padding: 16px 18px; min-height: 112px; }}
      .metric-label {{ color: {MUTED}; font-size: .78rem; font-weight: 600; }}
      .metric-value {{ color: {CSS_TEXT}; font-size: 1.72rem; font-weight: 700;
        margin-top: 7px; line-height: 1.1; }}
      .metric-foot {{ color: {MUTED}; font-size: .72rem; margin-top: 7px; }}
      .insight-card {{ padding: 15px 17px; margin-bottom: 10px; }}
      .insight-title {{ color: {CSS_TEXT}; font-weight: 700; font-size: .93rem; }}
      .insight-body {{ color: {MUTED}; font-size: .84rem; margin-top: 5px; }}
      .priority-pill {{ display:inline-block; padding:3px 8px; border-radius:20px;
        font-size:.68rem; font-weight:700; margin-right:6px; }}
      .high {{ background: {'#512D35' if IS_DARK else '#FBEAEC'}; color: {'#FFB8BE' if IS_DARK else '#A63E48'}; }}
      .medium {{ background: {'#514329' if IS_DARK else '#FFF4DD'}; color: {'#F5D38C' if IS_DARK else '#91620B'}; }}
      .low {{ background: {'#244B48' if IS_DARK else '#E5F4F1'}; color: {'#9CE0D5' if IS_DARK else '#176D65'}; }}
      .footnote {{ color: {MUTED}; font-size:.75rem; }}

      div[data-testid="stMetric"] {{
        background: {CSS_PANEL}; color: {CSS_TEXT};
        border: 1px solid {CSS_BORDER}; border-radius:12px; padding:13px 15px;
      }}
      div[data-testid="stMetricLabel"] p,
      div[data-testid="stMetricValue"] {{ color: {CSS_TEXT} !important; }}
      button[data-baseweb="tab"] {{ color: {CSS_TEXT} !important; }}
      button[data-baseweb="tab"][aria-selected="true"] {{ color: {RED} !important; }}
      [data-testid="stDataFrame"], [data-testid="stTable"] {{
        border: 1px solid {CSS_BORDER}; border-radius: 10px; overflow: hidden;
      }}
      [data-testid="stExpander"] {{ border-color: {CSS_BORDER}; }}
      .block-container {{ padding-top: 1.7rem; padding-bottom: 2.5rem; }}
      hr {{ border-color: {CSS_BORDER}; }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Data loading and reusable calculations
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Preparing workforce intelligence dataset...")
def load_dashboard_data() -> pd.DataFrame:
    processed_path = PROJECT_ROOT / "data" / "processed" / "hr_analytics.csv"
    raw_path = PROJECT_ROOT / "data" / "raw" / "Palo Alto Networks.csv"

    required_features = {
        "Engagement_Score", "Burnout_Risk_Category",
        "WorkLifeBalance_Index", "Overtime_Flag", "Tenure_Category",
    }
    if processed_path.exists():
        existing = pd.read_csv(processed_path)
        if required_features.issubset(existing.columns):
            return existing

    if not raw_path.exists():
        raise FileNotFoundError(
            "Dataset not found. Expected data/processed/hr_analytics.csv or "
            "data/raw/Palo Alto Networks.csv."
        )

    raw = load_raw_data(raw_path)
    clean, _ = validate_and_clean(raw)
    return add_analytics_features(clean)


def pct(series: pd.Series) -> float:
    return float(series.mean() * 100) if len(series) else float("nan")


def safe_mean(series: pd.Series) -> float:
    return float(series.mean()) if series.notna().any() else float("nan")


def make_department_summary(frame: pd.DataFrame) -> pd.DataFrame:
    summary = (
        frame.groupby("Department", dropna=False)
        .agg(
            employees=("Age", "size"),
            engagement=("Engagement_Score", "mean"),
            high_burnout_risk=("Burnout_Risk_Category",
                               lambda s: s.eq("High Risk").mean() * 100),
            overtime=("Overtime_Flag", "mean"),
            low_wlb=("Low_WLB_Flag", "mean"),
            attrition=("Attrition", "mean"),
            low_engagement=("Engagement_Category",
                            lambda s: s.eq("Low Engagement").mean() * 100),
            work_life_balance=("WorkLifeBalance_Index", "mean"),
        )
        .reset_index()
    )
    for col in ["overtime", "low_wlb", "attrition"]:
        summary[col] = summary[col] * 100
    return summary.sort_values(
        ["high_burnout_risk", "engagement"], ascending=[False, True]
    )


def action_recommendations(row: pd.Series, portfolio: pd.Series) -> list[str]:
    actions = []
    if row["high_burnout_risk"] > portfolio["high_burnout_risk"] + 1:
        actions.append(
            "Review overtime allocation and workload distribution; validate "
            "capacity with team leads."
        )
    if row["overtime"] > portfolio["overtime"] + 1:
        actions.append(
            "Audit recurring overtime patterns and prioritise recovery time "
            "after sustained peak periods."
        )
    if row["engagement"] < portfolio["engagement"] - 2:
        actions.append(
            "Run structured listening sessions to identify drivers of lower "
            "involvement and satisfaction."
        )
    if row["low_wlb"] > portfolio["low_wlb"] + 1:
        actions.append(
            "Review schedule flexibility, staffing coverage and work-life "
            "balance barriers."
        )
    if row["attrition"] > portfolio["attrition"] + 1:
        actions.append(
            "Review retention themes and career-development pathways; treat "
            "the observed difference as an association, not a cause."
        )
    if not actions:
        actions.append(
            "Maintain current people practices and monitor this department "
            "alongside the portfolio baseline."
        )
    return actions


def chart_layout(fig, height=360):
    fig.update_layout(
        template=PLOT_TEMPLATE,
        height=height,
        margin=dict(l=12, r=12, t=48, b=12),
        font=dict(family="DM Sans, Arial", color=PLOT_FONT, size=12),
        title=dict(font=dict(size=15, color=NAVY), x=0.02, xanchor="left"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="right", x=1),
        hoverlabel=dict(bgcolor="white", font_size=12),
    )
    fig.update_xaxes(showgrid=False, linecolor=PLOT_GRID, tickfont_color=PLOT_FONT, title_font_color=PLOT_FONT)
    fig.update_yaxes(gridcolor=PLOT_GRID, zeroline=False, tickfont_color=PLOT_FONT, title_font_color=PLOT_FONT)
    return fig


def metric_card(label: str, value: str, foot: str):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{escape(label)}</div>'
        f'<div class="metric-value">{escape(value)}</div>'
        f'<div class="metric-foot">{escape(foot)}</div></div>',
        unsafe_allow_html=True,
    )


def build_executive_html(frame: pd.DataFrame, kpis: dict,
                         dept_summary: pd.DataFrame) -> str:
    generated = datetime.now().strftime("%d %b %Y, %H:%M")
    department_html = dept_summary[
        ["Department", "employees", "engagement", "high_burnout_risk",
         "overtime", "attrition"]
    ].rename(columns={
        "Department": "Department", "employees": "Employees",
        "engagement": "Engagement / 100", "high_burnout_risk": "High-risk screen %",
        "overtime": "Overtime %", "attrition": "Attrition %",
    }).round(1).to_html(index=False, border=0, classes="data")
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Executive People Intelligence Brief</title>
<style>
body{{font-family:Arial,sans-serif;color:#14283F;margin:40px;line-height:1.5}}
h1{{margin-bottom:4px}} .muted{{color:#64748b}} .grid{{display:grid;
grid-template-columns:repeat(3,1fr);gap:12px;margin:24px 0}}
.card{{border:1px solid #dfe6ee;border-radius:10px;padding:14px}}
.value{{font-size:25px;font-weight:bold;margin-top:5px}}
table{{border-collapse:collapse;width:100%;margin-top:12px}}
th,td{{padding:10px;border-bottom:1px solid #e5eaf0;text-align:left}}
th{{background:#f3f6fa}} .note{{background:#f3f6fa;padding:14px;border-radius:8px;
margin-top:24px;font-size:13px}}
</style></head><body>
<div class="muted">PEOPLE INTELLIGENCE / EXECUTIVE BRIEF</div>
<h1>Workforce Engagement & Burnout Diagnostics</h1>
<div class="muted">Generated {generated} · Current filter: {len(frame):,} employees</div>
<div class="grid">
<div class="card">Employees in scope<div class="value">{kpis['employee_count']:,}</div></div>
<div class="card">Average engagement<div class="value">{kpis['average_engagement']:.1f}/100</div></div>
<div class="card">High burnout-screen share<div class="value">{kpis['high_burnout_risk_pct']:.1f}%</div></div>
<div class="card">Overtime prevalence<div class="value">{kpis['overtime_pct']:.1f}%</div></div>
<div class="card">Low engagement share<div class="value">{kpis['low_engagement_pct']:.1f}%</div></div>
<div class="card">Observed attrition share<div class="value">{kpis['attrition_pct']:.1f}%</div></div>
</div>
<h2>Department comparison</h2>{department_html}
<div class="note"><b>Interpretation and governance.</b> Burnout risk is a descriptive
screen based on overtime and low work-life-balance ratings; it is not a clinical
diagnosis or validated prediction. The supplied data has no manager identifiers
or reporting hierarchy, so comparisons are department-level rather than
manager-level. The file does not independently verify Palo Alto Networks
provenance; results should be described as analysis of the supplied HR
case-study dataset unless provenance is confirmed. These cross-sectional
associations do not establish causation.</div>
</body></html>"""


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
try:
    workforce = load_dashboard_data()
except Exception as exc:
    st.error(f"Could not load the HR analytics data: {exc}")
    st.stop()

required_columns = {
    "Department", "JobRole", "Age", "OverTime", "Attrition",
    "Engagement_Score", "Engagement_Category", "Burnout_Risk_Category",
    "WorkLifeBalance_Index", "Overtime_Flag", "Low_WLB_Flag",
    "Tenure_Category",
}
missing = required_columns - set(workforce.columns)
if missing:
    st.error(f"Dataset is missing required analytical columns: {sorted(missing)}")
    st.stop()


# ---------------------------------------------------------------------------
# Sidebar: global filters
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ◈ PEOPLE INTELLIGENCE")
    st.caption("HR analytics workspace")
    st.markdown("---")
    st.markdown("### Workforce scope")

    dept_values = sorted(workforce["Department"].dropna().astype(str).unique())
    role_values = sorted(workforce["JobRole"].dropna().astype(str).unique())
    overtime_values = sorted(workforce["OverTime"].dropna().astype(str).unique())
    tenure_values = [
        v for v in ["0-2 Years", "3-5 Years", "6-10 Years", "10+ Years"]
        if v in set(workforce["Tenure_Category"].dropna().astype(str))
    ]

    selected_departments = st.multiselect(
        "Department", dept_values, default=dept_values
    )
    selected_roles = st.multiselect("Job role", role_values, default=role_values)
    selected_overtime = st.multiselect(
        "Overtime status", overtime_values, default=overtime_values
    )
    selected_tenure = st.multiselect(
        "Company tenure", tenure_values, default=tenure_values
    )

    age_min = int(workforce["Age"].min())
    age_max = int(workforce["Age"].max())
    selected_age = st.slider(
        "Age range", min_value=age_min, max_value=age_max,
        value=(age_min, age_max)
    )

    if "JobLevel" in workforce:
        levels = sorted(workforce["JobLevel"].dropna().astype(int).unique())
        selected_levels = st.multiselect(
            "Job level", levels, default=levels,
            format_func=lambda x: f"Level {x}"
        )
    else:
        selected_levels = []

    attrition_choice = st.selectbox(
        "Attrition status", ["All employees", "Stayed", "Left"], index=0
    )
    st.markdown("---")
    st.caption("All dashboard sections respond to these filters.")
    st.caption("Data scope: supplied HR case-study CSV")


filtered = workforce[
    workforce["Department"].astype(str).isin(selected_departments)
    & workforce["JobRole"].astype(str).isin(selected_roles)
    & workforce["OverTime"].astype(str).isin(selected_overtime)
    & workforce["Tenure_Category"].astype(str).isin(selected_tenure)
    & workforce["Age"].between(selected_age[0], selected_age[1])
].copy()

if "JobLevel" in filtered.columns:
    filtered = filtered[filtered["JobLevel"].isin(selected_levels)]

if attrition_choice == "Stayed":
    filtered = filtered[filtered["Attrition"].eq(0)]
elif attrition_choice == "Left":
    filtered = filtered[filtered["Attrition"].eq(1)]

# ---------------------------------------------------------------------------
# Header and KPI strip
# ---------------------------------------------------------------------------
st.markdown('<div class="brand-kicker">HR ANALYTICS / EXECUTIVE WORKSPACE</div>',
            unsafe_allow_html=True)
st.markdown('<div class="hero-title">Workforce intelligence</div>',
            unsafe_allow_html=True)
st.markdown(
    '<div class="hero-subtitle">A decision-support view of engagement, '
    'workload exposure, career context and workforce outcomes.</div>',
    unsafe_allow_html=True,
)
st.write("")

if filtered.empty:
    st.warning("No employees match the current filters. Adjust the sidebar selections.")
    st.stop()

kpis = portfolio_kpis(filtered)
kpi_cols = st.columns(5)
with kpi_cols[0]:
    metric_card("Employees in scope", f"{kpis['employee_count']:,}",
                f"{len(filtered) / max(len(workforce), 1) * 100:.1f}% of source records")
with kpi_cols[1]:
    metric_card("Average engagement", f"{kpis['average_engagement']:.1f}/100",
                "Equal-weight index across four survey dimensions")
with kpi_cols[2]:
    metric_card("High-risk screen", f"{kpis['high_burnout_risk_pct']:.1f}%",
                "Overtime + low work-life balance")
with kpi_cols[3]:
    metric_card("Overtime prevalence", f"{kpis['overtime_pct']:.1f}%",
                "Share reporting overtime")
with kpi_cols[4]:
    metric_card("Observed attrition", f"{kpis['attrition_pct']:.1f}%",
                "Share coded as attrition = yes")

st.write("")
dept_summary = make_department_summary(filtered)
portfolio_baseline = pd.Series({
    "high_burnout_risk": kpis["high_burnout_risk_pct"],
    "overtime": kpis["overtime_pct"],
    "low_wlb": pct(filtered["Low_WLB_Flag"]),
    "engagement": kpis["average_engagement"],
    "attrition": kpis["attrition_pct"],
})

# ---------------------------------------------------------------------------
# Main navigation
# ---------------------------------------------------------------------------
overview_tab, department_tab, actions_tab, workforce_tab, executive_tab = st.tabs(
    ["Executive overview", "Department intelligence", "Leadership actions",
     "Workforce segments", "Executive reporting"]
)

with overview_tab:
    st.markdown('<div class="section-title">Portfolio at a glance</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="section-note">Current workforce scope after applying all sidebar filters.</div>',
        unsafe_allow_html=True,
    )
    col1, col2 = st.columns([1.05, 1.35], gap="large")

    with col1:
        risk_counts = (
            filtered["Burnout_Risk_Category"].value_counts()
            .reindex(["Low Risk", "Medium Risk", "High Risk"], fill_value=0)
            .rename_axis("Risk category").reset_index(name="Employees")
        )
        fig = px.pie(
            risk_counts, names="Risk category", values="Employees",
            hole=0.68, color="Risk category", color_discrete_map=RISK_COLORS,
            title="Burnout-screen distribution",
        )
        fig.update_traces(textposition="inside", textinfo="percent")
        fig.add_annotation(
            text=f"<b>{len(filtered):,}</b><br><span style='font-size:11px'>employees</span>",
            x=0.5, y=0.5, showarrow=False, font=dict(size=20, color=NAVY)
        )
        st.plotly_chart(chart_layout(fig, 350), use_container_width=True)

    with col2:
        engagement_by_dept = (
            filtered.groupby("Department", as_index=False)
            .agg(engagement=("Engagement_Score", "mean"),
                 employees=("Age", "size"))
            .sort_values("engagement")
        )
        fig = px.bar(
            engagement_by_dept, x="engagement", y="Department",
            orientation="h", color="engagement",
            color_continuous_scale=["#C65B62", "#D99A2B", "#218C83"],
            text=engagement_by_dept["engagement"].round(1),
            hover_data={"employees": True, "engagement": ":.1f"},
            title="Average engagement by department",
        )
        fig.update_layout(coloraxis_showscale=False, xaxis_title="Engagement score / 100",
                          yaxis_title="")
        st.plotly_chart(chart_layout(fig, 350), use_container_width=True)

    c1, c2 = st.columns(2, gap="large")
    with c1:
        components = ["JobInvolvement", "JobSatisfaction",
                      "EnvironmentSatisfaction", "RelationshipSatisfaction"]
        comp = pd.DataFrame({
            "Dimension": ["Job involvement", "Job satisfaction",
                          "Work environment", "Relationship satisfaction"],
            "Mean rating": [safe_mean(filtered[c]) for c in components],
        })
        fig = px.bar(comp, x="Dimension", y="Mean rating", color="Mean rating",
                     color_continuous_scale=["#D99A2B", "#3977A8", "#218C83"],
                     title="Engagement component profile",
                     text=comp["Mean rating"].round(2))
        fig.update_layout(coloraxis_showscale=False, yaxis=dict(range=[0, 4.2]),
                          xaxis_title="", yaxis_title="Mean rating / 4")
        st.plotly_chart(chart_layout(fig, 330), use_container_width=True)
    with c2:
        overtime_wlb = (
            filtered.groupby("Department", as_index=False)
            .agg(overtime=("Overtime_Flag", "mean"),
                 low_wlb=("Low_WLB_Flag", "mean"),
                 employees=("Age", "size"))
        )
        overtime_wlb[["overtime", "low_wlb"]] *= 100
        fig = px.scatter(
            overtime_wlb, x="overtime", y="low_wlb", size="employees",
            color="Department", text="Department",
            hover_data={"employees": True, "overtime": ":.1f", "low_wlb": ":.1f"},
            title="Workload exposure: overtime vs low work-life balance",
        )
        fig.update_traces(textposition="top center")
        fig.update_layout(xaxis_title="Overtime prevalence (%)",
                          yaxis_title="Low work-life-balance share (%)")
        st.plotly_chart(chart_layout(fig, 330), use_container_width=True)

with department_tab:
    st.markdown('<div class="section-title">Department-level risk comparison</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="section-note">Compare exposure indicators side by side. '
        'Rates are descriptive and should be interpreted with department size.</div>',
        unsafe_allow_html=True,
    )
    if dept_summary.empty:
        st.info("No department data in the selected scope.")
    else:
        compare = dept_summary.melt(
            id_vars=["Department", "employees"],
            value_vars=["high_burnout_risk", "overtime", "low_wlb", "attrition"],
            var_name="Indicator", value_name="Rate",
        )
        label_map = {
            "high_burnout_risk": "High burnout-screen share",
            "overtime": "Overtime prevalence",
            "low_wlb": "Low work-life-balance share",
            "attrition": "Observed attrition",
        }
        compare["Indicator"] = compare["Indicator"].map(label_map)
        fig = px.bar(
            compare, x="Department", y="Rate", color="Indicator",
            barmode="group", hover_data={"employees": True, "Rate": ":.1f"},
            title="People-risk indicators by department",
            color_discrete_sequence=[RED, AMBER, BLUE, MUTED],
        )
        fig.update_layout(yaxis_title="Employees in segment (%)", xaxis_title="",
                          legend_title="")
        st.plotly_chart(chart_layout(fig, 430), use_container_width=True)

        table = dept_summary.rename(columns={
            "employees": "Employees",
            "engagement": "Engagement / 100",
            "high_burnout_risk": "High-risk screen %",
            "overtime": "Overtime %",
            "low_wlb": "Low WLB %",
            "attrition": "Attrition %",
            "low_engagement": "Low engagement %",
            "work_life_balance": "WLB index / 100",
        })
        display_cols = [
            "Department", "Employees", "Engagement / 100",
            "High-risk screen %", "Overtime %", "Low WLB %",
            "Attrition %", "Low engagement %",
        ]
        st.dataframe(
            table[display_cols].round(1), hide_index=True,
            use_container_width=True
        )

        fig = px.scatter(
            dept_summary, x="engagement", y="high_burnout_risk",
            size="employees", color="Department", text="Department",
            hover_data={"employees": True, "overtime": ":.1f",
                        "attrition": ":.1f", "engagement": ":.1f",
                        "high_burnout_risk": ":.1f"},
            title="Department positioning: engagement and high-risk screening",
        )
        fig.update_traces(textposition="top center")
        fig.update_layout(xaxis_title="Average engagement score / 100",
                          yaxis_title="High burnout-screen share (%)")
        st.plotly_chart(chart_layout(fig, 390), use_container_width=True)

with actions_tab:
    st.markdown('<div class="section-title">Leadership action panel</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="section-note">Evidence-led actions for department leadership. '
        'This is not a manager scorecard.</div>',
        unsafe_allow_html=True,
    )
    st.warning(
        "The supplied dataset has no manager IDs or reporting hierarchy. "
        "Actions are therefore assigned to department-level leadership, not "
        "to named managers or individual teams."
    )
    if dept_summary.empty:
        st.info("No department-level findings available for the current filters.")
    else:
        action_rows = []
        for _, row in dept_summary.iterrows():
            actions = action_recommendations(row, portfolio_baseline)
            priority_count = sum(
                [
                    row["high_burnout_risk"] > portfolio_baseline["high_burnout_risk"] + 1,
                    row["overtime"] > portfolio_baseline["overtime"] + 1,
                    row["engagement"] < portfolio_baseline["engagement"] - 2,
                    row["low_wlb"] > portfolio_baseline["low_wlb"] + 1,
                    row["attrition"] > portfolio_baseline["attrition"] + 1,
                ]
            )
            priority = "High" if priority_count >= 3 else (
                "Medium" if priority_count >= 1 else "Monitor"
            )
            action_rows.append({
                "Department": row["Department"],
                "Priority": priority,
                "Employees": int(row["employees"]),
                "High-risk screen": row["high_burnout_risk"],
                "Engagement": row["engagement"],
                "Actions": actions,
            })

        priority_order = {"High": 0, "Medium": 1, "Monitor": 2}
        action_rows.sort(key=lambda x: (priority_order[x["Priority"]],
                                        -x["High-risk screen"]))
        for item in action_rows:
            pill_class = {"High": "high", "Medium": "medium",
                          "Monitor": "low"}[item["Priority"]]
            with st.container():
                st.markdown(
                    f'<div class="insight-card"><div class="insight-title">'
                    f'<span class="priority-pill {pill_class}">{item["Priority"]} PRIORITY</span>'
                    f'{escape(str(item["Department"]))}</div>'
                    f'<div class="insight-body">{item["Employees"]:,} employees · '
                    f'High-risk screen: {item["High-risk screen"]:.1f}% · '
                    f'Engagement: {item["Engagement"]:.1f}/100</div></div>',
                    unsafe_allow_html=True,
                )
                for action in item["Actions"]:
                    st.markdown(f"- {action}")

        action_export = pd.DataFrame([
            {
                "Department": item["Department"],
                "Priority": item["Priority"],
                "Employees": item["Employees"],
                "High_Risk_Screen_Pct": round(item["High-risk screen"], 1),
                "Engagement_Score": round(item["Engagement"], 1),
                "Recommended_Actions": " | ".join(item["Actions"]),
            }
            for item in action_rows
        ])
        st.download_button(
            "Download department action register (CSV)",
            action_export.to_csv(index=False).encode("utf-8"),
            file_name="department_leadership_action_register.csv",
            mime="text/csv",
        )

with workforce_tab:
    st.markdown('<div class="section-title">Workforce segment intelligence</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="section-note">Explore how engagement and workload indicators '
        'vary across role and career-stage segments.</div>',
        unsafe_allow_html=True,
    )
    seg1, seg2 = st.columns(2, gap="large")
    with seg1:
        role_summary = (
            filtered.groupby("JobRole", as_index=False)
            .agg(employees=("Age", "size"),
                 engagement=("Engagement_Score", "mean"),
                 high_risk=("Burnout_Risk_Category",
                            lambda s: s.eq("High Risk").mean() * 100))
            .sort_values("engagement")
        )
        fig = px.bar(
            role_summary, x="engagement", y="JobRole", orientation="h",
            color="high_risk", color_continuous_scale=["#218C83", "#D99A2B", "#C65B62"],
            text=role_summary["engagement"].round(1),
            hover_data={"employees": True, "high_risk": ":.1f"},
            title="Engagement by job role",
        )
        fig.update_layout(coloraxis_colorbar_title="High-risk<br>share (%)",
                          xaxis_title="Engagement score / 100", yaxis_title="")
        st.plotly_chart(chart_layout(fig, 430), use_container_width=True)
    with seg2:
        tenure_summary = (
            filtered.groupby("Tenure_Category", observed=False, as_index=False)
            .agg(employees=("Age", "size"),
                 engagement=("Engagement_Score", "mean"),
                 high_risk=("Burnout_Risk_Category",
                            lambda s: s.eq("High Risk").mean() * 100))
            .dropna(subset=["Tenure_Category"])
        )
        tenure_summary["Tenure_Category"] = pd.Categorical(
            tenure_summary["Tenure_Category"],
            categories=["0-2 Years", "3-5 Years", "6-10 Years", "10+ Years"],
            ordered=True,
        )
        tenure_summary = tenure_summary.sort_values("Tenure_Category")
        fig = px.bar(
            tenure_summary, x="Tenure_Category", y="engagement",
            color="high_risk", color_continuous_scale=["#218C83", "#D99A2B", "#C65B62"],
            text=tenure_summary["engagement"].round(1),
            hover_data={"employees": True, "high_risk": ":.1f"},
            title="Engagement by company tenure",
        )
        fig.update_layout(coloraxis_colorbar_title="High-risk<br>share (%)",
                          xaxis_title="", yaxis_title="Engagement score / 100")
        st.plotly_chart(chart_layout(fig, 430), use_container_width=True)

    career = (
        filtered.groupby("JobLevel", as_index=False)
        .agg(employees=("Age", "size"),
             engagement=("Engagement_Score", "mean"),
             years_since_promotion=("YearsSinceLastPromotion", "mean"))
    )
    fig = px.scatter(
        career, x="years_since_promotion", y="engagement", size="employees",
        color="JobLevel", hover_data={"employees": True},
        title="Career progression context by job level",
        labels={"years_since_promotion": "Mean years since last promotion",
                "engagement": "Engagement score / 100", "JobLevel": "Job level"},
    )
    st.plotly_chart(chart_layout(fig, 360), use_container_width=True)

with executive_tab:
    st.markdown('<div class="section-title">Executive reporting</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="section-note">Create a concise, filter-aware briefing for '
        'leadership review and export the current analysis scope.</div>',
        unsafe_allow_html=True,
    )
    top = dept_summary.iloc[0] if not dept_summary.empty else None
    if top is not None:
        st.markdown(
            f"**Department with the highest high-risk screening share:** "
            f"{top['Department']} ({top['high_burnout_risk']:.1f}%; "
            f"{int(top['employees'])} employees in the filtered scope)."
        )
    st.markdown(
        f"**Current scope:** {len(filtered):,} employees. "
        f"Average engagement is {kpis['average_engagement']:.1f}/100; "
        f"{kpis['high_burnout_risk_pct']:.1f}% fall into the high-risk screen; "
        f"overtime prevalence is {kpis['overtime_pct']:.1f}%."
    )
    st.markdown("#### Suggested executive review agenda")
    st.markdown(
        "1. Validate departments with above-baseline overtime and high-risk screening.\n"
        "2. Review engagement components to identify the weakest experience dimensions.\n"
        "3. Ask department leaders to test workload and work-life-balance interventions.\n"
        "4. Reassess the same indicators after a future survey cycle; the current file is cross-sectional."
    )
    report_html = build_executive_html(filtered, kpis, dept_summary)
    st.download_button(
        "Download executive brief (HTML)",
        data=report_html.encode("utf-8"),
        file_name="executive_people_intelligence_brief.html",
        mime="text/html",
        type="primary",
    )
    st.download_button(
        "Download current filtered dataset (CSV)",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="filtered_hr_analytics_data.csv",
        mime="text/csv",
    )
    st.markdown("---")
    st.markdown("#### Definitions and limitations")
    st.markdown(
        "- **Engagement:** equal-weight index of job involvement, job satisfaction, "
        "environment satisfaction and relationship satisfaction, rescaled to 0–100.\n"
        "- **High-risk screen:** overtime plus a low work-life-balance rating; "
        "a descriptive screening proxy, not a clinical diagnosis.\n"
        "- **No manager hierarchy:** department-level comparisons only; no named "
        "manager accountability or manager scorecards.\n"
        "- **No longitudinal survey timestamps:** no trend, change-over-time or "
        "causal interpretation.\n"
        "- **Provenance:** the supplied CSV does not independently establish that "
        "the records are actual Palo Alto Networks employees."
    )

st.markdown("---")
st.markdown(
    '<div class="footnote">PEOPLE INTELLIGENCE · Descriptive HR analytics only · '
    'Interpret segment rates alongside sample size and data quality.</div>',
    unsafe_allow_html=True,
)
