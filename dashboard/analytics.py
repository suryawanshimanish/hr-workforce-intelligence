"""Shared data preparation and KPI functions for the HR analytics notebooks."""
from pathlib import Path
import numpy as np
import pandas as pd

ORDINAL_COLUMNS = [
    "EnvironmentSatisfaction", "JobInvolvement", "JobSatisfaction",
    "RelationshipSatisfaction", "WorkLifeBalance",
]
ENGAGEMENT_COLUMNS = [
    "JobInvolvement", "JobSatisfaction",
    "EnvironmentSatisfaction", "RelationshipSatisfaction",
]
NUMERIC_COLUMNS = [
    "Age", "Attrition", "DailyRate", "DistanceFromHome", "Education",
    "EnvironmentSatisfaction", "HourlyRate", "JobInvolvement", "JobLevel",
    "JobSatisfaction", "MonthlyIncome", "MonthlyRate", "NumCompaniesWorked",
    "PercentSalaryHike", "PerformanceRating", "RelationshipSatisfaction",
    "StockOptionLevel", "TotalWorkingYears", "TrainingTimesLastYear",
    "WorkLifeBalance", "YearsAtCompany", "YearsInCurrentRole",
    "YearsSinceLastPromotion", "YearsWithCurrManager",
]
EXPECTED_COLUMNS = [
    "Age", "Attrition", "BusinessTravel", "DailyRate", "Department",
    "DistanceFromHome", "Education", "EducationField",
    "EnvironmentSatisfaction", "Gender", "HourlyRate", "JobInvolvement",
    "JobLevel", "JobRole", "JobSatisfaction", "MaritalStatus",
    "MonthlyIncome", "MonthlyRate", "NumCompaniesWorked", "OverTime",
    "PercentSalaryHike", "PerformanceRating", "RelationshipSatisfaction",
    "StockOptionLevel", "TotalWorkingYears", "TrainingTimesLastYear",
    "WorkLifeBalance", "YearsAtCompany", "YearsInCurrentRole",
    "YearsSinceLastPromotion", "YearsWithCurrManager",
]

def load_raw_data(path):
    """Load the original CSV without modifying it."""
    return pd.read_csv(path)

def validate_and_clean(raw_df):
    """Validate schema, convert data types and standardize category labels."""
    missing_columns = sorted(set(EXPECTED_COLUMNS) - set(raw_df.columns))
    if missing_columns:
        raise ValueError(f"Required columns are missing: {missing_columns}")

    df = raw_df.copy()
    report = {
        "source_rows": int(len(df)),
        "duplicate_rows_removed": int(df.duplicated().sum()),
        "missing_values_before": int(df.isna().sum().sum()),
        "invalid_ordinal_values": {},
    }
    df = df.drop_duplicates().reset_index(drop=True)

    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    for column in ORDINAL_COLUMNS:
        invalid = df[column].notna() & ~df[column].between(1, 4)
        report["invalid_ordinal_values"][column] = int(invalid.sum())
        df.loc[invalid, column] = np.nan

    df["Attrition"] = df["Attrition"].where(df["Attrition"].isin([0, 1]))
    df["OverTime"] = df["OverTime"].astype("string").str.strip().str.title()
    df["BusinessTravel"] = (
        df["BusinessTravel"].astype("string").str.strip().str.replace(" ", "_")
    )

    for column in [
        "Department", "JobRole", "Gender", "EducationField", "MaritalStatus"
    ]:
        df[column] = df[column].astype("string").str.strip()

    report["missing_values_after"] = int(df.isna().sum().sum())
    report["final_rows"] = int(len(df))
    report["final_columns"] = int(df.shape[1])
    return df, report

def add_analytics_features(clean_df):
    """Create engagement, burnout-screening and career-stage indicators."""
    df = clean_df.copy()
    df["Engagement_Index"] = df[ENGAGEMENT_COLUMNS].mean(axis=1)
    df["Engagement_Score"] = (df["Engagement_Index"] - 1) / 3 * 100

    df["Engagement_Category"] = pd.cut(
        df["Engagement_Score"],
        bins=[-0.01, 40, 60, 80, 100],
        labels=[
            "Low Engagement", "Moderate Engagement",
            "Good Engagement", "High Engagement",
        ],
        include_lowest=True,
    ).astype("string")

    row_std = df[ENGAGEMENT_COLUMNS].std(axis=1, ddof=0)
    df["Satisfaction_Stability_Score"] = (
        (1 - row_std / 1.5).clip(0, 1) * 100
    )
    df["WorkLifeBalance_Index"] = (df["WorkLifeBalance"] - 1) / 3 * 100

    df["Overtime_Flag"] = df["OverTime"].eq("Yes").astype(int)
    df["Low_WLB_Flag"] = df["WorkLifeBalance"].le(2).fillna(False).astype(int)
    df["Burnout_Risk_Score"] = df["Overtime_Flag"] + df["Low_WLB_Flag"]
    df["Burnout_Risk_Category"] = df["Burnout_Risk_Score"].map({
        0: "Low Risk", 1: "Medium Risk", 2: "High Risk"
    })

    travel_map = {
        "Non-Travel": 0.0, "Travel_Rarely": 0.5, "Travel_Frequently": 1.0
    }
    df["Travel_Intensity_Score"] = df["BusinessTravel"].map(travel_map)
    commute_median = df["DistanceFromHome"].median()
    df["Long_Commute_Flag"] = (
        df["DistanceFromHome"] > commute_median
    ).astype(int)
    df["Workload_Stress_Indicator"] = (
        df["Overtime_Flag"]
        + df["Travel_Intensity_Score"].fillna(0)
        + df["Long_Commute_Flag"]
    )

    bins = [-0.01, 2, 5, 10, np.inf]
    labels = ["0-2 Years", "3-5 Years", "6-10 Years", "10+ Years"]
    df["Tenure_Category"] = pd.cut(
        df["YearsAtCompany"], bins=bins, labels=labels, include_lowest=True
    ).astype("string")
    df["Role_Tenure_Category"] = pd.cut(
        df["YearsInCurrentRole"], bins=bins, labels=labels, include_lowest=True
    ).astype("string")
    df["Career_Stagnation_Flag"] = (
        df["YearsSinceLastPromotion"] >= 5
    ).astype(int)
    return df

def engagement_summary(df, group_column):
    return (
        df.groupby(group_column, dropna=False)
        .agg(
            employee_count=("Age", "size"),
            average_engagement=("Engagement_Score", "mean"),
            average_job_satisfaction=("JobSatisfaction", "mean"),
            average_work_life_balance=("WorkLifeBalance", "mean"),
        )
        .reset_index()
    )

def burnout_summary(df, group_column):
    result = (
        df.groupby(group_column, dropna=False)
        .agg(
            employee_count=("Age", "size"),
            high_risk_count=(
                "Burnout_Risk_Category",
                lambda values: values.eq("High Risk").sum(),
            ),
            overtime_rate=("Overtime_Flag", "mean"),
            low_wlb_rate=("Low_WLB_Flag", "mean"),
        )
        .reset_index()
    )
    result["high_risk_pct"] = result["high_risk_count"] / result["employee_count"] * 100
    result["overtime_pct"] = result["overtime_rate"] * 100
    result["low_wlb_pct"] = result["low_wlb_rate"] * 100
    return result

def portfolio_kpis(df):
    return {
        "employee_count": int(len(df)),
        "average_engagement": float(df["Engagement_Score"].mean()),
        "low_engagement_pct": float(
            df["Engagement_Category"].eq("Low Engagement").mean() * 100
        ),
        "high_engagement_pct": float(
            df["Engagement_Category"].eq("High Engagement").mean() * 100
        ),
        "high_burnout_risk_pct": float(
            df["Burnout_Risk_Category"].eq("High Risk").mean() * 100
        ),
        "overtime_pct": float(df["Overtime_Flag"].mean() * 100),
        "work_life_balance_index": float(df["WorkLifeBalance_Index"].mean()),
        "satisfaction_stability": float(df["Satisfaction_Stability_Score"].mean()),
        "attrition_pct": float(df["Attrition"].mean() * 100),
    }
