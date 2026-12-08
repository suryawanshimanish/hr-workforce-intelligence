# HR Workforce Intelligence
### Employee Engagement, Burnout-Risk Screening & Workforce Analytics

An interactive HR analytics project designed to explore employee engagement, satisfaction, workload exposure, career progression and attrition patterns through Python, Jupyter Notebook, Streamlit and Plotly.

The project combines a structured analytical workflow with an executive-facing dashboard to support data-informed workforce decisions.

---

## Project Overview

HR teams need a clear understanding of workforce engagement, employee experience and potential workload-related risks.

This project analyses employee-level HR data to:

- Measure employee engagement using multiple satisfaction dimensions.
- Identify workforce segments with higher burnout-screening scores.
- Explore overtime and work-life balance patterns.
- Compare engagement and risk indicators across departments.
- Analyse career stages, job levels and tenure.
- Examine observed attrition patterns.
- Present findings through an interactive HR intelligence dashboard.

## Dashboard Features

- **Executive Overview:** Workforce KPIs, engagement and burnout-screening indicators.
- **Dynamic Filters:** Filter by department, job role, overtime, tenure, age, job level and attrition.
- **Interactive Visualisations:** Plotly charts for workforce comparisons and distributions.
- **Department Intelligence:** Compare engagement, overtime, work-life balance and risk indicators.
- **Leadership Actions:** Department-level action priorities and downloadable action register.
- **Workforce Segmentation:** Explore patterns across roles, tenure groups and job levels.
- **Executive Reporting:** Generate a filter-aware briefing and export the current analysis.

## Technology Stack

| Area | Tools |
|---|---|
| Programming | Python |
| Data manipulation | Pandas, NumPy |
| Statistical analysis | SciPy |
| Data visualisation | Matplotlib, Seaborn, Plotly |
| Interactive dashboard | Streamlit |
| Analysis environment | Jupyter Notebook |
| Data storage | CSV |

## Project Structure

```text
hr-workforce-intelligence/
│
├── dashboard/
│   ├── __init__.py
│   ├── analytics.py
│   └── app.py
│
├── data/
│   ├── raw/
│   │   └── Palo Alto Networks.csv
│   └── processed/
│       ├── hr_cleaned.csv
│       └── hr_analytics.csv
│
├── notebooks/
│   ├── 01_Data_Understanding.ipynb
│   ├── 02_Data_Cleaning_Preprocessing.ipynb
│   ├── 03_Exploratory_Data_Analysis.ipynb
│   ├── 04_Engagement_Index_Analysis.ipynb
│   ├── 05_Burnout_Risk_Analysis.ipynb
│   ├── 06_Career_Stage_Analysis.ipynb
│   └── 07_Attrition_And_Final_Insights.ipynb
│
├── outputs/
│   └── tables/
│
├── reports/
│   └── generated/
│
├── DASHBOARD_RUN_GUIDE.md
├── NOTEBOOK_RUN_GUIDE.md
├── README.md
└── requirements.txt
```

## Analytical Methodology

### 1. Employee Engagement Index

An equal-weight composite score based on four dimensions:

- Job Involvement
- Job Satisfaction
- Environment Satisfaction
- Relationship Satisfaction

The average rating is rescaled from the original 1–4 scale to a 0–100 index.

### 2. Burnout-Risk Screening

An exploratory screening indicator based on:

- Overtime status.
- Work-life balance rating.

The two indicators are combined into a simple 0–2 score:

| Score | Classification |
|---:|---|
| 0 | Low |
| 1 | Medium |
| 2 | High |

This is a descriptive screening proxy, not a clinical burnout diagnosis or validated psychological assessment.

### 3. Workforce Analysis

Additional analysis includes:

- Department-level engagement and risk comparison.
- Overtime prevalence.
- Work-life balance patterns.
- Career-stage analysis.
- Job-level and tenure comparisons.
- Observed attrition analysis.

## Dataset Information

The supplied dataset contains **1,470 records and 31 columns**.

The file name refers to Palo Alto Networks, but the dataset itself does not independently establish that these records represent actual Palo Alto Networks employees. Results should therefore be interpreted as findings from the supplied HR case-study dataset, not verified internal company statistics.

The dataset does not contain manager identifiers or survey timestamps. Consequently, this project does not claim individual manager accountability, named employee risk alerts or longitudinal workforce predictions.

## Installation and Local Setup

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/hr-workforce-intelligence.git
cd hr-workforce-intelligence
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

Activate it on macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run the Streamlit Dashboard

From the repository root:

```bash
python -m streamlit run dashboard/app.py
```

Open the local URL displayed in your terminal, usually:

```text
http://localhost:8501
```

## Run the Jupyter Notebooks

Start Jupyter:

```bash
jupyter lab
```

Execute notebooks in numerical order, from `01_Data_Understanding.ipynb` through `07_Attrition_And_Final_Insights.ipynb`.

The notebooks contain the data profiling, preprocessing, exploratory analysis, engagement analysis, burnout screening and final insights.

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. Visit [Streamlit Community Cloud](https://share.streamlit.io/).
3. Sign in using GitHub.
4. Select **Create app**.
5. Choose the repository and `main` branch.
6. Set the main file path to:

   `dashboard/app.py`

7. Select the Python version compatible with your local environment.
8. Click **Deploy**.

The application will be published at a Streamlit URL. Subsequent GitHub pushes can trigger application updates.

## Responsible Use and Limitations

- Engagement and burnout-screening scores are descriptive indicators.
- A high screening score should not be treated as a medical or psychological diagnosis.
- Observed relationships do not establish causation.
- The dataset is cross-sectional and does not support time-based trend analysis.
- Department-level recommendations are not individual performance evaluations.
- Verify dataset provenance and redistribution permissions before publishing.

## Future Enhancements

- Longitudinal employee engagement monitoring.
- Verified manager-level reporting.
- Survey-cycle comparisons.
- More comprehensive workload and wellbeing indicators.
- Validated predictive modelling, subject to suitable data and governance.
- Role-based access and secure integration with organisational HR systems.

---

## Author

**Manish Suryawanshi**

GitHub: [https://github.com/suryawanshimanish](https://github.com/suryawanshimanish)

---

*This project is intended for educational, analytical and workforce decision-support purposes. It should not be used as the sole basis for employment decisions.*