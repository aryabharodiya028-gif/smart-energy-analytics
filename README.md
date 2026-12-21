# Smart Energy Consumption Prediction & Analytics System

A single-file Streamlit web application for exploring hourly household electricity usage, comparing five regression models, estimating consumption, screening anomalies with Isolation Forest, and managing compatible CSV datasets.

Built by **Arya Bharodiya** using Python, Streamlit, scikit-learn, and Plotly.

---

## Files in This Repository

| File | Description |
| --- | --- |
| `app.py` | Single-file Streamlit application (7 interactive pages) |
| `energy_consumption_ml_dataset.csv` | Hourly electricity dataset (`34,127` rows × `16` columns, Dec 2006 – Nov 2010) |
| `requirements.txt` | Python package dependencies |
| `Smart_Energy_Project_Report_Arya_Bharodiya.pdf` | 12-page project report with architecture, EDA, ML evaluation, UI screenshots, and test findings |

---

## Features

1. **Executive Dashboard** — Date, month, and weekday/weekend filters with KPI cards and 7 Plotly charts (daily trend, hourly load profile, day of week, monthly average, weekday vs. weekend, distribution, sub-metering).
2. **ML Model Lab** — Trains and compares 5 scikit-learn regressors on a chronological 80/20 split (`27,301` train / `6,826` test rows, no random shuffling), plots diagnostics and feature importances, and exports metrics to CSV.
3. **Energy Prediction** — 14-field validated input form using the best trained model (lowest test RMSE), with Low / Moderate / High classification based on the 33rd and 66th training percentiles and a gauge chart.
4. **Data Analytics** — 5-tab EDA view covering schema preview, missing/duplicate checks, descriptive statistics, Pearson correlation heatmap, feature histograms, box plots, and trends.
5. **Anomaly Detection** — Unsupervised Isolation Forest (`200` trees) with an adjustable contamination slider (`1%–15%`), scatter overlay, top 300 anomalies table, and CSV download.
6. **Energy Insights** — 8 auto-generated findings calculated live from the dataset (peak hours, day patterns, weekend difference, seasonal peak, dominant sub-meter, voltage stability, lag autocorrelation, and high-load hours).
7. **Data Management** — Summary and download of the original dataset, plus CSV upload with schema validation, filtering, and export without overwriting the bundled file.

---

## Quick Start

```bash
git clone https://github.com/aryabharodiya028-gif/smart-energy-analytics.git
cd smart-energy-analytics
pip install -r requirements.txt
streamlit run app.py
```

The app opens in your browser at `http://localhost:8501`.

> Keep `app.py` and `energy_consumption_ml_dataset.csv` in the same folder.

---

## Dataset Summary

- **Rows / Columns:** `34,127` hourly records × `16` columns (`0` missing values, `0` duplicates)
- **Date Range:** `2006-12-17 18:00` to `2010-11-26 20:00`
- **Target Variable:** `energy_consumption_kwh` (mean `1.0905 kWh`, median `0.8021 kWh`, max `6.5605 kWh`, total `37,215.97 kWh`)
- **Key Patterns:**
  - Peak hour on average: **20:00** (`1.898 kWh`); lowest: **04:00** (`0.443 kWh`)
  - Peak month: **December** (`1.480 kWh`); lowest: **August** (`0.573 kWh`)
  - Weekends average **18.9% higher** than weekdays (`1.231` vs `1.035 kWh`)
  - **Sub-Meter 3** accounts for **72.7%** of sub-metered Wh (`6.456 Wh` avg)
  - Supply voltage stays steady at **240.84 V** mean (CV `1.25%`)

---

## ML Benchmark Results

Chronological 80/20 split with `SimpleImputer(strategy="median")` and `StandardScaler()` fit on training data only:

| Model | Test R² | Test MAE (kWh) | Test RMSE (kWh) | Fit Time |
| --- | ---: | ---: | ---: | ---: |
| **Gradient Boosting** *(best)* | **0.999304** | **0.011485** | **0.019626** | 13.85s |
| Linear Regression | 0.999185 | 0.013388 | 0.021235 | 0.24s |
| Random Forest | 0.999129 | 0.013077 | 0.021957 | 5.48s |
| HistGradBoost | 0.999061 | 0.012801 | 0.022798 | 0.56s |
| Decision Tree | 0.998611 | 0.017573 | 0.027729 | 0.31s |

### Important Note on Accuracy
The high R² (`> 0.999`) is expected because the feature set includes concurrent electrical readings—`avg_global_intensity` alone explains **99.93%** of feature importance (`r = +0.9994` with `energy_consumption_kwh`). This app performs **concurrent regression estimation**, not true day-ahead forecasting where current and voltage would be unknown in advance.

### Anomaly Detection (Isolation Forest)
At the default **5%** contamination setting, `1,707` records are flagged as statistical outliers (mean `3.2921 kWh` vs `0.9746 kWh` for normal hours). `1,204` of those sit in the global top 5% of load—mostly winter evening peaks with slight voltage sag rather than confirmed equipment faults.

---

## Known Issues (Logged During Testing)

- **Dashboard end-date filter:** `<= pd.Timestamp(ed)` evaluates to midnight (`00:00:00`), dropping the last 20 hours of `2010-11-26` (`34,107` vs `34,127` rows). Fix: compare against end-of-day (`+ pd.Timedelta(days=1) - pd.Timedelta(seconds=1)`).
- **Sidebar model badge:** Updates on the next rerun after clicking *Train All Models* (can be fixed by calling `st.rerun()`).
- **UI styling:** Best-model highlight cells in the ML table and the prediction submit button have low contrast under the default light Streamlit theme; Plotly axis tick labels appear dim.
- **Minor copy typo:** Energy Insights pluralizes `"Thu"` as `"Thus"`.
- **Streamlit logs:** Harmless deprecation warnings for `label=""` on `st.radio`/`st.selectbox` and `use_container_width=True`.

---

## Tech Stack

- [Streamlit](https://streamlit.io/)
- [pandas](https://pandas.pydata.org/) & [NumPy](https://numpy.org/)
- [scikit-learn](https://scikit-learn.org/)
- [Plotly](https://plotly.com/python/)

*`matplotlib`, `seaborn`, and `joblib` are listed in `requirements.txt` for offline analysis and potential model persistence, though not imported directly inside `app.py`.*

---

## License & Author

Created by **Arya Bharodiya**. Full methodology, screenshots, and test verification are documented in `Smart_Energy_Project_Report_Arya_Bharodiya.pdf`.
