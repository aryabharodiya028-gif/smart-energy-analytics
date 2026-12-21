# ⚡ Smart Energy Consumption Prediction & Analytics System

An interactive Machine Learning-powered web application built with **Python and Streamlit** to analyze electricity consumption, predict future energy usage, compare ML models, and detect unusual consumption patterns.

## 📌 Project Overview

The **Smart Energy Consumption Prediction & Analytics System** is designed to transform electricity consumption data into meaningful insights using Machine Learning.

The application helps users understand energy usage patterns, estimate electricity consumption, identify unusual usage behavior, and explore data-driven energy management insights through an interactive dashboard.

## 🎯 Objectives

- Analyze historical electricity consumption patterns.
- Predict electricity consumption using Machine Learning.
- Compare multiple regression algorithms.
- Detect unusual electricity consumption patterns.
- Visualize energy usage through interactive charts.
- Generate useful insights for better energy management.

## ✨ Key Features

### 1. Executive Dashboard
- Electricity consumption overview.
- Important energy statistics.
- Interactive consumption visualizations.

### 2. Energy Prediction
- Predict energy consumption in kWh.
- Use trained ML models for estimation.
- Explore consumption-related input features.

### 3. ML Model Lab
Compare five Machine Learning regression algorithms:
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor
- HistGradientBoosting Regressor

Evaluate models using:
- R² Score
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)

### 4. Data Analytics
- Explore hourly and daily consumption patterns.
- Analyze electricity usage trends.
- Visualize consumption-related variables.

### 5. Anomaly Detection
- Uses Isolation Forest.
- Identifies unusual energy consumption patterns.
- Helps highlight potentially abnormal usage.

### 6. Energy Insights
- Provides analytical observations.
- Highlights consumption patterns.
- Supports energy management decisions.

### 7. Data Management
- Explore and manage the application's dataset.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend / UI | Streamlit |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Data Visualization | Plotly |
| Development Environment | VS Code |

## 📂 Project Structure

```text
smart-energy-analytics/
│
├── app.py
├── energy_consumption_ml_dataset.csv
├── requirements.txt
├── Smart_Energy_Project_Report_Arya_Bharodiya.pdf
├── .gitignore
└── README.md
```

## 📊 Dataset Information

**Dataset:** `energy_consumption_ml_dataset.csv`

The dataset contains electricity consumption information and engineered features used for Machine Learning.

Important features include:
- Timestamp
- Hour, day, day of week and month
- Weekend indicator
- Previous hour consumption
- Previous 24-hour consumption
- Rolling average consumption
- Reactive power
- Voltage
- Global intensity
- Sub-metering values

**Target Variable:** `energy_consumption_kwh`

## ⚙️ Installation and Setup

Follow these steps to run the project locally.

### Step 1: Clone the Repository

```bash
git clone https://github.com/aryabharodiya028-gif/smart-energy-analytics.git
```

### Step 2: Open the Project Folder

```bash
cd smart-energy-analytics
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser, usually at:

```text
http://localhost:8501
```

## 📈 Machine Learning Workflow

1. Load the electricity consumption dataset.
2. Perform data preprocessing.
3. Prepare input features and target variables.
4. Train multiple regression models.
5. Evaluate model performance.
6. Identify the best-performing model.
7. Generate energy consumption predictions.
8. Detect anomalies using Isolation Forest.
9. Display results through interactive visualizations.

## 🎓 Project Outcomes

- Practical implementation of Machine Learning algorithms.
- Understanding of electricity consumption patterns.
- Comparison of regression model performance.
- Application of anomaly detection techniques.
- Development of an interactive data analytics dashboard.

## 👩‍💻 Author

**Arya Bharodiya**

GitHub: [@aryabharodiya028-gif](https://github.com/aryabharodiya028-gif)

Project Repository: [Smart Energy Analytics](https://github.com/aryabharodiya028-gif/smart-energy-analytics)

---

**Built with Python, Machine Learning, and Streamlit.**

*Turning electricity consumption data into intelligent energy insights.* ⚡
