# AI-Powered Predictive Maintenance System
### An Intelligent Machine Failure Prediction & Industrial Health Monitoring Platform

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-red)
![Dashboard](https://img.shields.io/badge/Dashboard-Power%20BI-yellow)
![Application](https://img.shields.io/badge/Application-Streamlit-FF4B4B)
![Status](https://img.shields.io/badge/Project-In%20Development-green)

## 1. Project Overview

The AI-Powered Predictive Maintenance System is a machine learning-based industrial analytics platform designed to predict potential equipment failures before they occur.

In traditional manufacturing environments, machines are often maintained using either scheduled maintenance or reactive maintenance. Reactive maintenance involves repairing equipment after a failure has occurred, resulting in unexpected downtime, increased operational costs and production delays.

This project introduces a data-driven predictive maintenance approach that analyzes machine operating conditions, identifies abnormal patterns and estimates the probability of machine failure.

Using historical machine sensor data and machine learning algorithms, the system aims to identify potential equipment failures and provide actionable maintenance recommendations.

The platform will also include an interactive dashboard and a web-based prediction application, allowing users to monitor machine health, analyze operational parameters and make informed maintenance decisions.

**The primary objective is to transform raw industrial sensor data into actionable maintenance intelligence.**

## 2. Problem Statement

Manufacturing industries depend heavily on machinery and automated equipment for continuous production. Unexpected machine failures can lead to:

- Unplanned production downtime.
- Increased maintenance and repair expenses.
- Reduced production efficiency.
- Equipment damage and operational risks.
- Delayed manufacturing schedules.

Traditional preventive maintenance approaches do not always account for the actual operating condition of machines.

There is a need for an intelligent system that can analyze machine operating parameters, recognize failure patterns and predict potential failures using historical data.

This project addresses this problem by developing a machine learning-based predictive maintenance solution.

## 3. Project Objectives

The major objectives are:

1. Analyze industrial machine operating data to understand machine behaviour.
2. Identify relationships between temperature, rotational speed, torque and tool wear.
3. Perform exploratory data analysis to discover patterns associated with equipment failures.
4. Develop machine learning models to predict machine failure.
5. Compare multiple algorithms based on appropriate performance metrics.
6. Identify important parameters contributing to machine failure.
7. Generate machine health assessments and maintenance recommendations.
8. Develop an interactive web application for real-time-style predictions using user-entered sensor values.
9. Create a Power BI dashboard for machine performance and failure analysis.

## 4. Dataset Description

**Dataset Name:** AI4I 2020 Predictive Maintenance Dataset

**Source:** UCI Machine Learning Repository

**Dataset Link:** https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

The AI4I 2020 dataset contains 10,000 records representing industrial machine operating conditions and failure information.

It is a synthetic dataset designed to reflect predictive maintenance challenges found in real industrial environments.

### Dataset Features

| Feature | Description |
|---|---|
| UDI | Unique data identifier |
| Product ID | Unique product identifier |
| Type | Product quality category |
| Air temperature [K] | Environmental air temperature |
| Process temperature [K] | Machine process temperature |
| Rotational speed [rpm] | Machine rotational speed |
| Torque [Nm] | Machine operating torque |
| Tool wear [min] | Accumulated tool wear |
| Machine failure | Overall machine failure indicator |
| TWF | Tool Wear Failure |
| HDF | Heat Dissipation Failure |
| PWF | Power Failure |
| OSF | Overstrain Failure |
| RNF | Random Failure |

**Target Variable:** `Machine failure`

- 0 – No machine failure.
- 1 – Machine failure.

The dataset also provides individual failure-mode indicators that can be analyzed separately.

**Important:** The failure-mode indicators should not be used as input features when predicting the overall machine failure because they are directly associated with the target and would cause target leakage.

## 5. Proposed System Architecture

The proposed platform follows a structured data science and machine learning workflow.

```text
        INDUSTRIAL MACHINE DATA
                  |
                  v
          DATA COLLECTION
                  |
                  v
          DATA PREPROCESSING
                  |
                  v
       EXPLORATORY DATA ANALYSIS
                  |
                  v
          FEATURE ENGINEERING
                  |
                  v
         MACHINE LEARNING
                  |
          +-------+-------+
          |               |
          v               v
    MODEL TRAINING    MODEL EVALUATION
          |               |
          +-------+-------+
                  |
                  v
         BEST MODEL SELECTION
                  |
                  v
        FAILURE PREDICTION
                  |
          +-------+-------+
          |               |
          v               v
     STREAMLIT APP    POWER BI DASHBOARD
          |               |
          v               v
    HEALTH ASSESSMENT  BUSINESS INSIGHTS
          |               |
          +-------+-------+
                  |
                  v
       MAINTENANCE DECISIONS
```

## 6. Methodology

### Phase 1: Data Collection

- Download the AI4I 2020 dataset.
- Load the dataset using Pandas.
- Understand the dataset structure, features and target variable.
- Examine the number of records and data types.

### Phase 2: Data Preprocessing

Perform the following preprocessing operations:

- Handle missing values, if present.
- Identify and handle duplicate records.
- Check for inconsistent data.
- Remove irrelevant identifiers such as UDI and Product ID.
- Encode categorical variables.
- Scale numerical features where required by the selected algorithm.
- Separate independent and dependent variables.

### Phase 3: Exploratory Data Analysis (EDA)

Analyze the dataset to identify important relationships and failure patterns.

Planned visualizations:

- Machine failure distribution.
- Failure percentage by product type.
- Air temperature vs. process temperature.
- Rotational speed vs. torque.
- Tool wear distribution.
- Correlation heatmap.
- Failure patterns across different operating conditions.
- Individual machine failure-mode analysis.

### Phase 4: Feature Engineering

Create meaningful input features from existing machine operating parameters.

Potential features include:

- Temperature difference.
- Temperature-related operating indicators.
- Torque and rotational speed relationships.
- Tool wear categories.
- Combined operating-condition indicators.

Feature engineering will be evaluated carefully to avoid introducing target leakage.

### Phase 5: Machine Learning Model Development

The following algorithms will be implemented and compared:

| Algorithm | Purpose |
|---|---|
| Logistic Regression | Baseline classification |
| Decision Tree | Rule-based failure prediction |
| Random Forest | Ensemble classification |
| XGBoost | Advanced gradient boosting |
| Support Vector Machine | Classification using decision boundaries |

The objective is to identify a model that provides reliable failure detection while minimizing false negatives.

### Phase 6: Model Evaluation

The trained models will be evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- ROC-AUC
- Precision-Recall AUC

Since machine failure records are significantly fewer than normal operating records, accuracy alone will not be considered sufficient.

**Recall and precision will receive particular attention**, because failing to identify a machine that is about to fail can have significant operational consequences.

### Phase 7: Explainable AI

The system will incorporate model explainability to understand why a machine is classified as potentially failing.

Planned techniques:

- Feature importance analysis.
- SHAP (SHapley Additive exPlanations).
- Individual prediction explanations.

This will help users understand which operating parameters contribute most to the predicted risk.

### Phase 8: Prediction Application

A Streamlit-based application will allow users to enter machine operating parameters and obtain a prediction.

Input parameters:

- Air temperature.
- Process temperature.
- Rotational speed.
- Torque.
- Tool wear.
- Product type.

Expected outputs:

- Predicted machine failure status.
- Estimated failure probability.
- Machine risk category.
- Important contributing parameters.
- Suggested maintenance action.

The probability will be treated as a model-estimated risk score, not a guaranteed probability of failure within a specific time period.

### Phase 9: Power BI Dashboard

An interactive Power BI dashboard will provide an overview of industrial machine performance.

Planned dashboard sections:

**1. Machine Overview**
- Total machines/records analyzed.
- Normal vs. failure records.
- Overall failure rate.
- Product category distribution.

**2. Failure Analysis**
- Failure distribution by type.
- Failure-mode analysis.
- Failure trends across operating conditions.

**3. Machine Performance**
- Temperature analysis.
- Rotational speed analysis.
- Torque analysis.
- Tool wear analysis.

**4. Maintenance Insights**
- High-risk operating conditions.
- Important failure indicators.
- Machine risk distribution.
- Maintenance priority recommendations.

## 7. Expected System Features

The completed project is expected to provide:

1. Automated machine failure prediction.
2. Machine operating-condition analysis.
3. Machine failure probability scoring.
4. Failure risk categorization.
5. Feature importance visualization.
6. Explainable machine learning predictions.
7. Interactive web-based prediction interface.
8. Power BI-based industrial analytics dashboard.
9. Data-driven maintenance recommendations.

## 8. Technology Stack

| Technology | Application |
|---|---|
| Python | Core programming |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine learning |
| XGBoost | Advanced classification |
| SHAP | Model explainability |
| SQL / MySQL | Data storage and querying |
| Streamlit | Web application |
| Power BI | Business intelligence dashboard |
| Jupyter Notebook | Model development and experimentation |
| Git & GitHub | Version control |

## 9. Project Folder Structure

The repository will follow a modular structure for better organization and maintainability.

```text
AI-Predictive-Maintenance/
│
├── dataset/
│   └── ai4i2020.csv
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_model_training.ipynb
│   └── 05_model_evaluation.ipynb
│
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   ├── predict.py
│   └── evaluation.py
│
├── models/
│   └── best_model.pkl
│
├── dashboard/
│   └── predictive_maintenance.pbix
│
├── app/
│   └── app.py
│
├── reports/
│   ├── visualizations/
│   └── model_results/
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 10. Installation and Setup

### Prerequisites

Ensure that the following are installed:

- Python 3.10 or later.
- Jupyter Notebook or VS Code.
- Git.
- Power BI Desktop (for dashboard development).

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/AI-Predictive-Maintenance.git
```

### Step 2: Navigate to the Project Directory

```bash
cd AI-Predictive-Maintenance
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment on Windows:

```bash
venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Download the Dataset

Download the AI4I 2020 Predictive Maintenance Dataset from the UCI repository and place the CSV file inside the `dataset/` directory.

### Step 6: Run the Application

```bash
streamlit run app/app.py
```

## 11. Expected Outcomes

The project aims to deliver an intelligent predictive maintenance platform capable of:

- Identifying machine operating patterns associated with failure.
- Predicting machine failure using trained classification models.
- Comparing multiple machine learning algorithms.
- Identifying important machine failure indicators.
- Providing understandable machine risk assessments.
- Supporting maintenance planning through interactive visualizations.

The final model performance will be reported using actual experimental results rather than assumed accuracy values.

## 12. Industry Applications

The proposed system has potential applications in:

- Automotive manufacturing.
- Electronics manufacturing.
- Industrial automation.
- Heavy machinery.
- Production and assembly lines.
- Industrial equipment monitoring.
- Smart factories and Industry 4.0 environments.

## 13. Future Enhancements

The project can be extended into a more advanced industrial monitoring platform through:

1. **IoT Integration:** Connect ESP32 or industrial sensors to collect live machine operating data.
2. **Real-Time Monitoring:** Continuously monitor machine temperature, vibration and rotational speed.
3. **Automated Alerts:** Generate notifications when machine risk exceeds a defined threshold.
4. **Remaining Useful Life (RUL):** Develop a separate regression model to estimate the remaining operating life of equipment using an appropriate RUL-labelled dataset.
5. **Cloud Deployment:** Deploy the prediction application for remote machine monitoring.
6. **Digital Twin Integration:** Develop a virtual representation of machine operating conditions.
7. **Advanced Anomaly Detection:** Identify unusual machine behaviour using unsupervised learning techniques.

## 14. Project Limitations

- The AI4I dataset is synthetic and does not represent direct measurements from a live manufacturing facility.
- The dataset contains a limited set of machine operating parameters.
- Predictions are dependent on the quality and distribution of the training data.
- Model-estimated failure risk does not establish the exact time remaining before a machine failure.
- Real-world deployment requires validation using actual industrial sensor data.

## 15. Conclusion

The AI-Powered Predictive Maintenance System demonstrates how machine learning and data analytics can support smarter industrial maintenance decisions.

By combining data preprocessing, exploratory analysis, machine learning, explainable AI and interactive dashboards, the project aims to provide a comprehensive solution for industrial machine failure prediction.

The system bridges the gap between traditional maintenance practices and intelligent, data-driven industrial operations.

Ultimately, the project demonstrates the practical application of Data Science in manufacturing environments and provides a foundation for future development in Industrial IoT, smart factories and Industry 4.0.

---

## 16. References

1. UCI Machine Learning Repository – AI4I 2020 Predictive Maintenance Dataset: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset
2. Scikit-learn Documentation: https://scikit-learn.org/
3. XGBoost Documentation: https://xgboost.readthedocs.io/
4. Streamlit Documentation: https://docs.streamlit.io/
5. SHAP Documentation: https://shap.readthedocs.io/
6. Microsoft Power BI Documentation: https://learn.microsoft.com/en-us/power-bi/

---

**Project Category:** Data Science | Machine Learning | Industrial Analytics | Predictive Maintenance

**Project Status:** In Development

**Developed using:** Python, Machine Learning, SQL, Streamlit and Power BI.
