<div align="center">

# 🎓 Jamboree Education — Linear Regression

### Predicting Graduate Admission Chances to IVY League Colleges

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org)
[![Pandas](https://img.shields.io/badge/Pandas-Data_Analysis-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![Statsmodels](https://img.shields.io/badge/Statsmodels-OLS%2FVIF-4B8BBE?style=for-the-badge)](https://www.statsmodels.org)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

*Building a robust Linear Regression model to estimate graduate admission probability — with full assumption testing (VIF, residuals, homoscedasticity, normality).*

---


**Live Streamlit App:** [https://pritampalit-official-jamboree-linear-regression-app-tmer9u.streamlit.app/](https://pritampalit-official-jamboree-linear-regression-app-tmer9u.streamlit.app/)
</div>

## 📑 Table of Contents

- [Problem Statement](#-problem-statement)
- [Dataset Description](#-dataset-description)
- [Exploratory Data Analysis](#-exploratory-data-analysis)
- [Data Preprocessing](#-data-preprocessing)
- [Model Building](#-model-building)
- [Assumption Testing](#-assumption-testing)
- [Model Performance](#-model-performance)
- [Insights & Recommendations](#-insights--recommendations)
- [Tools & Technologies](#-tools--technologies)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Author](#-author)

---

## 🎯 Problem Statement

**Jamboree** has helped thousands of students make it to top colleges abroad with their unique problem-solving methods for GMAT, GRE, and SAT.

**Objective:** Build a feature on Jamboree's website where students can estimate their **probability of getting into an IVY League college** based on their academic profile. The analysis identifies which factors are most important in graduate admissions and how they interrelate.

---

## 📊 Dataset Description

| Column | Description | Range |
|--------|------------|-------|
| `GRE Score` | GRE exam score | 0 – 340 |
| `TOEFL Score` | TOEFL exam score | 0 – 120 |
| `University Rating` | Rating of the undergraduate university | 1 – 5 |
| `SOP` | Statement of Purpose strength | 1.0 – 5.0 |
| `LOR` | Letter of Recommendation strength | 1.0 – 5.0 |
| `CGPA` | Undergraduate GPA | 0 – 10 |
| `Research` | Research experience (binary) | 0 or 1 |
| `Chance of Admit` | **Target** — Admission probability | 0 – 1 |

| Metric | Value |
|--------|-------|
| **Total Records** | 500 |
| **Features** | 7 (+ 1 target) |
| **Missing Values** | 0 |
| **Duplicates** | 0 |

---

## 🔍 Exploratory Data Analysis

### Univariate Analysis
- Distribution plots (histograms + KDE) for all continuous variables
- Count plots for categorical variables (University Rating, Research)

### Bivariate Analysis
- **CGPA vs Chance of Admit** — Strongest positive correlation
- **GRE Score vs Chance of Admit** — Strong positive relationship
- **TOEFL Score vs Chance of Admit** — Strong positive relationship
- **Research** — Students with research experience have significantly higher admission chances

### Correlation Heatmap
All features positively correlated with admission chance. CGPA, GRE, and TOEFL are the top 3 predictors.

---

## 🔧 Data Preprocessing

| Step | Details |
|------|---------|
| **Drop ID** | Removed `Serial No.` — not a predictor |
| **Missing Values** | None detected |
| **Duplicates** | Checked and removed |
| **Outlier Treatment** | IQR-based capping on continuous features |
| **Train-Test Split** | 70% Train, 30% Test |

---

## 🧠 Model Building

### Models Trained

| Model | Description |
|-------|------------|
| **OLS (Statsmodels)** | Full statistical summary with p-values, R², coefficients |
| **Linear Regression (sklearn)** | Standard implementation |
| **Ridge Regression** | L2 regularization to handle multicollinearity |
| **Lasso Regression** | L1 regularization for feature selection |

---

## ✅ Assumption Testing (50 Points)

### 1. Multicollinearity — VIF Score

| Check | Result |
|-------|--------|
| Initial VIF | Calculated for all features |
| High-VIF features | Dropped iteratively until all VIF < 5 |
| Final model | Only low-VIF features retained |

### 2. Mean of Residuals ≈ 0 ✅
Verified that the mean of residuals is practically zero.

### 3. Linearity of Variables ✅
Residual vs fitted plot shows **no systematic pattern** — random scatter confirms linearity.

### 4. Homoscedasticity ✅
Goldfeld-Quandt test applied. Residuals show approximately constant variance.

### 5. Normality of Residuals ✅
- Histogram of residuals → approximately bell-shaped
- Q-Q plot → points closely follow the diagonal
- Shapiro-Wilk test applied

---

## 📈 Model Performance

| Metric | Train | Test |
|--------|-------|------|
| **MAE** | Reported | Reported |
| **RMSE** | Reported | Reported |
| **R²** | Reported | Reported |
| **Adjusted R²** | Reported | Reported |

No significant overfitting — train and test R² scores are close.

---

## 💡 Insights & Recommendations

### Key Predictors (by significance)
1. **CGPA** — Strongest predictor of admission chances
2. **GRE Score** — Second most important factor
3. **TOEFL Score** — Third most important
4. **Research Experience** — Significant positive impact
5. **LOR / SOP** — Moderate impact

### Recommendations for Students
| # | Recommendation |
|---|---------------|
| 1 | **Prioritize CGPA** — highest impact on admission chances |
| 2 | **Aim for GRE 320+** and **TOEFL 110+** for competitive applications |
| 3 | **Gain research experience** — clear advantage for admission |
| 4 | **Invest in strong SOP and LOR** — meaningful differentiation |

### Recommendations for Jamboree
| # | Recommendation |
|---|---------------|
| 1 | **Deploy the model** on the website as an admission predictor tool |
| 2 | **Focus coaching on GRE** — high impact and coachable |
| 3 | **Add more data sources** — interview scores, work experience, publications |
| 4 | **Track prediction accuracy** — collect feedback from students on actual admissions |

---

## 🛠️ Tools & Technologies

| Category | Tools |
|----------|-------|
| **Language** | Python 3.11 |
| **Data Analysis** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn |
| **Modeling** | Statsmodels (OLS), scikit-learn (Linear, Ridge, Lasso) |
| **Statistical Tests** | VIF, Goldfeld-Quandt, Shapiro-Wilk |
| **Notebook** | Jupyter Notebook |

---

## 📁 Project Structure

```
Jamboree-Linear-Regression/
│
├── 📓 Jamboree_Linear_Regression.ipynb   # Main analysis notebook
├── 📄 Jamboree_Linear_Regression.py      # Python script version
├── 📋 requirements.txt                   # Dependencies
├── 📝 README.md                          # This file
├── 🚫 .gitignore
│
├── 📂 data/
│   └── jamboree_admission.csv            # Dataset (500 records)
│
└── 📂 images/                            # Saved visualizations
```

---

## 🚀 Getting Started

```bash
# Clone the repository
git clone https://github.com/PritamPalit-official/Jamboree-Linear-Regression.git
cd Jamboree-Linear-Regression

# Install dependencies
pip install -r requirements.txt

# Run the notebook
jupyter notebook Jamboree_Linear_Regression.ipynb
```

---

## 🛠️ Development & Testing

To maintain production-ready code quality, this repository includes dev dependencies, unit testing configurations, and automated CI pipelines:

### 📦 Setup Developer Dependencies
Install the required development and testing packages:
```bash
pip install -r requirements-dev.txt
```

### 🧪 Run Unit Tests Locally
Run the test suite using Python's built-in `unittest` runner:
```bash
python -m unittest discover -s tests -p "test_*.py"
```

### ⚙️ Continuous Integration (CI)
A GitHub Actions workflow is configured in `.github/workflows/ci.yml`. On every `push` and `pull_request` to the repository, it automatically:
1. Provisions an Ubuntu runner with Python 3.10.
2. Installs dependencies from both `requirements.txt` and `requirements-dev.txt`.
3. Runs the test suite to verify code integrity and prevent regressions.

---

## 👤 Author

<div align="center">

**Pritam Palit**

*Data Analyst | Predictive Modeling | Business Intelligence*

[![GitHub](https://img.shields.io/badge/GitHub-PritamPalit--official-181717?style=for-the-badge&logo=github)](https://github.com/PritamPalit-official)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Pritam_Palit-0A66C2?style=for-the-badge&logo=linkedin)](https://www.linkedin.com/in/pritam-palit-77b2071b4/)

</div>

---

<div align="center">
⭐ **If you found this project helpful, please give it a star!** ⭐
</div>
