# Predicting Loan Defaults in P2P Lending: The Limits of Predictability

A machine learning analysis of 1.27 million Lending Club loans (2007–2018) exploring whether borrower characteristics can reliably predict loan defaults — and what happens when the answer is "not really."

**Course:** MISM 6200 – Introduction to Business Analytics | Northeastern University  
**Professor:** Christoph Riedl

---

## Research Question

Can machine learning models predict which P2P loans will default using borrower and loan characteristics available at origination? And if so, can those predictions translate into a profitable investment strategy?

## Key Findings

- **Both XGBoost and Logistic Regression converge to AUC ≈ 0.71** — suggesting a hard ceiling on predictability from borrower-level features alone
- **Interest rate dominates** feature importance at ~35%, followed by loan term (9%) and FICO score (7%). Lending Club's own pricing already captures most of the available signal
- **Purged K-Fold CV** with embargo confirms minimal look-ahead bias (0.44%, p = 0.65), validating that results are temporally robust
- **No investment strategy beats the market**: all threshold-based portfolio strategies yielded negative average returns (-2.3% to -2.6%), though the model could have avoided ~$7.3M in losses through selective rejection

## Dataset

**Source:** [Lending Club Loan Data](https://www.kaggle.com/datasets/wordsforthewise/lending-club) (2007–2018 Q4)  
**Size:** ~2.2M loans, filtered to ~1.27M completed loans with known outcomes  
**Features:** 135 borrower and loan characteristics including FICO scores, income, DTI, employment length, loan grade, and more

> ⚠️ The raw dataset (~1.7 GB) is too large for GitHub. Download it from Kaggle and place it as `accepted_2007_to_2018Q4.csv` in the project root or update the file path in the scripts.

## Methods

| Model | Purpose | Result |
|-------|---------|--------|
| XGBoost (binary classification) | Default prediction | AUC = 0.71, Accuracy ~65% |
| Logistic Regression | Baseline / interpretability | AUC = 0.71, virtually identical |
| Purged K-Fold CV with Embargo | Temporal validation | Confirmed no look-ahead bias |
| Threshold Optimization | Portfolio strategy | Best threshold still yields negative returns |

## Project Structure

```
├── src/
│   ├── lending_dashboard.R          # Main script: data prep → modeling → Shiny dashboard
│   ├── Proj_Len_club.R              # Earlier version / development script
│   ├── purged_kfold_analysis.R      # Purged K-Fold CV implementation
│   └── Purged_KF.R                  # K-Fold CV (alternate version)
├── results/
│   └── purged_kfold_results.RData   # Pre-computed CV results
├── docs/
│   ├── Presentation_3.pptx          # 5-min executive presentation
│   ├── EXECUTIVE_SUMMARY.docx       # 1-page executive report
│   └── PROJECT.pdf                  # Assignment specification
├── .gitignore
└── README.md
```

## How to Run

### Prerequisites

```r
install.packages(c(
  "dplyr", "readr", "lubridate", "ggplot2",
  "xgboost", "pROC", "caret",
  "shiny", "shinydashboard", "plotly", "DT", "reshape2"
))
```

### Steps

1. **Download the data** from [Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club) and place the CSV in your working directory
2. **Run purged K-Fold CV** (optional, takes time — pre-computed results included):
   ```r
   source("src/purged_kfold_analysis.R")
   ```
3. **Run the main dashboard**:
   ```r
   source("src/lending_dashboard.R")
   ```
   This will train models, run analysis, and launch an interactive Shiny dashboard.

## Interactive Dashboard

The Shiny dashboard includes:
- **Model Performance**: ROC curves, confusion matrices, XGBoost vs. Logistic Regression comparison
- **Feature Importance**: What actually drives default prediction
- **Purged K-Fold Results**: Temporal CV showing bias analysis
- **Threshold Analysis**: How different risk thresholds affect portfolio returns
- **Portfolio Simulator**: Test investment strategies with the model's predictions

## Technical Highlights

- **Temporal integrity**: Purged K-Fold CV with embargo periods prevents information leakage across time — critical for financial time series
- **Leakage prevention**: `realized_annual_return` explicitly removed from logistic regression features to avoid using post-outcome data
- **Class imbalance handling**: `scale_pos_weight` used in XGBoost to handle the ~80/20 class split
- **The "interesting negative result"**: The convergence of two very different models to the same AUC ceiling is itself the finding — it suggests the predictability barrier is in the data, not the algorithm

## Built With

R | XGBoost | Shiny | Plotly | pROC
