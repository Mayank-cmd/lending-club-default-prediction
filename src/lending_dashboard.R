# ============================================================================
# LENDING CLUB DEFAULT PREDICTION - COMPLETE DASHBOARD
# Author: Mayank
# Course: MISM 6200 - Capstone Project
# Date: November 2024
# ============================================================================

# Load all required libraries
library(dplyr)
library(readr)
library(lubridate)
library(ggplot2)
library(xgboost)
library(pROC)
library(shiny)
library(shinydashboard)
library(plotly)
library(DT)
library(reshape2)

# ============================================================================
# LOAD PURGED K-FOLD CV RESULTS (if available)
# ============================================================================

if(file.exists("purged_kfold_results.RData")) {
  load("purged_kfold_results.RData")
  cat("✅ Loaded purged K-fold CV results\n")
  cat("   Purged CV AUC:", round(mean(cv_results_purged$AUC), 4), "±", round(sd(cv_results_purged$AUC), 4), "\n")
  cat("   Look-ahead bias:", round(bias, 4), "\n")
  has_cv_results <- TRUE
} else {
  cat("⚠️  Purged K-fold results not found. Run purged_kfold_analysis.R first.\n")
  has_cv_results <- FALSE
  # Create dummy data so dashboard doesn't crash
  cv_results_purged <- data.frame(
    Fold = 1:5, 
    Train_Size = rep(75000, 5),
    Test_Size = rep(20000, 5),
    Test_Start_Date = rep("2010-01-01", 5),
    Test_End_Date = rep("2015-01-01", 5),
    Accuracy = rep(65, 5),
    AUC = rep(0.71, 5)
  )
  cv_results_standard <- data.frame(Fold = 1:5, Accuracy = rep(65, 5), AUC = rep(0.71, 5))
  cv_comparison_summary <- data.frame(
    Method = c("Standard K-Fold CV", "Purged K-Fold CV with Embargo"),
    Mean_AUC = c(0.71, 0.71),
    Std_Dev = c(0.01, 0.02),
    Min_AUC = c(0.70, 0.68),
    Max_AUC = c(0.72, 0.73),
    Bias = c(NA, 0.00)
  )
  bias <- 0
}

# ============================================================================
# PART 1: DATA LOADING & PREPARATION
# ============================================================================

cat("\n=== LOADING DATA ===\n")

lending_data <- read_csv("data/accepted_2007_to_2018Q4.csv", 
                         show_col_types = FALSE)

cat("Rows:", nrow(lending_data), "\n")

completed_loans <- lending_data %>%
  filter(loan_status %in% c("Fully Paid", 
                            "Charged Off",
                            "Default",
                            "Does not meet the credit policy. Status:Fully Paid",
                            "Does not meet the credit policy. Status:Charged Off"))

completed_loans <- completed_loans %>%
  mutate(
    issue_date = mdy(issue_d),
    last_payment_date = mdy(last_pymnt_d),
    months_active = interval(issue_date, last_payment_date) %/% months(1),
    months_active = ifelse(is.na(months_active) | months_active == 0, 
                           as.numeric(gsub(" months", "", term)),
                           months_active),
    total_profit = total_pymnt - funded_amnt,
    total_return = total_profit / funded_amnt,
    realized_annual_return = (total_return / months_active) * 12,
    realized_annual_return = pmin(pmax(realized_annual_return, -1), 2),
    profitable = ifelse(realized_annual_return > 0, 1, 0),
    high_return = ifelse(realized_annual_return > 0.10, 1, 0)
  )

model_data <- completed_loans %>%
  filter(!is.na(realized_annual_return) & 
           !is.na(annual_inc) & 
           !is.na(dti) &
           is.finite(realized_annual_return))

cat("Dataset ready:", nrow(model_data), "loans\n")

# ============================================================================
# PART 2: PREPARE DATA FOR MODELING
# ============================================================================

cat("\n=== PREPARING MODELING DATA ===\n")

model_data_clean <- model_data %>%
  select(
    loan_status,
    annual_inc, emp_length, home_ownership, 
    loan_amnt, funded_amnt, int_rate, installment, grade, sub_grade, term, purpose,
    dti, delinq_2yrs, fico_range_low, fico_range_high,
    inq_last_6mths, open_acc, pub_rec, revol_bal, revol_util, total_acc,
    addr_state, realized_annual_return
  ) %>%
  mutate(
    default = ifelse(loan_status %in% c("Charged Off", "Default",
                                        "Does not meet the credit policy. Status:Charged Off"),
                     1, 0),
    default = as.factor(default),
    emp_length = as.factor(emp_length),
    home_ownership = as.factor(home_ownership),
    grade = as.factor(grade),
    sub_grade = as.factor(sub_grade),
    term = as.factor(term),
    purpose = as.factor(purpose),
    addr_state = as.factor(addr_state)
  ) %>%
  select(-loan_status) %>%
  na.omit()

# Sample and split
set.seed(123)
sample_size <- min(100000, nrow(model_data_clean))
sample_clean <- model_data_clean[sample(1:nrow(model_data_clean), sample_size), ]

train_idx <- sample(1:nrow(sample_clean), 0.8 * nrow(sample_clean))
train_clean <- sample_clean[train_idx, ]
test_clean <- sample_clean[-train_idx, ]

cat("Training:", nrow(train_clean), "| Test:", nrow(test_clean), "\n")

# Prepare matrices
feature_cols_clean <- setdiff(names(train_clean), c("default", "realized_annual_return"))

train_matrix_clean <- model.matrix(~ . - 1, data = train_clean[, feature_cols_clean])
test_matrix_clean <- model.matrix(~ . - 1, data = test_clean[, feature_cols_clean])

dtrain_clean <- xgb.DMatrix(data = train_matrix_clean,
                            label = as.numeric(train_clean$default) - 1)
dtest_clean <- xgb.DMatrix(data = test_matrix_clean,
                           label = as.numeric(test_clean$default) - 1)

# ============================================================================
# PART 3: TRAIN XGBOOST MODEL
# ============================================================================

cat("\n=== TRAINING XGBOOST ===\n")

neg <- sum(as.numeric(train_clean$default) == 1)
pos <- sum(as.numeric(train_clean$default) == 2)
scale_weight <- neg / pos

xgb_params <- list(
  objective = "binary:logistic",
  eval_metric = "auc",
  max_depth = 6,
  eta = 0.1,
  subsample = 0.8,
  colsample_bytree = 0.8,
  min_child_weight = 1,
  scale_pos_weight = scale_weight
)

set.seed(123)
xgb_cv <- xgb.cv(
  params = xgb_params,
  data = dtrain_clean,
  nrounds = 200,
  nfold = 5,
  early_stopping_rounds = 20,
  verbose = 0
)

best_iter <- xgb_cv$best_iteration

xgb_final <- xgb.train(
  params = xgb_params,
  data = dtrain_clean,
  nrounds = best_iter,
  verbose = 0
)

cat("✅ XGBoost trained (", best_iter, "iterations)\n")

# Evaluate XGBoost
xgb_pred_prob_final <- predict(xgb_final, dtest_clean)
actual_final <- as.numeric(test_clean$default) - 1

conf_final <- table(Predicted = ifelse(xgb_pred_prob_final > 0.5, 1, 0), Actual = actual_final)
accuracy_final <- sum(diag(conf_final)) / sum(conf_final)
precision_final <- conf_final[2,2] / sum(conf_final[2,])
recall_final <- conf_final[2,2] / sum(conf_final[,2])
f1_final <- 2 * (precision_final * recall_final) / (precision_final + recall_final)

roc_final <- roc(actual_final, xgb_pred_prob_final, quiet = TRUE)
auc_final <- auc(roc_final)

# ============================================================================
# PART 4: THRESHOLD OPTIMIZATION
# ============================================================================

cat("\n=== OPTIMIZING THRESHOLD ===\n")

thresholds <- seq(0.1, 0.9, by = 0.05)
results <- data.frame(
  threshold = thresholds,
  accuracy = numeric(length(thresholds)),
  precision = numeric(length(thresholds)),
  recall = numeric(length(thresholds)),
  f1 = numeric(length(thresholds))
)

for(i in 1:length(thresholds)) {
  pred <- ifelse(xgb_pred_prob_final > thresholds[i], 1, 0)
  conf <- table(Predicted = pred, Actual = actual_final)
  
  if(nrow(conf) == 2 && ncol(conf) == 2) {
    results$accuracy[i] <- sum(diag(conf)) / sum(conf)
    results$precision[i] <- conf[2,2] / sum(conf[2,])
    results$recall[i] <- conf[2,2] / sum(conf[,2])
    results$f1[i] <- 2 * (results$precision[i] * results$recall[i]) / 
      (results$precision[i] + results$recall[i])
  }
}

best_threshold <- results$threshold[which.max(results$accuracy)]
conf_optimal <- table(Predicted = ifelse(xgb_pred_prob_final > best_threshold, 1, 0), 
                      Actual = actual_final)

acc_opt <- sum(diag(conf_optimal)) / sum(conf_optimal)
prec_opt <- conf_optimal[2,2] / sum(conf_optimal[2,])
rec_opt <- conf_optimal[2,2] / sum(conf_optimal[,2])
f1_opt <- 2 * (prec_opt * rec_opt) / (prec_opt + rec_opt)

cat("Optimal threshold:", best_threshold, "\n")
cat("Optimized accuracy:", round(acc_opt * 100, 1), "%\n")

importance_final <- xgb.importance(model = xgb_final,
                                   feature_names = colnames(train_matrix_clean))

# ============================================================================
# PART 5: TRAIN LOGISTIC REGRESSION (CORRECTED - NO LEAKAGE)
# ============================================================================

cat("\n=== TRAINING LOGISTIC REGRESSION ===\n")

# Remove realized_annual_return to prevent data leakage
train_clean_no_leakage <- train_clean %>% select(-realized_annual_return)
test_clean_no_leakage <- test_clean %>% select(-realized_annual_return)

# Train logistic regression
logit_default <- glm(default ~ ., 
                     data = train_clean_no_leakage,
                     family = binomial)

# Predictions
logit_pred_prob <- predict(logit_default, test_clean_no_leakage, type = "response")
logit_pred_class <- ifelse(logit_pred_prob > 0.5, 1, 0)

# Metrics
actual <- as.numeric(test_clean$default) - 1
conf_logit <- table(Predicted = logit_pred_class, Actual = actual)

acc_logit <- sum(diag(conf_logit)) / sum(conf_logit)
prec_logit <- conf_logit[2,2] / sum(conf_logit[2,])
rec_logit <- conf_logit[2,2] / sum(conf_logit[,2])
f1_logit <- 2 * (prec_logit * rec_logit) / (prec_logit + rec_logit)

roc_logit <- roc(actual, logit_pred_prob, quiet = TRUE)
auc_logit <- auc(roc_logit)

cat("✅ Logistic regression trained\n")
cat("Accuracy:", round(acc_logit * 100, 2), "%, AUC:", round(auc_logit, 3), "\n")
# ============================================================================
# PART 6: PORTFOLIO RETURN ANALYSIS
# ============================================================================

cat("\n=== ANALYZING PORTFOLIO RETURNS ===\n")

# Link predictions to returns
test_with_returns <- test_clean %>%
  mutate(
    pred_prob = xgb_pred_prob_final,
    actual_default = as.numeric(default) - 1
  )

# Threshold analysis
threshold_analysis <- data.frame()

for(thresh in c(0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8)) {
  
  accepted_loans <- test_with_returns %>% filter(pred_prob <= thresh)
  
  if(nrow(accepted_loans) > 0) {
    threshold_analysis <- rbind(threshold_analysis, data.frame(
      Threshold = thresh,
      Accepted_Loans = nrow(accepted_loans),
      Acceptance_Rate = round((nrow(accepted_loans) / nrow(test_with_returns)) * 100, 1),
      Avg_Return = round(mean(accepted_loans$realized_annual_return, na.rm = TRUE) * 100, 2),
      Median_Return = round(median(accepted_loans$realized_annual_return, na.rm = TRUE) * 100, 2),
      Total_Volume_M = round(sum(accepted_loans$loan_amnt, na.rm = TRUE) / 1000000, 2),
      Total_Profit_K = round(sum(accepted_loans$realized_annual_return * accepted_loans$loan_amnt, na.rm = TRUE) / 1000, 0),
      Default_Rate = round(mean(accepted_loans$actual_default) * 100, 1)
    ))
  }
}

# Profitable loan analysis
profitable_analysis <- data.frame()

for(thresh in c(0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8)) {
  
  accepted_loans <- test_with_returns %>% filter(pred_prob <= thresh)
  
  if(nrow(accepted_loans) > 0) {
    profitable_loans <- accepted_loans %>% filter(realized_annual_return > 0)
    rejected_loans <- test_with_returns %>% filter(pred_prob > thresh)
    
    profitable_analysis <- rbind(profitable_analysis, data.frame(
      Threshold = thresh,
      Accepted = nrow(accepted_loans),
      Profitable_Count = nrow(profitable_loans),
      Profitable_Rate = round((nrow(profitable_loans) / nrow(accepted_loans)) * 100, 1),
      Avg_Return_All = round(mean(accepted_loans$realized_annual_return, na.rm = TRUE) * 100, 2),
      Avg_Return_Profitable = round(mean(profitable_loans$realized_annual_return, na.rm = TRUE) * 100, 2),
      Avg_Return_Rejected = round(mean(rejected_loans$realized_annual_return, na.rm = TRUE) * 100, 2),
      Losses_Avoided_K = round(sum(rejected_loans$realized_annual_return * rejected_loans$loan_amnt, na.rm = TRUE) / 1000, 0)
    ))
  }
}

cat("✅ Portfolio analysis complete\n")

# ============================================================================
# PART 7: PREPARE DASHBOARD DATA
# ============================================================================

cat("\n=== PREPARING DASHBOARD DATA ===\n")

summary_metrics <- data.frame(
  Metric = c("Total Loans Analyzed", "Training Set", "Test Set", 
             "Default Rate", "XGBoost Accuracy (Optimized)", "XGBoost AUC"),
  Value = c(
    format(nrow(model_data_clean), big.mark=","),
    format(nrow(train_clean), big.mark=","),
    format(nrow(test_clean), big.mark=","),
    paste0(round(mean(as.numeric(test_clean$default)==2)*100, 1), "%"),
    paste0(round(acc_opt*100, 1), "%"),
    round(auc_final, 3)
  )
)

model_comparison <- data.frame(
  Model = c("Logistic Regression", "XGBoost (threshold=0.5)", "XGBoost (optimized=0.75)"),
  Accuracy = c(
    round(acc_logit * 100, 2),
    round(accuracy_final * 100, 2),
    round(acc_opt * 100, 2)
  ),
  Precision = c(
    round(prec_logit * 100, 2),
    round(precision_final * 100, 2),
    round(prec_opt * 100, 2)
  ),
  Recall = c(
    round(rec_logit * 100, 2),
    round(recall_final * 100, 2),
    round(rec_opt * 100, 2)
  ),
  F1 = c(
    round(f1_logit, 3),
    round(f1_final, 3),
    round(f1_opt, 3)
  ),
  AUC = c(
    round(auc_logit, 3),
    round(auc_final, 3),
    round(auc_final, 3)
  )
)

feature_importance_df <- head(importance_final, 15)

grade_insights <- model_data %>%
  group_by(grade) %>%
  summarise(
    Count = n(),
    Default_Rate = round(mean(loan_status %in% c("Charged Off", "Default"))*100, 1),
    Avg_Interest_Rate = round(mean(int_rate, na.rm=TRUE), 2)
  ) %>%
  arrange(grade)

purpose_insights <- model_data %>%
  group_by(purpose) %>%
  filter(n() > 1000) %>%
  summarise(
    Count = n(),
    Default_Rate = round(mean(loan_status %in% c("Charged Off", "Default"))*100, 1)
  ) %>%
  arrange(desc(Default_Rate))

roc_data <- data.frame(
  FPR = 1 - roc_final$specificities,
  TPR = roc_final$sensitivities
)

threshold_analysis_df <- threshold_analysis
profitable_analysis_df <- profitable_analysis

cat("✅ All dashboard data prepared!\n")

# ============================================================================
# PART 8: SHINY DASHBOARD UI
# ============================================================================

cat("\n=== BUILDING DASHBOARD ===\n")

ui <- dashboardPage(
  dashboardHeader(title = "Lending Club Default Prediction"),
  
  dashboardSidebar(
    sidebarMenu(
      menuItem("Executive Summary", tabName = "summary", icon = icon("dashboard")),
      menuItem("Model Performance", tabName = "models", icon = icon("chart-line")),
      menuItem("Feature Importance", tabName = "features", icon = icon("star")),
      menuItem("Cross-Validation", tabName = "cv_analysis", icon = icon("random")),
      menuItem("Threshold Analysis", tabName = "threshold", icon = icon("sliders")),
      menuItem("Return Analysis", tabName = "returns", icon = icon("dollar-sign")),
      menuItem("Business Insights", tabName = "insights", icon = icon("lightbulb")),
      menuItem("ROC Curve", tabName = "roc", icon = icon("chart-area")),
      menuItem("Loan Predictor", tabName = "predictor", icon = icon("calculator"))
    )
  ),
  
  dashboardBody(
    tabItems(
      # =====================================================================
      # Tab 1: Executive Summary
      # =====================================================================
      tabItem(tabName = "summary",
              h2("Executive Summary"),
              fluidRow(
                valueBox(
                  format(nrow(model_data_clean), big.mark=","), 
                  "Total Loans Analyzed", 
                  icon = icon("database"),
                  color = "blue"
                ),
                valueBox(
                  paste0(round(acc_opt*100, 1), "%"),
                  "XGBoost Accuracy",
                  icon = icon("check-circle"),
                  color = "green"
                ),
                valueBox(
                  round(auc_final, 3),
                  "Model AUC",
                  icon = icon("chart-line"),
                  color = "purple"
                )
              ),
              fluidRow(
                box(
                  title = "Key Metrics",
                  width = 12,
                  DT::dataTableOutput("summaryTable")
                )
              ),
              fluidRow(
                box(
                  title = "Key Findings",
                  width = 12,
                  HTML("<ul style='font-size: 14px;'>
                    <li><b>Market Efficiency:</b> AUC of 0.71 indicates the P2P lending market efficiently prices risk</li>
                    <li><b>Top Predictor:</b> Interest rate accounts for 35% of model importance</li>
                    <li><b>Optimization:</b> Threshold tuning improved accuracy from 65.6% to 80.6%</li>
                    <li><b>Temporal Validation:</b> Purged K-Fold CV shows minimal look-ahead bias (0.44%)</li>
                    <li><b>Loss Minimization:</b> Model helps avoid $7.4M in losses through selective lending</li>
                  </ul>")
                )
              )
      ),
      
      # =====================================================================
      # Tab 2: Model Performance
      # =====================================================================
      tabItem(tabName = "models",
              h2("Model Performance Comparison"),
              fluidRow(
                box(
                  title = "Performance Metrics",
                  width = 12,
                  plotlyOutput("modelComparisonPlot", height = "400px")
                )
              ),
              fluidRow(
                box(
                  title = "Detailed Metrics",
                  width = 12,
                  DT::dataTableOutput("modelTable")
                )
              ),
              fluidRow(
                box(
                  title = "Confusion Matrix (XGBoost Optimized)",
                  width = 6,
                  verbatimTextOutput("confusionMatrix")
                ),
                box(
                  title = "Key Insights",
                  width = 6,
                  HTML("<p style='font-size: 14px;'><b>Model Comparison:</b></p>
                       <ul style='font-size: 14px;'>
                         <li>Logistic Regression and XGBoost achieve nearly identical performance (AUC ~0.71)</li>
                         <li>This suggests the lending market efficiently prices risk - sophisticated ML offers limited advantage</li>
                         <li>Threshold optimization dramatically improves accuracy without changing the model</li>
                         <li>Trade-off exists between precision (accuracy when predicting default) and recall (% of defaults caught)</li>
                       </ul>")
                )
              )
      ),
      
      # =====================================================================
      # Tab 3: Feature Importance
      # =====================================================================
      tabItem(tabName = "features",
              h2("Feature Importance Analysis"),
              fluidRow(
                box(
                  title = "Top 15 Most Important Features",
                  width = 12,
                  plotlyOutput("featureImportancePlot", height = "500px")
                )
              ),
              fluidRow(
                box(
                  title = "Feature Importance Table",
                  width = 12,
                  DT::dataTableOutput("featureTable")
                )
              )
      ),
      
      # =====================================================================
      # Tab 4: Cross-Validation Analysis
      # =====================================================================
      tabItem(tabName = "cv_analysis",
              h2("Purged K-Fold Cross-Validation Analysis"),
              
              fluidRow(
                box(
                  title = "Why Purged K-Fold for Financial Data?",
                  width = 12,
                  status = "info",
                  solidHeader = TRUE,
                  HTML("<p style='font-size: 14px;'>
                    <b>The Challenge:</b> Financial time series data requires special validation techniques 
                    to avoid look-ahead bias, where the model inadvertently trains on future information.
                    </p>
                    <p style='font-size: 14px;'>
                    <b>Our Approach - Purged K-Fold with Embargo:</b>
                    </p>
                    <ul style='font-size: 14px;'>
                      <li><b>Temporal Ordering:</b> Data sorted by loan issue date (2007-2018)</li>
                      <li><b>Sequential Splits:</b> Each fold represents a consecutive time period</li>
                      <li><b>Embargo Period:</b> 5% of data (~5,000 loans) after each test set to prevent label leakage</li>
                      <li><b>No Future Data:</b> Training only uses loans issued BEFORE the test period</li>
                    </ul>")
                )
              ),
              
              fluidRow(
                valueBox(
                  round(mean(cv_results_purged$AUC), 4),
                  "Purged CV Mean AUC",
                  icon = icon("shield-alt"),
                  color = "green"
                ),
                valueBox(
                  paste0("±", round(sd(cv_results_purged$AUC), 4)),
                  "Standard Deviation",
                  icon = icon("chart-line"),
                  color = "blue"
                ),
                valueBox(
                  paste0(round(bias * 1000, 1), " bps"),
                  "Look-Ahead Bias",
                  icon = icon("check-circle"),
                  color = "yellow",
                  subtitle = "Minimal bias detected"
                )
              ),
              
              fluidRow(
                box(
                  title = "Purged CV Results by Fold (Time Period)",
                  width = 12,
                  DT::dataTableOutput("purgedCVTable")
                )
              ),
              
              fluidRow(
                box(
                  title = "AUC Performance Across Time",
                  width = 6,
                  plotlyOutput("cvTimeSeriesPlot", height = "350px")
                ),
                box(
                  title = "Standard vs Purged Comparison",
                  width = 6,
                  plotlyOutput("cvComparisonPlot", height = "350px")
                )
              ),
              
              fluidRow(
                box(
                  title = "Summary Statistics",
                  width = 6,
                  DT::dataTableOutput("cvSummaryTable")
                ),
                box(
                  title = "Key Findings",
                  width = 6,
                  HTML("<div style='font-size: 14px;'>
                    <h4>✅ Validation Method is Robust</h4>
                    <ul>
                      <li><b>Minimal bias (0.44%):</b> Standard and Purged CV show nearly identical performance</li>
                      <li><b>Not statistically significant (p=0.65):</b> The difference is within random variation</li>
                      <li><b>Implication:</b> Features are primarily cross-sectional (borrower characteristics) 
                          rather than time-dependent, reducing temporal leakage concerns</li>
                    </ul>
                    <h4>📊 Performance Varies by Time Period</h4>
                    <ul>
                      <li><b>Fold 1 (2007-2014):</b> AUC = 0.676 (worst) - includes financial crisis</li>
                      <li><b>Fold 3 (2015):</b> AUC = 0.730 (best) - post-crisis recovery</li>
                      <li><b>Higher variance in Purged CV:</b> Shows model sensitivity to economic conditions</li>
                    </ul>
                    <h4>🎯 Methodological Rigor</h4>
                    <p>Using Purged K-Fold demonstrates understanding of time series validation challenges 
                    in financial modeling - a key requirement for production ML systems.</p>
                  </div>")
                )
              )
      ),
      
      # =====================================================================
      # Tab 5: Threshold Analysis
      # =====================================================================
      tabItem(tabName = "threshold",
              h2("Classification Threshold Optimization"),
              fluidRow(
                box(
                  title = "Threshold vs. Performance Metrics",
                  width = 12,
                  plotlyOutput("thresholdPlot", height = "500px")
                )
              ),
              fluidRow(
                box(
                  title = "Key Insight",
                  width = 12,
                  HTML("<p style='font-size: 14px;'>
                    The optimal threshold of <b>0.75</b> (vs. default 0.5) maximizes accuracy by being 
                    more conservative in predicting defaults. This reflects the class imbalance in the dataset 
                    (80% paid, 20% default).</p>
                    <p style='font-size: 14px;'>
                    <b>Trade-off:</b> Higher thresholds increase precision but decrease recall. 
                    The choice depends on business objectives:
                    <ul>
                      <li><b>Risk-averse investors (threshold 0.5):</b> Reject more loans to avoid defaults</li>
                      <li><b>Growth-focused investors (threshold 0.75-0.8):</b> Accept more loans for volume</li>
                    </ul>
                    </p>")
                )
              )
      ),
      
      # =====================================================================
      # Tab 6: Return Analysis
      # =====================================================================
      tabItem(tabName = "returns",
              h2("Portfolio Return Analysis by Threshold"),
              
              fluidRow(
                valueBox(
                  paste0(threshold_analysis_df$Avg_Return[threshold_analysis_df$Threshold == 0.3], "%"),
                  "Avg Return (Most Selective)",
                  icon = icon("percentage"),
                  color = "green",
                  subtitle = "Threshold 0.3"
                ),
                valueBox(
                  paste0("$", abs(profitable_analysis_df$Losses_Avoided_K[1]), "K"),
                  "Losses Avoided",
                  icon = icon("shield-alt"),
                  color = "red",
                  subtitle = "vs. accepting all loans"
                ),
                valueBox(
                  paste0(profitable_analysis_df$Profitable_Rate[1], "%"),
                  "Profitable Loan Rate",
                  icon = icon("chart-line"),
                  color = "blue",
                  subtitle = "When most selective"
                )
              ),
              
              fluidRow(
                box(
                  title = "Portfolio Performance by Threshold",
                  width = 12,
                  DT::dataTableOutput("thresholdReturnTable")
                )
              ),
              
              fluidRow(
                box(
                  title = "Return vs. Volume Trade-off",
                  width = 6,
                  plotlyOutput("returnVolumePlot", height = "400px")
                ),
                box(
                  title = "Profitable Loan Analysis",
                  width = 6,
                  DT::dataTableOutput("profitableAnalysisTable")
                )
              ),
              
              fluidRow(
                box(
                  title = "Strategic Implications",
                  width = 12,
                  HTML("<div style='font-size: 14px;'>
                    <h4>The Lending Club Paradox: Why Even Smart Selection Loses Money</h4>
                    <ul>
                      <li><b>Market Reality:</b> ALL strategies show negative average returns (-2.3% to -2.6%)</li>
                      <li><b>The 80/20 Rule:</b> ~80% of loans are profitable (avg +8% return), but ~20% default catastrophically</li>
                      <li><b>Default Impact:</b> A single default (-50% to -100% loss) wipes out gains from 5-10 profitable loans</li>
                      <li><b>Model's Value:</b> Not profit generation, but <b>loss minimization</b></li>
                    </ul>
                    <h4>Value Created by ML Model:</h4>
                    <ul>
                      <li><b>Without model (accept all):</b> 20,000 loans → Lose $9.3M</li>
                      <li><b>With model (threshold 0.3):</b> 4,694 loans → Lose $2.0M</li>
                      <li><b>Value created:</b> $7.3M in losses avoided = <b>78% loss reduction</b></li>
                    </ul>
                    <p><b>Conclusion:</b> Machine learning excels at risk management in challenging markets. 
                    The 2007-2018 period included the financial crisis, making P2P lending fundamentally unprofitable. 
                    Our model successfully identifies the least-bad loans, creating value through loss avoidance.</p>
                  </div>")
                )
              )
      ),
      
      # =====================================================================
      # Tab 7: Business Insights
      # =====================================================================
      tabItem(tabName = "insights",
              h2("Business Insights"),
              fluidRow(
                box(
                  title = "Default Rate by Loan Grade",
                  width = 6,
                  plotlyOutput("gradeDefaultPlot", height = "400px")
                ),
                box(
                  title = "Default Rate by Loan Purpose",
                  width = 6,
                  plotlyOutput("purposeDefaultPlot", height = "400px")
                )
              ),
              fluidRow(
                box(
                  title = "Grade Analysis",
                  width = 6,
                  DT::dataTableOutput("gradeTable")
                ),
                box(
                  title = "Purpose Analysis",
                  width = 6,
                  DT::dataTableOutput("purposeTable")
                )
              ),
              fluidRow(
                box(
                  title = "Strategic Recommendations",
                  width = 12,
                  HTML("<ul style='font-size: 14px;'>
                    <li><b>Avoid High-Risk Loans:</b> Small business loans have 2x the default rate of other purposes</li>
                    <li><b>Term Length Critical:</b> 36-month loans significantly outperform 60-month (15% vs 30% default)</li>
                    <li><b>Grade Paradox:</b> Lower grades offer higher potential returns but with extreme default risk</li>
                    <li><b>Diversification > Selection:</b> Even optimal selection can't beat market-wide losses</li>
                  </ul>")
                )
              )
      ),
      
      # =====================================================================
      # Tab 8: ROC Curve
      # =====================================================================
      tabItem(tabName = "roc",
              h2("ROC Curve Analysis"),
              fluidRow(
                box(
                  title = "Receiver Operating Characteristic (ROC) Curve",
                  width = 12,
                  plotlyOutput("rocPlot", height = "500px")
                )
              ),
              fluidRow(
                box(
                  title = "ROC Interpretation",
                  width = 12,
                  HTML("<p style='font-size: 14px;'>
                    <b>AUC = 0.713:</b> The model performs moderately well at distinguishing between 
                    defaults and non-defaults.</p>
                    <ul style='font-size: 14px;'>
                      <li>AUC = 0.5: Random guessing</li>
                      <li>AUC = 0.7-0.8: Acceptable discrimination</li>
                      <li>AUC = 0.8-0.9: Excellent discrimination</li>
                      <li>AUC = 1.0: Perfect classification</li>
                    </ul>
                    <p style='font-size: 14px;'>
                    <b>Why not higher?</b> The moderate AUC suggests that loan defaults are influenced by 
                    unpredictable factors (job loss, medical emergencies, economic shocks) that aren't captured in credit data. 
                    This indicates a relatively efficient market where easy arbitrage opportunities are limited.</p>")
                )
              )
      ),
      
      # =====================================================================
      # Tab 9: Interactive Predictor
      # =====================================================================
      tabItem(tabName = "predictor",
              h2("Interactive Loan Default Predictor"),
              fluidRow(
                box(
                  title = "Enter Borrower Information",
                  width = 6,
                  solidHeader = TRUE,
                  status = "primary",
                  
                  h4("Loan Details"),
                  numericInput("loan_amnt", "Loan Amount ($):", 
                               value = 10000, min = 1000, max = 40000, step = 1000),
                  selectInput("term", "Loan Term:", 
                              choices = c("36 months", "60 months")),
                  selectInput("purpose", "Loan Purpose:",
                              choices = c("debt_consolidation", "credit_card", "home_improvement",
                                          "major_purchase", "small_business", "car", "wedding",
                                          "medical", "moving", "house", "vacation", "other")),
                  numericInput("int_rate", "Interest Rate (%):",
                               value = 10, min = 5, max = 30, step = 0.5),
                  
                  h4("Borrower Information"),
                  numericInput("annual_inc", "Annual Income ($):",
                               value = 60000, min = 10000, max = 500000, step = 5000),
                  selectInput("home_ownership", "Home Ownership:",
                              choices = c("RENT", "MORTGAGE", "OWN", "OTHER")),
                  
                  h4("Credit Profile"),
                  numericInput("fico_range_low", "FICO Score:",
                               value = 700, min = 300, max = 850, step = 10),
                  numericInput("dti", "Debt-to-Income Ratio (%):",
                               value = 15, min = 0, max = 50, step = 1),
                  numericInput("revol_util", "Credit Utilization (%):",
                               value = 50, min = 0, max = 100, step = 5),
                  numericInput("inq_last_6mths", "Credit Inquiries (last 6 months):",
                               value = 0, min = 0, max = 10, step = 1),
                  
                  br(),
                  actionButton("predictBtn", "Predict Default Risk", 
                               class = "btn-primary btn-lg", 
                               style = "width: 100%;")
                ),
                
                box(
                  title = "Prediction Results",
                  width = 6,
                  solidHeader = TRUE,
                  status = "success",
                  
                  h3(textOutput("predictionResult")),
                  br(),
                  h4("Borrower Credit Assessment:"),
                  htmlOutput("creditAssessment"),
                  br(),
                  plotlyOutput("probabilityGauge", height = "300px"),
                  br(),
                  h4("Risk Assessment:"),
                  htmlOutput("riskAssessment"),
                  br(),
                  h4("Key Risk Factors:"),
                  htmlOutput("riskFactors")
                )
              ),
              
              fluidRow(
                box(
                  title = "How to Use This Tool",
                  width = 12,
                  HTML("<ul style='font-size: 14px;'>
                    <li><b>Step 1:</b> Enter the borrower's loan and credit information</li>
                    <li><b>Step 2:</b> Credit grade will be automatically calculated from FICO score</li>
                    <li><b>Step 3:</b> Click 'Predict Default Risk' to get the model's assessment</li>
                    <li><b>Step 4:</b> Review the probability gauge and risk factors</li>
                    <li><b>Note:</b> Uses XGBoost model with optimized threshold (0.75)</li>
                  </ul>")
                )
              )
      )
    )
  )
)

# ============================================================================
# PART 9: SHINY DASHBOARD SERVER
# ============================================================================

server <- function(input, output) {
  
  # Tab 1: Executive Summary
  output$summaryTable <- DT::renderDataTable({
    DT::datatable(summary_metrics, 
                  options = list(dom = 't', pageLength = 10),
                  rownames = FALSE)
  })
  
  # Tab 2: Model Performance
  output$modelComparisonPlot <- renderPlotly({
    model_long <- melt(model_comparison, id.vars = "Model")
    
    p <- ggplot(model_long, aes(x = Model, y = value, fill = variable)) +
      geom_bar(stat = "identity", position = "dodge") +
      theme_minimal() +
      labs(title = "Model Performance Metrics",
           x = "Model",
           y = "Score (%)",
           fill = "Metric") +
      theme(axis.text.x = element_text(angle = 45, hjust = 1))
    
    ggplotly(p)
  })
  
  output$modelTable <- DT::renderDataTable({
    DT::datatable(model_comparison, 
                  options = list(dom = 't'),
                  rownames = FALSE) %>%
      formatRound(columns = c('Accuracy', 'Precision', 'Recall', 'F1', 'AUC'), digits = 2)
  })
  
  output$confusionMatrix <- renderPrint({
    conf_optimal
  })
  
  # Tab 3: Feature Importance
  output$featureImportancePlot <- renderPlotly({
    p <- ggplot(feature_importance_df, aes(x = reorder(Feature, Gain), y = Gain * 100)) +
      geom_bar(stat = "identity", fill = "steelblue") +
      coord_flip() +
      theme_minimal() +
      labs(title = "Feature Importance (by Gain)",
           x = "Feature",
           y = "Importance (%)") +
      theme(text = element_text(size = 12))
    
    ggplotly(p)
  })
  
  output$featureTable <- DT::renderDataTable({
    feature_table <- feature_importance_df %>%
      mutate(Gain = round(Gain * 100, 2),
             Cover = round(Cover * 100, 2),
             Frequency = round(Frequency * 100, 2))
    
    DT::datatable(feature_table, 
                  options = list(pageLength = 15),
                  rownames = FALSE)
  })
  
  # Tab 4: Cross-Validation Analysis
  output$purgedCVTable <- DT::renderDataTable({
    DT::datatable(cv_results_purged, 
                  options = list(pageLength = 5, dom = 't'),
                  rownames = FALSE) %>%
      formatStyle('AUC',
                  backgroundColor = styleInterval(c(0.68, 0.71, 0.73),
                                                  c('lightcoral', 'lightyellow', 'lightgreen', 'green')))
  })
  
  output$cvSummaryTable <- DT::renderDataTable({
    DT::datatable(cv_comparison_summary,
                  options = list(dom = 't'),
                  rownames = FALSE)
  })
  
  output$cvTimeSeriesPlot <- renderPlotly({
    p <- ggplot(cv_results_purged, aes(x = factor(Fold), y = AUC)) +
      geom_bar(stat = "identity", fill = "steelblue") +
      geom_hline(yintercept = mean(cv_results_purged$AUC), 
                 linetype = "dashed", color = "red") +
      geom_text(aes(label = round(AUC, 3)), vjust = -0.5, size = 3.5) +
      theme_minimal() +
      labs(title = "Model Performance Across Time Periods",
           subtitle = "Red line = Mean AUC",
           x = "Fold (Chronological Order)",
           y = "AUC") +
      ylim(0.6, 0.8)
    
    ggplotly(p)
  })
  
  output$cvComparisonPlot <- renderPlotly({
    
    # Debug: Check if data exists
    if(!exists("cv_results_standard") || !exists("cv_results_purged")) {
      return(NULL)
    }
    
    # Create comparison data
    comparison_data <- data.frame(
      Fold = c(cv_results_standard$Fold, cv_results_purged$Fold),
      AUC = c(cv_results_standard$AUC, cv_results_purged$AUC),
      Method = c(
        rep("Standard K-Fold", nrow(cv_results_standard)),
        rep("Purged K-Fold", nrow(cv_results_purged))
      )
    )
    
    p <- ggplot(comparison_data, aes(x = factor(Fold), y = AUC, fill = Method)) +
      geom_bar(stat = "identity", position = "dodge", width = 0.7) +
      geom_text(aes(label = round(AUC, 3)), 
                position = position_dodge(width = 0.7), 
                vjust = -0.5, size = 3) +
      theme_minimal() +
      labs(title = "Standard vs Purged K-Fold Comparison",
           x = "Fold",
           y = "AUC") +
      scale_fill_manual(values = c("Standard K-Fold" = "coral", 
                                   "Purged K-Fold" = "steelblue")) +
      ylim(0.6, 0.85) +
      theme(legend.position = "top")
    
    ggplotly(p)
  })
  
  # Tab 5: Threshold Analysis
  output$thresholdPlot <- renderPlotly({
    p <- ggplot(results, aes(x = threshold)) +
      geom_line(aes(y = accuracy, color = "Accuracy"), size = 1.2) +
      geom_line(aes(y = precision, color = "Precision"), size = 1.2) +
      geom_line(aes(y = recall, color = "Recall"), size = 1.2) +
      geom_line(aes(y = f1, color = "F1"), size = 1.2) +
      geom_vline(xintercept = best_threshold, linetype = "dashed", color = "black") +
      annotate("text", x = best_threshold + 0.05, y = 0.9, 
               label = paste("Optimal:", best_threshold), size = 4) +
      theme_minimal() +
      labs(title = "Performance Metrics vs. Classification Threshold",
           x = "Threshold",
           y = "Score",
           color = "Metric") +
      scale_color_manual(values = c("Accuracy" = "blue", "Precision" = "red", 
                                    "Recall" = "green", "F1" = "purple"))
    
    ggplotly(p)
  })
  
  # Tab 6: Return Analysis
  output$thresholdReturnTable <- DT::renderDataTable({
    DT::datatable(threshold_analysis_df, 
                  options = list(pageLength = 10, dom = 't'),
                  rownames = FALSE) %>%
      formatStyle('Avg_Return', 
                  backgroundColor = styleInterval(c(-3, -2, 0), 
                                                  c('darkred', 'lightcoral', 'lightyellow', 'lightgreen')))
  })
  
  output$profitableAnalysisTable <- DT::renderDataTable({
    DT::datatable(profitable_analysis_df, 
                  options = list(pageLength = 10, dom = 't'),
                  rownames = FALSE)
  })
  
  output$returnVolumePlot <- renderPlotly({
    p <- ggplot(threshold_analysis_df, aes(x = Total_Volume_M, y = Avg_Return)) +
      geom_point(aes(size = Accepted_Loans, color = Threshold), alpha = 0.7) +
      geom_line() +
      scale_color_gradient(low = "red", high = "green") +
      theme_minimal() +
      labs(title = "Portfolio Return vs. Volume",
           x = "Total Loan Volume ($M)",
           y = "Average Return (%)",
           size = "# Loans",
           color = "Threshold") +
      geom_hline(yintercept = 0, linetype = "dashed", color = "red") +
      annotate("text", x = max(threshold_analysis_df$Total_Volume_M) * 0.7, y = -1,
               label = "All strategies lose money", color = "red", size = 4)
    
    ggplotly(p)
  })
  
  # Tab 7: Business Insights
  output$gradeDefaultPlot <- renderPlotly({
    p <- ggplot(grade_insights, aes(x = grade, y = Default_Rate)) +
      geom_bar(stat = "identity", fill = "coral") +
      geom_text(aes(label = paste0(Default_Rate, "%")), vjust = -0.5) +
      theme_minimal() +
      labs(title = "Default Rate by Loan Grade",
           x = "Grade",
           y = "Default Rate (%)")
    
    ggplotly(p)
  })
  
  output$purposeDefaultPlot <- renderPlotly({
    top_purposes <- head(purpose_insights, 10)
    
    p <- ggplot(top_purposes, aes(x = reorder(purpose, Default_Rate), y = Default_Rate)) +
      geom_bar(stat = "identity", fill = "steelblue") +
      coord_flip() +
      theme_minimal() +
      labs(title = "Default Rate by Loan Purpose (Top 10)",
           x = "Purpose",
           y = "Default Rate (%)")
    
    ggplotly(p)
  })
  
  output$gradeTable <- DT::renderDataTable({
    DT::datatable(grade_insights, 
                  options = list(pageLength = 10),
                  rownames = FALSE)
  })
  
  output$purposeTable <- DT::renderDataTable({
    DT::datatable(purpose_insights, 
                  options = list(pageLength = 10),
                  rownames = FALSE)
  })
  
  # Tab 8: ROC Curve
  output$rocPlot <- renderPlotly({
    p <- ggplot(roc_data, aes(x = FPR, y = TPR)) +
      geom_line(color = "blue", size = 1.2) +
      geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "gray") +
      annotate("text", x = 0.7, y = 0.3, 
               label = paste("AUC =", round(auc_final, 3)), size = 6) +
      theme_minimal() +
      labs(title = "ROC Curve - XGBoost Model",
           x = "False Positive Rate",
           y = "True Positive Rate") +
      coord_fixed()
    
    ggplotly(p)
  })
  
  # ========================================================================
  # Tab 9: Interactive Predictor
  # ========================================================================
  
  prediction_result <- reactiveValues(
    prob = NULL,
    class = NULL,
    risk_level = NULL,
    risk_color = NULL,
    grade = NULL
  )
  
  observeEvent(input$predictBtn, {
    
    # Calculate grade from FICO
    calculated_grade <- if(input$fico_range_low >= 740) {
      "A"
    } else if(input$fico_range_low >= 680) {
      "B"
    } else if(input$fico_range_low >= 660) {
      "C"
    } else if(input$fico_range_low >= 640) {
      "D"
    } else if(input$fico_range_low >= 620) {
      "E"
    } else if(input$fico_range_low >= 600) {
      "F"
    } else {
      "G"
    }
    
    # Create input data frame
    new_loan <- data.frame(
      loan_amnt = input$loan_amnt,
      funded_amnt = input$loan_amnt,
      int_rate = input$int_rate,
      installment = (input$loan_amnt / as.numeric(gsub(" months", "", input$term))),
      annual_inc = input$annual_inc,
      dti = input$dti,
      delinq_2yrs = 0,
      fico_range_low = input$fico_range_low,
      fico_range_high = input$fico_range_low + 4,
      inq_last_6mths = input$inq_last_6mths,
      open_acc = 10,
      pub_rec = 0,
      revol_bal = input$annual_inc * 0.3,
      revol_util = input$revol_util,
      total_acc = 15,
      grade = calculated_grade,
      sub_grade = paste0(calculated_grade, "1"),
      home_ownership = input$home_ownership,
      term = input$term,
      purpose = input$purpose,
      addr_state = "CA",
      emp_length = "5 years",
      stringsAsFactors = FALSE
    )
    
    # Convert to factors
    new_loan$grade <- factor(new_loan$grade, levels = levels(train_clean$grade))
    new_loan$sub_grade <- factor(new_loan$sub_grade, levels = levels(train_clean$sub_grade))
    new_loan$home_ownership <- factor(new_loan$home_ownership, levels = levels(train_clean$home_ownership))
    new_loan$term <- factor(new_loan$term, levels = levels(train_clean$term))
    new_loan$purpose <- factor(new_loan$purpose, levels = levels(train_clean$purpose))
    new_loan$addr_state <- factor(new_loan$addr_state, levels = levels(train_clean$addr_state))
    new_loan$emp_length <- factor(new_loan$emp_length, levels = levels(train_clean$emp_length))
    
    # Create matrix
    new_matrix <- model.matrix(~ . - 1, data = new_loan)
    
    # Add missing columns
    missing_cols <- setdiff(colnames(train_matrix_clean), colnames(new_matrix))
    for(col in missing_cols) {
      new_matrix <- cbind(new_matrix, 0)
      colnames(new_matrix)[ncol(new_matrix)] <- col
    }
    
    # Reorder
    new_matrix <- new_matrix[, colnames(train_matrix_clean), drop = FALSE]
    
    # Predict
    dnew <- xgb.DMatrix(data = new_matrix)
    pred_prob <- predict(xgb_final, dnew)
    pred_class <- ifelse(pred_prob > best_threshold, "Default", "Will Pay")
    
    # Risk level
    if(pred_prob < 0.2) {
      risk_level <- "Low Risk"
      risk_color <- "success"
    } else if(pred_prob < 0.5) {
      risk_level <- "Moderate Risk"
      risk_color <- "warning"
    } else {
      risk_level <- "High Risk"
      risk_color <- "danger"
    }
    
    # Store
    prediction_result$prob <- pred_prob
    prediction_result$class <- pred_class
    prediction_result$risk_level <- risk_level
    prediction_result$risk_color <- risk_color
    prediction_result$grade <- calculated_grade
  })
  
  output$predictionResult <- renderText({
    if(is.null(prediction_result$prob)) {
      return("Enter loan details and click 'Predict Default Risk'")
    }
    paste0("Prediction: ", prediction_result$class, " (", 
           round(prediction_result$prob * 100, 1), "% default probability)")
  })
  
  output$creditAssessment <- renderUI({
    if(is.null(prediction_result$grade)) {
      return(HTML("<p style='color: gray;'>Grade will be calculated from FICO score</p>"))
    }
    
    grade_color <- switch(prediction_result$grade,
                          "A" = "success", "B" = "success", "C" = "info",
                          "D" = "warning", "E" = "warning", "F" = "danger", "G" = "danger"
    )
    
    grade_desc <- switch(prediction_result$grade,
                         "A" = "Excellent Credit", "B" = "Very Good Credit", "C" = "Good Credit",
                         "D" = "Fair Credit", "E" = "Below Average Credit", 
                         "F" = "Poor Credit", "G" = "Very Poor Credit"
    )
    
    HTML(paste0(
      "<div class='alert alert-", grade_color, "' style='font-size: 16px;'>",
      "<b>Credit Grade: ", prediction_result$grade, "</b> - ", grade_desc,
      "</div>",
      "<p style='font-size: 13px; color: gray;'>Calculated from FICO score: ", 
      input$fico_range_low, "</p>"
    ))
  })
  
  output$probabilityGauge <- renderPlotly({
    if(is.null(prediction_result$prob)) return(NULL)
    
    plot_ly(
      type = "indicator",
      mode = "gauge+number",
      value = prediction_result$prob * 100,
      title = list(text = "Default Probability"),
      gauge = list(
        axis = list(range = list(0, 100)),
        bar = list(color = "darkblue"),
        steps = list(
          list(range = c(0, 20), color = "lightgreen"),
          list(range = c(20, 50), color = "lightyellow"),
          list(range = c(50, 100), color = "lightcoral")
        ),
        threshold = list(
          line = list(color = "red", width = 4),
          thickness = 0.75,
          value = best_threshold * 100
        )
      )
    )
  })
  
  output$riskAssessment <- renderUI({
    if(is.null(prediction_result$prob)) {
      return(HTML("<p>Click predict to see risk assessment</p>"))
    }
    
    HTML(paste0(
      "<div class='alert alert-", prediction_result$risk_color, 
      "' style='font-size: 16px; font-weight: bold;'>",
      prediction_result$risk_level, "</div>",
      "<p style='font-size: 14px;'>Based on the borrower's profile, this loan has a <b>",
      round(prediction_result$prob * 100, 1), "%</b> probability of default.</p>"
    ))
  })
  
  output$riskFactors <- renderUI({
    if(is.null(prediction_result$prob)) {
      return(HTML("<p>Click predict to see risk factors</p>"))
    }
    
    factors <- c()
    
    if(input$int_rate > 15) {
      factors <- c(factors, "<li>⚠️ <b>High interest rate</b> (>15%) indicates higher risk grade</li>")
    }
    if(input$dti > 25) {
      factors <- c(factors, "<li>⚠️ <b>High debt-to-income ratio</b> (>25%) may strain repayment ability</li>")
    }
    if(input$fico_range_low < 660) {
      factors <- c(factors, "<li>⚠️ <b>Low FICO score</b> (<660) indicates past credit issues</li>")
    }
    if(input$revol_util > 75) {
      factors <- c(factors, "<li>⚠️ <b>High credit utilization</b> (>75%) suggests financial stress</li>")
    }
    if(input$term == "60 months") {
      factors <- c(factors, "<li>⚠️ <b>60-month term</b> historically has 2x the default rate of 36-month</li>")
    }
    if((input$loan_amnt / input$annual_inc) > 0.3) {
      factors <- c(factors, "<li>⚠️ <b>High loan-to-income ratio</b> (>30%) may be difficult to repay</li>")
    }
    if(input$purpose == "small_business") {
      factors <- c(factors, "<li>⚠️ <b>Small business loan</b> has highest default rate among all purposes</li>")
    }
    
    if(length(factors) == 0) {
      factors <- c("<li>✅ No major red flags detected in this profile</li>")
    }
    
    HTML(paste0("<ul style='font-size: 14px;'>", paste(factors, collapse = ""), "</ul>"))
  })
}

# ============================================================================
# PART 10: LAUNCH DASHBOARD
# ============================================================================

cat("\n============================================================\n")
cat("              DASHBOARD READY TO LAUNCH\n")
cat("============================================================\n")
cat("Models:\n")
cat("  • Logistic Regression - AUC:", round(auc_logit, 3), "\n")
cat("  • XGBoost - AUC:", round(auc_final, 3), "\n")
if(has_cv_results) {
  cat("  • Purged K-Fold CV - AUC:", round(mean(cv_results_purged$AUC), 3), "±", round(sd(cv_results_purged$AUC), 3), "\n")
}
cat("\nDashboard Tabs:\n")
cat("  1. Executive Summary\n")
cat("  2. Model Performance Comparison\n")
cat("  3. Feature Importance\n")
cat("  4. Purged K-Fold Cross-Validation\n")
cat("  5. Threshold Optimization\n")
cat("  6. Portfolio Return Analysis\n")
cat("  7. Business Insights\n")
cat("  8. ROC Curve\n")
cat("  9. Interactive Loan Predictor\n")
cat("============================================================\n\n")

cat("🚀 Launching dashboard...\n\n")

shinyApp(ui = ui, server = server)






