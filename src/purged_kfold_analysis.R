# ============================================================================
# PURGED K-FOLD CROSS-VALIDATION FOR LENDING CLUB DATA
# Implements time-aware CV with embargo for financial data
# ============================================================================

library(dplyr)
library(readr)
library(lubridate)
library(xgboost)
library(pROC)
library(caret)

cat("============================================================\n")
cat("  PURGED K-FOLD CROSS-VALIDATION WITH EMBARGO\n")
cat("============================================================\n\n")

# ============================================================================
# STEP 1: LOAD PREPARED DATA
# ============================================================================

cat("=== LOADING DATA ===\n")

# Load data
lending_data <- read_csv("data/accepted_2007_to_2018Q4.csv")

# Keep only completed loans
completed_loans <- lending_data %>%
  filter(loan_status %in% c("Fully Paid", 
                            "Charged Off",
                            "Default",
                            "Does not meet the credit policy. Status:Fully Paid",
                            "Does not meet the credit policy. Status:Charged Off"))

# Calculate returns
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

cat("Dataset:", nrow(model_data), "loans\n")

# ============================================================================
# STEP 2: PREPARE MODELING DATA WITH DATES
# ============================================================================

cat("\n=== PREPARING DATA WITH TEMPORAL INFORMATION ===\n")

model_data_clean <- model_data %>%
  select(
    loan_status, issue_d, last_pymnt_d,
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
    issue_date = mdy(issue_d),
    last_payment_date = mdy(last_pymnt_d),
    emp_length = as.factor(emp_length),
    home_ownership = as.factor(home_ownership),
    grade = as.factor(grade),
    sub_grade = as.factor(sub_grade),
    term = as.factor(term),
    purpose = as.factor(purpose),
    addr_state = as.factor(addr_state)
  ) %>%
  select(-loan_status, -issue_d, -last_pymnt_d) %>%
  na.omit() %>%
  arrange(issue_date)  # CRITICAL: Sort by time!

cat("Clean dataset:", nrow(model_data_clean), "loans\n")
cat("Date range:", min(model_data_clean$issue_date), "to", max(model_data_clean$issue_date), "\n")

# Sample for CV (use 100K for consistency)
set.seed(123)
sample_size <- min(100000, nrow(model_data_clean))
sample_clean_dated <- model_data_clean[sample(1:nrow(model_data_clean), sample_size), ] %>%
  arrange(issue_date)  # Re-sort after sampling

cat("Sample size:", nrow(sample_clean_dated), "loans\n")

# ============================================================================
# STEP 3: PURGED K-FOLD CROSS-VALIDATION FUNCTION
# ============================================================================

cat("\n=== DEFINING PURGED K-FOLD CV FUNCTION ===\n")

purged_kfold_cv <- function(data, k = 5, embargo_pct = 0.05) {
  
  n <- nrow(data)
  embargo_size <- floor(n * embargo_pct)
  fold_size <- floor(n / k)
  
  folds <- list()
  
  for(i in 1:k) {
    # Test set: sequential block
    test_start <- (i - 1) * fold_size + 1
    test_end <- min(i * fold_size, n)
    
    test_indices <- test_start:test_end
    
    # Embargo: period AFTER test set
    embargo_start <- test_end + 1
    embargo_end <- min(test_end + embargo_size, n)
    embargo_indices <- if(embargo_start <= n) embargo_start:embargo_end else integer(0)
    
    # Training: everything BEFORE test set (excluding test and embargo)
    train_indices <- if(test_start > 1) {
      1:(test_start - 1)
    } else {
      integer(0)
    }
    
    # Also add data AFTER embargo period for later folds
    if(embargo_end < n && i < k) {
      post_embargo_start <- embargo_end + 1
      train_indices <- c(train_indices, post_embargo_start:n)
    }
    
    folds[[i]] <- list(
      train = train_indices,
      test = test_indices,
      embargo = embargo_indices,
      fold_num = i,
      test_date_range = c(
        min(data$issue_date[test_indices], na.rm = TRUE),
        max(data$issue_date[test_indices], na.rm = TRUE)
      )
    )
    
    cat(sprintf("Fold %d: Train=%d, Test=%d, Embargo=%d | Test dates: %s to %s\n", 
                i, 
                length(train_indices), 
                length(test_indices), 
                length(embargo_indices),
                folds[[i]]$test_date_range[1],
                folds[[i]]$test_date_range[2]))
  }
  
  return(folds)
}

# Create purged folds
cat("\nCreating purged K-folds (k=5, embargo=5% of data)...\n")
purged_folds <- purged_kfold_cv(sample_clean_dated, k = 5, embargo_pct = 0.05)

cat("\n✅ Created 5 purged folds with embargo period\n")

# ============================================================================
# STEP 4: PREPARE FEATURE MATRIX
# ============================================================================

cat("\n=== PREPARING FEATURE MATRIX ===\n")

# Remove date columns and target for modeling
feature_cols_clean <- setdiff(names(sample_clean_dated), 
                              c("default", "issue_date", "last_payment_date", "realized_annual_return"))

full_matrix_clean <- model.matrix(~ . - 1, 
                                  data = sample_clean_dated[, feature_cols_clean])
full_labels <- as.numeric(sample_clean_dated$default) - 1

cat("Feature matrix:", nrow(full_matrix_clean), "rows x", ncol(full_matrix_clean), "columns\n")

# ============================================================================
# STEP 5: RUN PURGED K-FOLD CV
# ============================================================================

cat("\n=== TRAINING WITH PURGED K-FOLD CV ===\n")
cat("This will take 10-15 minutes...\n\n")

cv_results_purged <- data.frame()

for(fold in purged_folds) {
  
  fold_num <- fold$fold_num
  cat(sprintf("\n--- Fold %d/%d ---\n", fold_num, length(purged_folds)))
  
  train_idx <- fold$train
  test_idx <- fold$test
  
  if(length(train_idx) == 0) {
    cat("Skipping fold (no training data)\n")
    next
  }
  
  # Create DMatrix
  dtrain_fold <- xgb.DMatrix(
    data = full_matrix_clean[train_idx, ],
    label = full_labels[train_idx]
  )
  
  dtest_fold <- xgb.DMatrix(
    data = full_matrix_clean[test_idx, ],
    label = full_labels[test_idx]
  )
  
  # Calculate scale_pos_weight
  neg_fold <- sum(full_labels[train_idx] == 0)
  pos_fold <- sum(full_labels[train_idx] == 1)
  scale_weight_fold <- neg_fold / pos_fold
  
  # Train model
  xgb_fold_model <- xgb.train(
    params = list(
      objective = "binary:logistic",
      eval_metric = "auc",
      max_depth = 6,
      eta = 0.1,
      subsample = 0.8,
      colsample_bytree = 0.8,
      min_child_weight = 1,
      scale_pos_weight = scale_weight_fold
    ),
    data = dtrain_fold,
    nrounds = 65,  # Use same as main model
    verbose = 0
  )
  
  # Predict
  fold_pred_prob <- predict(xgb_fold_model, dtest_fold)
  fold_actual <- full_labels[test_idx]
  
  # Metrics
  fold_pred_class <- ifelse(fold_pred_prob > 0.5, 1, 0)
  fold_conf <- table(Predicted = fold_pred_class, Actual = fold_actual)
  
  fold_acc <- sum(diag(fold_conf)) / sum(fold_conf)
  
  # AUC
  fold_roc <- roc(fold_actual, fold_pred_prob, quiet = TRUE)
  fold_auc <- as.numeric(auc(fold_roc))
  
  # Store results
  cv_results_purged <- rbind(cv_results_purged, data.frame(
    Fold = fold_num,
    Train_Size = length(train_idx),
    Test_Size = length(test_idx),
    Test_Start_Date = as.character(fold$test_date_range[1]),
    Test_End_Date = as.character(fold$test_date_range[2]),
    Accuracy = round(fold_acc * 100, 2),
    AUC = round(fold_auc, 4)
  ))
  
  cat(sprintf("Accuracy: %.2f%%, AUC: %.4f\n", fold_acc * 100, fold_auc))
}

# ============================================================================
# STEP 6: RUN STANDARD K-FOLD FOR COMPARISON
# ============================================================================

cat("\n\n=== RUNNING STANDARD K-FOLD CV FOR COMPARISON ===\n")

set.seed(123)
standard_folds <- createFolds(sample_clean_dated$default, k = 5)

cv_results_standard <- data.frame()

for(i in 1:length(standard_folds)) {
  
  cat(sprintf("Fold %d/%d...", i, length(standard_folds)))
  
  test_idx_std <- standard_folds[[i]]
  train_idx_std <- setdiff(1:nrow(sample_clean_dated), test_idx_std)
  
  dtrain_std <- xgb.DMatrix(
    data = full_matrix_clean[train_idx_std, ],
    label = full_labels[train_idx_std]
  )
  
  dtest_std <- xgb.DMatrix(
    data = full_matrix_clean[test_idx_std, ],
    label = full_labels[test_idx_std]
  )
  
  neg_std <- sum(full_labels[train_idx_std] == 0)
  pos_std <- sum(full_labels[train_idx_std] == 1)
  
  xgb_std_model <- xgb.train(
    params = list(
      objective = "binary:logistic",
      eval_metric = "auc",
      max_depth = 6,
      eta = 0.1,
      scale_pos_weight = neg_std / pos_std
    ),
    data = dtrain_std,
    nrounds = 65,
    verbose = 0
  )
  
  std_pred_prob <- predict(xgb_std_model, dtest_std)
  std_actual <- full_labels[test_idx_std]
  
  std_roc <- roc(std_actual, std_pred_prob, quiet = TRUE)
  std_auc <- as.numeric(auc(std_roc))
  
  std_pred_class <- ifelse(std_pred_prob > 0.5, 1, 0)
  std_conf <- table(Predicted = std_pred_class, Actual = std_actual)
  std_acc <- sum(diag(std_conf)) / sum(std_conf)
  
  cv_results_standard <- rbind(cv_results_standard, data.frame(
    Fold = i,
    Accuracy = round(std_acc * 100, 2),
    AUC = round(std_auc, 4)
  ))
  
  cat(sprintf(" AUC: %.4f\n", std_auc))
}

# ============================================================================
# STEP 7: RESULTS & COMPARISON
# ============================================================================

cat("\n\n============================================================\n")
cat("                    RESULTS SUMMARY\n")
cat("============================================================\n\n")

cat("📊 PURGED K-FOLD CV RESULTS:\n")
print(cv_results_purged)

cat("\n\nCV Statistics:\n")
cat(sprintf("  Mean Accuracy: %.2f%% (±%.2f%%)\n", 
            mean(cv_results_purged$Accuracy), sd(cv_results_purged$Accuracy)))
cat(sprintf("  Mean AUC: %.4f (±%.4f)\n", 
            mean(cv_results_purged$AUC), sd(cv_results_purged$AUC)))
cat(sprintf("  Min AUC: %.4f\n", min(cv_results_purged$AUC)))
cat(sprintf("  Max AUC: %.4f\n", max(cv_results_purged$AUC)))

cat("\n\n📊 STANDARD K-FOLD CV RESULTS:\n")
print(cv_results_standard)

cat("\n\nCV Statistics:\n")
cat(sprintf("  Mean Accuracy: %.2f%% (±%.2f%%)\n", 
            mean(cv_results_standard$Accuracy), sd(cv_results_standard$Accuracy)))
cat(sprintf("  Mean AUC: %.4f (±%.4f)\n", 
            mean(cv_results_standard$AUC), sd(cv_results_standard$AUC)))

# ============================================================================
# STEP 8: STATISTICAL COMPARISON
# ============================================================================

cat("\n\n============================================================\n")
cat("            STANDARD vs PURGED COMPARISON\n")
cat("============================================================\n\n")

bias <- mean(cv_results_standard$AUC) - mean(cv_results_purged$AUC)

cat(sprintf("Standard K-Fold Mean AUC: %.4f (±%.4f)\n", 
            mean(cv_results_standard$AUC), sd(cv_results_standard$AUC)))
cat(sprintf("Purged K-Fold Mean AUC:   %.4f (±%.4f)\n", 
            mean(cv_results_purged$AUC), sd(cv_results_purged$AUC)))
cat(sprintf("Difference (Bias):        %.4f (%.1f%%)\n\n", 
            bias, bias / mean(cv_results_purged$AUC) * 100))

if(bias > 0.02) {
  cat("⚠️  SIGNIFICANT LOOK-AHEAD BIAS DETECTED!\n")
  cat("Standard CV shows inflated performance due to temporal leakage.\n")
  cat("Use PURGED CV results as realistic performance estimate.\n")
} else if(bias > 0.005) {
  cat("⚠️  MODERATE LOOK-AHEAD BIAS\n")
  cat("Some temporal leakage exists but is relatively small.\n")
} else {
  cat("✅ MINIMAL TEMPORAL LEAKAGE\n")
  cat("Standard and Purged CV show similar performance.\n")
  cat("Temporal dependencies are weak in this dataset.\n")
}

# Paired t-test
if(nrow(cv_results_purged) == nrow(cv_results_standard)) {
  t_test <- t.test(cv_results_standard$AUC, cv_results_purged$AUC, paired = TRUE)
  cat(sprintf("\nPaired t-test p-value: %.4f\n", t_test$p.value))
  if(t_test$p.value < 0.05) {
    cat("The difference is statistically significant (p < 0.05)\n")
  } else {
    cat("The difference is not statistically significant (p >= 0.05)\n")
  }
}

# ============================================================================
# STEP 9: CREATE COMPARISON SUMMARY
# ============================================================================

cv_comparison_summary <- data.frame(
  Method = c("Standard K-Fold CV", "Purged K-Fold CV with Embargo"),
  Mean_AUC = c(
    round(mean(cv_results_standard$AUC), 4),
    round(mean(cv_results_purged$AUC), 4)
  ),
  Std_Dev = c(
    round(sd(cv_results_standard$AUC), 4),
    round(sd(cv_results_purged$AUC), 4)
  ),
  Min_AUC = c(
    round(min(cv_results_standard$AUC), 4),
    round(min(cv_results_purged$AUC), 4)
  ),
  Max_AUC = c(
    round(max(cv_results_standard$AUC), 4),
    round(max(cv_results_purged$AUC), 4)
  ),
  Bias = c(
    NA,
    round(bias, 4)
  )
)

cat("\n\n📊 COMPARISON SUMMARY:\n")
print(cv_comparison_summary)

# ============================================================================
# STEP 10: SAVE RESULTS
# ============================================================================

cat("\n\n=== SAVING RESULTS ===\n")

save(
  cv_results_purged,
  cv_results_standard,
  cv_comparison_summary,
  purged_folds,
  bias,
  file = "purged_kfold_results.RData"
)

cat("✅ Results saved to: purged_kfold_results.RData\n")

cat("\n\n============================================================\n")
cat("              PURGED K-FOLD CV COMPLETE!\n")
cat("============================================================\n")
cat("Mean Purged CV AUC:", round(mean(cv_results_purged$AUC), 4), "\n")
cat("Look-ahead bias:", round(bias, 4), "\n")
cat("\n✅ Results ready to integrate into dashboard!\n")
cat("============================================================\n\n")