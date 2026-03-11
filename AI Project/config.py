"""
Configuration File for HDFC Bank Loan Approval Model
======================================================
Centralized configuration for model hyperparameters,
data processing settings, and deployment configurations.
"""

import logging
import os

# ==============================================================================
# DATA CONFIGURATION
# ==============================================================================

DATA_CONFIG = {
    # Random seed for reproducibility
    'RANDOM_STATE': 42,
    
    # Train-test split ratio
    'TEST_SIZE': 0.2,
    
    # Credit score valid range
    'CREDIT_SCORE_MIN': 300,
    'CREDIT_SCORE_MAX': 850,
    
    # New Schema configuration
    'TARGET_COLUMN': 'loan_approved',
    'DROP_COLUMNS': ['name'],  # PII to drop
    'CATEGORICAL_COLUMNS': ['city'],
    'NUMERICAL_COLUMNS': ['income', 'credit_score', 'loan_amount', 'years_employed', 'points'],
    
    # Schema validation
    'EXPECTED_COLUMNS': [
        'name', 'city', 'income', 'credit_score', 
        'loan_amount', 'years_employed', 'points', 'loan_approved'
    ]
}


# ==============================================================================
# LOGGING CONFIGURATION
# ==============================================================================

def setup_logging(log_file='loan_model.log'):
    """Configure logging for the application"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger('LoanModel')


# ==============================================================================
# MODEL HYPERPARAMETERS
# ==============================================================================

MODEL_CONFIGS = {
    'Logistic Regression': {
        'max_iter': 1000,
        'random_state': 42,
        'class_weight': 'balanced',
        'solver': 'liblinear',
        'C': 1.0
    },
    'Random Forest': {
        'n_estimators': 200,
        'max_depth': 15,
        'min_samples_split': 10,
        'min_samples_leaf': 5,
        'random_state': 42,
        'class_weight': 'balanced',
        'n_jobs': -1
    },
    'Gradient Boosting': {
        'n_estimators': 200,
        'learning_rate': 0.1,
        'max_depth': 5,
        'min_samples_split': 10,
        'min_samples_leaf': 5,
        'random_state': 42
    },
    'Decision Tree': {
        'max_depth': 10,
        'min_samples_split': 20,
        'min_samples_leaf': 10,
        'random_state': 42,
        'class_weight': 'balanced'
    }
}


# ==============================================================================
# EVALUATION METRICS
# ==============================================================================

EVALUATION_CONFIG = {
    'PRIMARY_METRIC': 'F1-Score',
    'METRICS': ['accuracy', 'precision', 'recall', 'f1', 'roc_auc'],
    'CV_FOLDS': 5,
}

if __name__ == "__main__":
    print("Configuration loaded successfully.")