
import matplotlib
matplotlib.use('Agg')
import pandas as pd
import numpy as np
import os
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from loan_utils import Visualizer

def test_roc_curve():
    print("Testing ROC Curve Visualization...")
    
    # Create dummy data
    np.random.seed(42)
    X = np.random.rand(100, 5)
    y = np.random.randint(0, 2, 100)
    
    # Train dummy models
    models = {}
    
    # Model 1: Logistic Regression (Pipeline)
    lr = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression())
    ])
    lr.fit(X, y)
    models['Logistic Regression'] = lr
    
    # Model 2: Random Forest
    rf = RandomForestClassifier()
    rf.fit(X, y)
    models['Random Forest'] = rf
    
    # Test ROC Curve
    print("Generating ROC Curve...")
    try:
        Visualizer.plot_roc_curves(
            models, 
            X, 
            y, 
            save_path='test_roc_curve.png'
        )
        print("✓ ROC Curve generated successfully")
    except Exception as e:
        print(f"✗ FAILED: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_roc_curve()
