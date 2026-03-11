import matplotlib
matplotlib.use('Agg')
import pandas as pd
import numpy as np
import os
from loan_utils import Visualizer, create_sample_dataset

def test_visualizations():
    print("Testing Visualizations...")
    
    # Create sample data
    df = create_sample_dataset(n_samples=100, save_path='test_viz_data.csv')
    
    # Test Target Distribution
    print("\n1. Testing Target Distribution Plot...")
    try:
        Visualizer.plot_target_distribution(df, save_path='viz_target_dist.png')
    except Exception as e:
        print(f"FAILED: {e}")

    # Test Numerical Distributions
    print("\n2. Testing Numerical Distributions Plot...")
    try:
        Visualizer.plot_numerical_distributions(df, save_path='viz_num_dist.png')
    except Exception as e:
        print(f"FAILED: {e}")

    # Test Correlation Matrix
    print("\n3. Testing Correlation Matrix Plot...")
    try:
        Visualizer.plot_correlation_matrix(df, save_path='viz_corr_matrix.png')
    except Exception as e:
        print(f"FAILED: {e}")
        
    # Clean up
    for file in ['test_viz_data.csv', 'viz_target_dist.png', 'viz_num_dist.png', 'viz_corr_matrix.png']:
        if os.path.exists(file):
            os.remove(file)
            print(f"Cleaned up {file}")

    print("\n✓ Visualization tests completed.")

if __name__ == "__main__":
    test_visualizations()
