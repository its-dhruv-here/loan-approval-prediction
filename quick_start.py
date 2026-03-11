"""
QUICK START SCRIPT - HDFC Bank Loan Approval Prediction
==========================================================

This script provides multiple ways to run the ML pipeline:
1. With Kaggle dataset (automatic download)
2. With your own CSV file
3. With a ZIP file containing CSV
4. With sample synthetic data (for testing)

Choose the method that works best for you!
"""

from loan_approval_ml_pipeline import LoanApprovalModel
from loan_utils import DataLoader, Visualizer, create_sample_dataset
import os


def run_with_kaggle():
    """
    Method 1: Load from Kaggle (requires internet & kagglehub)
    """
    print("\n" + "=" * 70)
    print("METHOD 1: Loading from Kaggle")
    print("=" * 70)
    
    try:
        df = DataLoader.load_from_kaggle()
        if df is not None:
            return run_pipeline(df)
        else:
            print("❌ Failed to load from Kaggle")
            return None
    except Exception as e:
        print(f"❌ Error: {e}")
        return None


def run_with_csv(csv_path):
    """
    Method 2: Load from CSV file
    
    Args:
        csv_path: Path to your CSV file
    """
    print("\n" + "=" * 70)
    print("METHOD 2: Loading from CSV")
    print("=" * 70)
    
    try:
        df = DataLoader.load_from_csv(csv_path)
        return run_pipeline(df)
    except Exception as e:
        print(f"❌ Error: {e}")
        return None


def run_with_zip(zip_path):
    """
    Method 3: Load from ZIP file
    
    Args:
        zip_path: Path to your ZIP file containing CSV
    """
    print("\n" + "=" * 70)
    print("METHOD 3: Loading from ZIP")
    print("=" * 70)
    
    try:
        df = DataLoader.load_from_zip(zip_path)
        return run_pipeline(df)
    except Exception as e:
        print(f"❌ Error: {e}")
        return None


def run_with_sample_data(n_samples=1000):
    """
    Method 4: Create and use synthetic data (for testing)
    
    Args:
        n_samples: Number of samples to generate
    """
    print("\n" + "=" * 70)
    print("METHOD 4: Creating Synthetic Dataset")
    print("=" * 70)
    
    try:
        df = create_sample_dataset(n_samples=n_samples)
        return run_pipeline(df)
    except Exception as e:
        print(f"❌ Error: {e}")
        return None


def run_pipeline(df):
    """
    Execute the complete ML pipeline
    
    Args:
        df: DataFrame with loan application data
    
    Returns:
        Trained LoanApprovalModel instance
    """
    print("""
    ╔════════════════════════════════════════════════════════════════╗
    ║                                                                ║
    ║         HDFC BANK - LOAN APPROVAL PREDICTION SYSTEM           ║
    ║                                                                ║
    ║              Production ML Classification Model                ║
    ║                                                                ║
    ╚════════════════════════════════════════════════════════════════╝
    """)
    
    # Initialize model
    loan_model = LoanApprovalModel()
    
    # Load data
    loan_model.load_data(df=df)
    
    # Execute pipeline
    print("\n🚀 Starting ML Pipeline...")
    
    # Step 1-2: EDA
    loan_model.explore_data()
    
    # Visualizations (optional but recommended)
    print("\n📊 Creating visualizations...")
    try:
        Visualizer.plot_target_distribution(loan_model.df, save_path='target_distribution.png')
        Visualizer.plot_correlation_matrix(loan_model.df, save_path='correlation_matrix.png')
    except Exception as e:
        print(f"⚠ Visualization warning: {e}")
    
    # Step 3-5: Data preparation
    loan_model.clean_data()
    loan_model.encode_features()
    loan_model.prepare_train_test_split()
    
    # Step 6-7: Training and evaluation
    loan_model.train_models()
    loan_model.evaluate_models()
    
    # Visualize model comparison
    try:
        Visualizer.plot_model_comparison(loan_model.results_df, 
                                        save_path='model_comparison.png')
    except Exception as e:
        print(f"⚠ Visualization warning: {e}")
    
    # Step 8-9: Best model selection and interpretation
    loan_model.select_best_model()
    loan_model.show_feature_importance()
    
    # Visualize feature importance
    if hasattr(loan_model, 'feature_importance_df'):
        try:
            Visualizer.plot_feature_importance(loan_model.feature_importance_df,
                                             save_path='feature_importance.png')
        except Exception as e:
            print(f"⚠ Visualization warning: {e}")
    
    # ROC Curves
    try:
        Visualizer.plot_roc_curves(
            loan_model.models, 
            loan_model.X_test, 
            loan_model.y_test,
            loan_model.X_test_scaled,
            save_path='roc_curves.png'
        )
    except Exception as e:
        print(f"⚠ Visualization warning: {e}")
    
    # Step 10: Test predictions
    print("\n" + "=" * 70)
    print("TESTING WITH SAMPLE APPLICANTS")
    print("=" * 70)
    
    # Test Case 1: High credit score applicant (should be approved)
    print("\n--- Test Case 1: Strong Applicant ---")
    strong_applicant = {
        'city': 'New York',
        'income': 120000,
        'credit_score': 780,
        'loan_amount': 350000,
        'years_employed': 8,
        'points': 9.2
    }
    loan_model.predict_new_applicant(strong_applicant)
    
    # Test Case 2: Low credit score applicant (likely rejected)
    print("\n--- Test Case 2: Weak Applicant ---")
    weak_applicant = {
        'city': 'Houston',
        'income': 45000,
        'credit_score': 590,
        'loan_amount': 250000,
        'years_employed': 2,
        'points': 4.5
    }
    loan_model.predict_new_applicant(weak_applicant)
    
    # Test Case 3: Moderate applicant
    print("\n--- Test Case 3: Moderate Applicant ---")
    moderate_applicant = {
        'city': 'Chicago',
        'income': 75000,
        'credit_score': 680,
        'loan_amount': 200000,
        'years_employed': 5,
        'points': 7.0
    }
    loan_model.predict_new_applicant(moderate_applicant)
    
    # Generate comprehensive report
    loan_model.generate_report()
    
    print("\n" + "=" * 70)
    print("✓ ML PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 70)
    print("\n📁 Generated Files:")
    print("  • loan_model_report.txt - Comprehensive model report")
    print("  • target_distribution.png - Target variable visualization")
    print("  • correlation_matrix.png - Feature correlations")
    print("  • model_comparison.png - Model performance comparison")
    print("  • feature_importance.png - Important features")
    print("  • roc_curves.png - ROC curves for all models")
    
    print("\n🎯 Model Performance Summary:")
    print(f"  Best Model: {loan_model.best_model_name}")
    best_results = loan_model.results_df[loan_model.results_df['Model'] == loan_model.best_model_name].iloc[0]
    print(f"  Accuracy: {best_results['Accuracy']:.4f} ({best_results['Accuracy']*100:.2f}%)")
    print(f"  F1-Score: {best_results['F1-Score']:.4f} ({best_results['F1-Score']*100:.2f}%)")
    print(f"  ROC-AUC: {best_results['ROC-AUC']:.4f} ({best_results['ROC-AUC']*100:.2f}%)")
    
    print("\n📋 Next Steps:")
    print("  1. Review the generated report and visualizations")
    print("  2. Validate predictions with domain experts")
    print("  3. Deploy model to production environment")
    print("  4. Set up monitoring dashboards")
    print("  5. Schedule regular model retraining")
    
    return loan_model


def interactive_mode():
    """
    Interactive mode - asks user which method to use
    """
    print("""
    ╔════════════════════════════════════════════════════════════════╗
    ║                                                                ║
    ║     HDFC BANK - LOAN APPROVAL PREDICTION QUICK START          ║
    ║                                                                ║
    ╚════════════════════════════════════════════════════════════════╝
    
    Choose how you want to load the data:
    
    1. Load from Kaggle (automatic download)
    2. Load from CSV file
    3. Load from ZIP file
    4. Create sample synthetic data (for testing)
    
    """)
    
    choice = input("Enter your choice (1-4): ").strip()
    
    if choice == '1':
        return run_with_kaggle()
    
    elif choice == '2':
        csv_path = input("Enter path to CSV file: ").strip()
        return run_with_csv(csv_path)
    
    elif choice == '3':
        zip_path = input("Enter path to ZIP file: ").strip()
        return run_with_zip(zip_path)
    
    elif choice == '4':
        n_samples = input("Enter number of samples to generate (default 1000): ").strip()
        n_samples = int(n_samples) if n_samples else 1000
        return run_with_sample_data(n_samples)
    
    else:
        print("❌ Invalid choice!")
        return None


if __name__ == "__main__":
    # Run in interactive mode
    model = interactive_mode()
    
    # Alternative: Direct execution (uncomment one of these)
    
    # Option 1: Use Kaggle
    # model = run_with_kaggle()
    
    # Option 2: Use your CSV file
    # model = run_with_csv('path/to/your/loan_data.csv')
    
    # Option 3: Use ZIP file
    # model = run_with_zip('path/to/your/loan_data.zip')
    
    # Option 4: Use synthetic data (for testing)
