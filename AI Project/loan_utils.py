"""
Utility Functions for Loan Approval ML Pipeline
Handles ZIP file extraction, data loading, and visualizations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import zipfile
import os
from pathlib import Path


class DataLoader:
    """
    Handles various data loading scenarios for the ML pipeline
    """
    
    @staticmethod
    def load_from_zip(zip_path):
        """
        Extract and load CSV from ZIP file
        
        Args:
            zip_path: Path to ZIP file
        
        Returns:
            DataFrame: Loaded dataset
        """
        print(f"📦 Extracting ZIP file: {zip_path}")
        
        # Create extraction directory
        extract_dir = Path(zip_path).parent / 'extracted_data'
        extract_dir.mkdir(exist_ok=True)
        
        # Extract ZIP
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)
            print(f"✓ Extracted to: {extract_dir}")
        
        # Find CSV files
        csv_files = list(extract_dir.glob('**/*.csv'))
        
        if not csv_files:
            raise FileNotFoundError("No CSV files found in ZIP archive")
        
        print(f"\n📄 Found {len(csv_files)} CSV file(s):")
        for idx, csv_file in enumerate(csv_files, 1):
            print(f"  {idx}. {csv_file.name} ({csv_file.stat().st_size / 1024:.2f} KB)")
        
        # Load the first CSV (or largest if multiple)
        if len(csv_files) > 1:
            csv_file = max(csv_files, key=lambda x: x.stat().st_size)
            print(f"\n📊 Loading largest file: {csv_file.name}")
        else:
            csv_file = csv_files[0]
            print(f"\n📊 Loading: {csv_file.name}")
        
        df = pd.read_csv(csv_file)
        print(f"✓ Dataset loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")
        
        return df
    
    @staticmethod
    def load_from_csv(csv_path):
        """
        Load data from CSV file
        
        Args:
            csv_path: Path to CSV file
        
        Returns:
            DataFrame: Loaded dataset
        """
        print(f"📊 Loading CSV: {csv_path}")
        df = pd.read_csv(csv_path)
        print(f"✓ Dataset loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")
        return df
    
    @staticmethod
    def load_from_kaggle():
        """
        Load dataset directly from Kaggle
        Requires kagglehub package
        
        Returns:
            DataFrame: Loaded dataset
        """
        try:
            import kagglehub
            from kagglehub import KaggleDatasetAdapter
            
            print("📥 Downloading from Kaggle...")
            df = kagglehub.load_dataset(
                KaggleDatasetAdapter.PANDAS,
                "anishdevedward/loan-approval-dataset",
                "",
            )
            print(f"✓ Dataset loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")
            return df
            
        except ImportError:
            print("❌ kagglehub not installed. Install with: pip install kagglehub")
            return None
        except Exception as e:
            print(f"❌ Failed to load from Kaggle: {e}")
            return None


class Visualizer:
    """
    Creates professional visualizations for banking ML models
    """
    
    @staticmethod
    def plot_target_distribution(df, target_col='loan_approved', save_path=None):
        """
        Visualize target variable distribution
        """
        plt.figure(figsize=(10, 6))
        
        # Handle 0/1 or Boolean targets
        target_series = df[target_col].copy()
        if target_series.dtype != 'object':
            target_series = target_series.map({1: 'Approved', 0: 'Rejected', True: 'Approved', False: 'Rejected'})
        
        target_counts = target_series.value_counts()
        
        # Better color mapping: Approved=Green, Rejected=Red
        color_map = {'Approved': '#2ecc71', 'Rejected': '#e74c3c'}
        plot_colors = [color_map.get(label, '#3498db') for label in target_counts.index]

        # Bar plot
        ax = target_counts.plot(kind='bar', color=plot_colors, edgecolor='black', linewidth=1.5)
        plt.title('Loan Approval Distribution', fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('Loan Status', fontsize=12, fontweight='bold')
        plt.ylabel('Count', fontsize=12, fontweight='bold')
        plt.xticks(rotation=0)
        
        # Add value labels on bars
        for i, v in enumerate(target_counts):
            pct = (v / len(df)) * 100
            ax.text(i, v + (max(target_counts)*0.02), f'{v:,}\n({pct:.1f}%)', 
                   ha='center', va='bottom', fontweight='bold', fontsize=11)
        
        # Add y-axis padding
        if len(target_counts) > 0:
            plt.ylim(0, max(target_counts) * 1.15)
            
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")
        
        plt.show()
    
    @staticmethod
    def plot_numerical_distributions(df, save_path=None):
        """
        Visualize distributions of numerical features
        """
        numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Remove target if present (if it's 0/1)
        if 'loan_approved' in numerical_cols:
            numerical_cols.remove('loan_approved')
        
        n_cols = len(numerical_cols)
        if n_cols == 0:
            print("No numerical columns to plot.")
            return

        n_rows = (n_cols + 2) // 3
        
        fig, axes = plt.subplots(n_rows, 3, figsize=(15, 5 * n_rows))
        axes = axes.flatten() if n_cols > 1 else [axes]
        
        for idx, col in enumerate(numerical_cols):
            axes[idx].hist(df[col].dropna(), bins=30, color='skyblue', 
                          edgecolor='black', alpha=0.7)
            axes[idx].set_title(f'Distribution of {col}', fontweight='bold')
            axes[idx].set_xlabel(col)
            axes[idx].set_ylabel('Frequency')
            axes[idx].grid(axis='y', alpha=0.3)
        
        # Hide empty subplots
        for idx in range(n_cols, len(axes)):
            axes[idx].axis('off')
        
        plt.suptitle('Feature Distributions', fontsize=16, fontweight='bold', y=1.00)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")
        
        plt.show()
    
    @staticmethod
    def plot_correlation_matrix(df, save_path=None):
        """
        Create correlation heatmap for numerical features
        """
        # Select numerical columns including target if it's numerical
        numerical_df = df.select_dtypes(include=[np.number])
        
        plt.figure(figsize=(12, 10))
        
        # Calculate correlation matrix
        corr_matrix = numerical_df.corr()
        
        # Mask for the upper triangle
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        
        # Create heatmap
        sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='coolwarm', 
                   center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8},
                   annot_kws={"size": 10, "weight": "bold"})
        
        plt.title('Feature Correlation Matrix', fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")
        
        plt.show()
    
    @staticmethod
    def plot_feature_importance(feature_importance_df, save_path=None):
        """
        Visualize feature importance
        """
        plt.figure(figsize=(10, 8))
        
        # Sort by importance
        df_sorted = feature_importance_df.sort_values('Importance', ascending=True)
        
        # Create horizontal bar plot with gradient-like visual
        bars = plt.barh(df_sorted['Feature'], df_sorted['Importance'], 
                color=sns.color_palette("viridis", len(df_sorted)), edgecolor='black', linewidth=1)
        
        plt.xlabel('Importance Score', fontsize=12, fontweight='bold')
        plt.ylabel('Features', fontsize=12, fontweight='bold')
        plt.title('Feature Importance Rankings', fontsize=16, fontweight='bold', pad=20)
        plt.grid(axis='x', alpha=0.3)
        
        # Add value labels
        for i, v in enumerate(df_sorted['Importance']):
            plt.text(v, i, f' {v:.4f}', va='center', fontsize=10)

        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")
        
        plt.show()
    
    @staticmethod
    def plot_confusion_matrix(y_true, y_pred, class_names, save_path=None):
        """
        Create professional confusion matrix visualization
        """
        from sklearn.metrics import confusion_matrix
        
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_names, yticklabels=class_names,
                   cbar_kws={'label': 'Count'}, linewidths=2, linecolor='black',
                   annot_kws={"size": 14, "weight": "bold"})
        
        plt.title('Confusion Matrix', fontsize=16, fontweight='bold', pad=20)
        plt.ylabel('Actual Label', fontsize=12, fontweight='bold')
        plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")
        
        plt.show()
    
    @staticmethod
    def plot_model_comparison(results_df, save_path=None):
        """
        Compare multiple models across metrics
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        
        for idx, (ax, metric) in enumerate(zip(axes.flatten(), metrics)):
            results_sorted = results_df.sort_values(metric, ascending=True)
            
            bars = ax.barh(results_sorted['Model'], results_sorted[metric], 
                          color='steelblue', edgecolor='black', linewidth=1.5)
            
            # Color the best model differently
            best_idx = results_sorted[metric].idxmax()
            best_pos = list(results_sorted.index).index(best_idx)
            bars[best_pos].set_color('gold')
            bars[best_pos].set_edgecolor('darkgoldenrod')
            
            ax.set_xlabel(metric, fontsize=11, fontweight='bold')
            ax.set_title(f'{metric} Comparison', fontsize=13, fontweight='bold')
            ax.set_xlim(0, 1.1)
            ax.grid(axis='x', alpha=0.3)
            
            # Add value labels
            for i, v in enumerate(results_sorted[metric]):
                ax.text(v + 0.01, i, f'{v:.3f}', va='center', fontweight='bold')
        
        plt.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")
        
        plt.show()
    
    @staticmethod
    def plot_roc_curves(models, X_test, y_test, X_test_scaled=None, save_path=None):
        """
        Plot ROC curves for multiple models
        """
        from sklearn.metrics import roc_curve, auc
        
        plt.figure(figsize=(10, 8))
        
        for name, model in models.items():
            # Get predictions
            try:
                if name == 'Logistic Regression' and X_test_scaled is not None:
                    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
                else:
                    y_pred_proba = model.predict_proba(X_test)[:, 1]
                
                # Calculate ROC curve
                fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
                roc_auc = auc(fpr, tpr)
                
                # Plot
                plt.plot(fpr, tpr, linewidth=2, 
                        label=f'{name} (AUC = {roc_auc:.3f})')
            except Exception as e:
                print(f"Skipping ROC for {name}: {e}")
        
        # Plot diagonal
        plt.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Random Classifier')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12, fontweight='bold')
        plt.ylabel('True Positive Rate', fontsize=12, fontweight='bold')
        plt.title('ROC Curves - Model Comparison', fontsize=16, fontweight='bold', pad=20)
        plt.legend(loc="lower right", fontsize=10)
        plt.grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")
        
        plt.show()


def create_sample_dataset(n_samples=1000, save_path='sample_loan_data.csv'):
    """
    Create a synthetic loan approval dataset for testing
    Useful if you don't have the actual dataset
    """
    np.random.seed(42)
    
    # Generate synthetic data
    data = {
        "name": [f"Applicant_{i:04d}" for i in range(n_samples)], # Updated col name
        'city': np.random.choice(['New York', 'Los Angeles', 'Chicago', 'Houston', 'Phoenix'], n_samples),
        'income': np.random.randint(30000, 150000, n_samples),
        'credit_score': np.random.randint(300, 850, n_samples), # Updated range
        'loan_amount': np.random.randint(10000, 500000, n_samples), # Updated range
        'years_employed': np.random.randint(0, 30, n_samples),
        'points': np.random.randint(0, 60, n_samples) # Updated range
    }
    
    df = pd.DataFrame(data)
    
    # Create target variable based on realistic rules (0/1)
    df['loan_approved'] = 0
    
    # Approval logic (simplified credit scoring)
    approval_score = (
        (df['credit_score'] / 850) * 40 +  # Credit score weight: 40%
        (df['income'] / 150000) * 30 +      # Income weight: 30%
        (df['years_employed'] / 30) * 20 +  # Employment weight: 20%
        (df['points'] / 60) * 10            # Points weight: 10%
    )
    
    # Approve if score > 50 and loan_amount/income ratio < 5
    df.loc[
        (approval_score > 50) & 
        (df['loan_amount'] / df['income'] < 5), 
        'loan_approved'
    ] = 1
    
    # Save to CSV
    df.to_csv(save_path, index=False)
    print(f"✓ Sample dataset created: {save_path}")
    print(f"  Samples: {n_samples}")
    print(f"  Approved: {(df['loan_approved'] == 1).sum()}")
    print(f"  Rejected: {(df['loan_approved'] == 0).sum()}")
    
    return df


# Example usage
if __name__ == "__main__":
    print("Utility Functions for Loan Approval ML Pipeline")
    print("=" * 70)
    print("\nAvailable Functions:")
    print("  1. DataLoader.load_from_zip(zip_path)")
    print("  2. DataLoader.load_from_csv(csv_path)")
    print("  3. DataLoader.load_from_kaggle()")
    print("  4. create_sample_dataset(n_samples=1000)")
    print("  5. Visualizer - various plotting functions")
    print("\nExample:")
    print("  df = DataLoader.load_from_csv('loan_data.csv')")
    print("  Visualizer.plot_target_distribution(df)")