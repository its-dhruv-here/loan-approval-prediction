import unittest
import pandas as pd
import numpy as np
import os
from loan_approval_ml_pipeline import LoanApprovalModel
import config

class TestLoanApprovalPipeline(unittest.TestCase):
    
    def setUp(self):
        """Create a synthetic dataset for testing"""
        self.test_csv = 'test_loan_data.csv'
        data = {
            'name': [f'User_{i}' for i in range(100)],
            'city': np.random.choice(['CityA', 'CityB', 'CityC'], 100),
            'income': np.random.uniform(30000, 100000, 100),
            'credit_score': np.random.randint(300, 850, 100),
            'loan_amount': np.random.uniform(10000, 500000, 100),
            'years_employed': np.random.randint(0, 30, 100),
            'points': np.random.randint(0, 60, 100),
            'loan_approved': np.random.choice([True, False], 100)
        }
        self.df = pd.DataFrame(data)
        self.df.to_csv(self.test_csv, index=False)
        self.model = LoanApprovalModel()
        
    def tearDown(self):
        """Clean up test files"""
        if os.path.exists(self.test_csv):
            os.remove(self.test_csv)
            
    def test_load_data(self):
        """Test data loading"""
        df = self.model.load_data(file_path=self.test_csv)
        self.assertIsNotNone(df)
        self.assertEqual(len(df), 100)
        self.assertEqual(len(df.columns), 8)
        
    def test_clean_data(self):
        """Test data cleaning and pii dropping"""
        self.model.load_data(file_path=self.test_csv)
        cleaned_df = self.model.clean_data()
        
        # Check PII dropped
        self.assertNotIn('name', cleaned_df.columns)
        
        # Check target converted
        self.assertTrue(pd.api.types.is_numeric_dtype(cleaned_df['loan_approved']))
        
    def test_model_training(self):
        """Test end-to-end model training"""
        self.model.load_data(file_path=self.test_csv)
        self.model.clean_data()
        self.model.train_models()
        
        # Check if models are trained
        self.assertEqual(len(self.model.models), 4)
        for name in config.MODEL_CONFIGS.keys():
            self.assertIn(name, self.model.models)
            
    def test_evaluation(self):
        """Test evaluation metrics generation"""
        self.model.load_data(file_path=self.test_csv)
        self.model.clean_data()
        self.model.train_models()
        self.model.evaluate_models()
        
        self.assertIsNotNone(self.model.results_df)
        self.assertFalse(self.model.results_df.empty)

if __name__ == '__main__':
    unittest.main()
