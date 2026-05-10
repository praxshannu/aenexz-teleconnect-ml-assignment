import os
import tempfile
import unittest
import pandas as pd
from src.preprocessing import load_and_preprocess_data


class TestPreprocessing(unittest.TestCase):
    def test_load_and_preprocess_data(self):
        data = {
            'customerID': ['0001', '0002', '0003', '0004'],
            'gender': ['Male', 'Female', 'Female', 'Male'],
            'SeniorCitizen': [0, 1, 0, 1],
            'Partner': ['Yes', 'No', 'No', 'Yes'],
            'Dependents': ['No', 'No', 'Yes', 'No'],
            'tenure': [1, 5, 10, 0],
            'MonthlyCharges': [25.0, 50.0, 75.0, 100.0],
            'TotalCharges': ['25.0', '', '750.0', '0.0'],
            'Churn': ['No', 'Yes', 'No', 'Yes']
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = os.path.join(temp_dir, 'input.csv')
            output_path = os.path.join(temp_dir, 'processed.csv')
            pd.DataFrame(data).to_csv(input_path, index=False)
            initial_shape, missing_count, median = load_and_preprocess_data(input_path, output_path)

            self.assertEqual(initial_shape, (4, 9))
            self.assertEqual(missing_count, 1)
            self.assertTrue(os.path.exists(output_path))
            processed = pd.read_csv(output_path)
            self.assertEqual(processed['TotalCharges'].isna().sum(), 0)


if __name__ == '__main__':
    unittest.main()
