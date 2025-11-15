import os
import unittest
import pandas as pd

from src.load_data import load_dataset
from src.clean_data import clean_dataset


class TestLoadAndClean(unittest.TestCase):
    def test_load_dataset_valid_path(self):
        repo_root = os.path.dirname(os.path.dirname(__file__))
        path = os.path.join(repo_root, "data", "patient_lab_results.csv")
        df = load_dataset(path)
        self.assertGreater(len(df), 0)
        self.assertIn("recent_hospital_visit", df.columns)

    def test_clean_dataset_removes_duplicates_and_fills_numeric(self):
        df = pd.DataFrame({
            "a": [1, 1, None, 3],
            "b": [None, 2, 2, 2],
            "c": ["x", "x", "y", "y"],
        })
        df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
        cleaned = clean_dataset(df)
        self.assertLess(len(cleaned), len(df))
        numeric_cols = cleaned.select_dtypes(include=["number"]).columns
        self.assertEqual(cleaned[numeric_cols].isnull().sum().sum(), 0)


if __name__ == "__main__":
    unittest.main()