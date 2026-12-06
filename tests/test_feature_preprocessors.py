"""
Unit tests for leakage-free ClinicalFeaturePreprocessor.
Verifies src/features/preprocessors.py across:
- Zero fold leakage (validation split never influences train medians/means/scales)
- Exact median imputation and StandardScaler math for numpy arrays and DataFrames
- All-NaN column edge case handling
- Transform-before-fit RuntimeError guard and dimension mismatch ValueError guard
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.preprocessors import ClinicalFeaturePreprocessor


class TestClinicalFeaturePreprocessor(unittest.TestCase):
    """Test suite for ClinicalFeaturePreprocessor."""

    def test_zero_fold_leakage_between_train_and_val(self):
        """Verify validation split values and NaNs never leak into train statistics."""
        X_train = pd.DataFrame({
            "spo2": [90.0, 92.0, 94.0, np.nan],
            "heart_rate": [70.0, 80.0, 90.0, 80.0],
        }, index=[10, 11, 12, 13])

        # Extreme validation split that would heavily skew mean/std/median if leaked
        X_val_extreme = pd.DataFrame({
            "spo2": [50.0, np.nan],
            "heart_rate": [200.0, 220.0],
        }, index=[20, 21])

        prep = ClinicalFeaturePreprocessor()
        X_train_t = prep.fit_transform(X_train)

        # Capture learned parameters right after fit on train
        learned_medians = prep.medians_.copy()
        learned_mean = prep.scaler_.mean_.copy()
        learned_scale = prep.scaler_.scale_.copy()

        # Train median for spo2 is median([90, 92, 94]) = 92.0
        self.assertAlmostEqual(learned_medians[0], 92.0, places=6)
        self.assertAlmostEqual(learned_medians[1], 80.0, places=6)

        X_val_t = prep.transform(X_val_extreme)

        # Learned statistics must remain identical after transforming validation fold
        self.assertTrue(np.allclose(prep.medians_, learned_medians))
        self.assertTrue(np.allclose(prep.scaler_.mean_, learned_mean))
        self.assertTrue(np.allclose(prep.scaler_.scale_, learned_scale))

        # Index 21 has NaN spo2 -> imputed to train median (92.0), which equals train mean (92.0) -> z = 0.0
        self.assertIsInstance(X_val_t, pd.DataFrame)
        self.assertEqual(list(X_val_t.index), [20, 21])
        self.assertEqual(list(X_val_t.columns), ["spo2", "heart_rate"])
        self.assertAlmostEqual(X_val_t.loc[21, "spo2"], 0.0, places=6)
        self.assertAlmostEqual(X_train_t.loc[13, "spo2"], 0.0, places=6)

    def test_exact_scaling_and_imputation_numpy_array(self):
        """Verify exact median imputation and z-score scaling on numpy arrays."""
        X = np.array([
            [10.0, 1.0],
            [20.0, 2.0],
            [30.0, 3.0],
            [np.nan, 2.0],
        ])
        prep = ClinicalFeaturePreprocessor()
        out = prep.fit_transform(X)

        self.assertIsInstance(out, np.ndarray)
        self.assertEqual(out.shape, (4, 2))
        # Col 0 median = 20.0 -> imputed=[10, 20, 30, 20], mean=20, std=sqrt((100+0+100+0)/4)=sqrt(50)
        expected_col0 = (np.array([10.0, 20.0, 30.0, 20.0]) - 20.0) / np.sqrt(50.0)
        self.assertTrue(np.allclose(out[:, 0], expected_col0))
        self.assertAlmostEqual(float(np.mean(out[:, 0])), 0.0, places=6)

    def test_all_nan_column_handled_gracefully(self):
        """Verify an all-NaN training column falls back cleanly without NaNs or shape loss."""
        X_train = pd.DataFrame({
            "valid_col": [10.0, 20.0, 30.0],
            "all_nan_col": [np.nan, np.nan, np.nan],
        })
        X_val = pd.DataFrame({
            "valid_col": [20.0, np.nan],
            "all_nan_col": [np.nan, 5.0],
        })

        prep = ClinicalFeaturePreprocessor(all_nan_fill_value=0.0)
        out_train = prep.fit_transform(X_train)
        out_val = prep.transform(X_val)

        self.assertEqual(out_train.shape, (3, 2))
        self.assertEqual(out_val.shape, (2, 2))
        self.assertFalse(out_train.isna().any().any())
        self.assertFalse(out_val.isna().any().any())
        self.assertTrue(bool(prep.all_nan_columns_[1]))
        self.assertFalse(bool(prep.all_nan_columns_[0]))

    def test_transform_before_fit_and_shape_mismatch_guards(self):
        """Verify RuntimeError before fit() and ValueError on wrong feature count."""
        prep = ClinicalFeaturePreprocessor()
        X = np.array([[1.0, 2.0], [3.0, 4.0]])

        with self.assertRaises(RuntimeError):
            prep.transform(X)

        prep.fit(X)
        with self.assertRaises(ValueError):
            prep.transform(np.array([[1.0, 2.0, 3.0]]))


if __name__ == "__main__":
    unittest.main()
