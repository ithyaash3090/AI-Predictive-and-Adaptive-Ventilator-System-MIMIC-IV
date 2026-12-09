"""
Unit tests for tree-based hyperparameter grid search configuration.
Verifies configs/model_params.json and src/models/params_config.py across:
- JSON schema structure and required sections (random_forest, lightgbm, xgboost)
- Reproducibility (random_state=42) and early_stopping_rounds
- Numeric parameter types and computational/clinical bounds
- Validation rejection of out-of-bounds or incomplete configurations
"""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.params_config import (
    BOOSTING_MODELS,
    DEFAULT_MODEL_PARAMS_PATH,
    REQUIRED_MODELS,
    get_model_default_params,
    get_model_param_grid,
    load_model_params,
    validate_model_params,
)


class TestModelParamsConfig(unittest.TestCase):
    """Test suite for configs/model_params.json and params_config validator."""

    def test_load_model_params_valid_structure_and_keys(self):
        """Verify configs/model_params.json loads cleanly with all required sections."""
        self.assertTrue(DEFAULT_MODEL_PARAMS_PATH.is_file())
        config = load_model_params()
        self.assertIn("models", config)

        for model_name in REQUIRED_MODELS:
            self.assertIn(model_name, config["models"])
            defaults = get_model_default_params(model_name)
            grid = get_model_param_grid(model_name)

            self.assertEqual(defaults["random_state"], 42)
            self.assertGreater(defaults["n_estimators"], 0)
            self.assertIsInstance(defaults["n_estimators"], int)
            self.assertGreater(len(grid), 0)

            if model_name in BOOSTING_MODELS:
                self.assertIn("early_stopping_rounds", defaults)
                self.assertGreater(defaults["early_stopping_rounds"], 0)
                self.assertGreater(defaults["learning_rate"], 0.0)
                self.assertLessEqual(defaults["learning_rate"], 1.0)

    def test_param_grid_types_and_ranges(self):
        """Verify grid-search candidate lists contain valid types and bounded values."""
        config = load_model_params()
        for model_name in REQUIRED_MODELS:
            grid = config["models"][model_name]["param_grid"]
            for param_name, candidates in grid.items():
                self.assertIsInstance(candidates, list, f"{model_name}.{param_name} must be list")
                self.assertGreater(len(candidates), 0)
                if param_name in ("learning_rate", "subsample", "colsample_bytree"):
                    for val in candidates:
                        self.assertGreater(val, 0.0)
                        self.assertLessEqual(val, 1.0)
                if param_name == "n_estimators":
                    for val in candidates:
                        self.assertIsInstance(val, int)
                        self.assertGreater(val, 0)

    def test_validation_rejects_invalid_bounds_and_missing_keys(self):
        """Verify validate_model_params raises ValueError on invalid configs."""
        base_cfg = load_model_params()

        # Out-of-bounds learning_rate (> 1.0)
        bad_lr = copy.deepcopy(base_cfg)
        bad_lr["models"]["xgboost"]["default_params"]["learning_rate"] = 1.5
        with self.assertRaises(ValueError):
            validate_model_params(bad_lr)

        # Wrong random_state
        bad_seed = copy.deepcopy(base_cfg)
        bad_seed["models"]["random_forest"]["default_params"]["random_state"] = 123
        with self.assertRaises(ValueError):
            validate_model_params(bad_seed)

        # Missing early_stopping_rounds on boosting model
        missing_es = copy.deepcopy(base_cfg)
        del missing_es["models"]["lightgbm"]["default_params"]["early_stopping_rounds"]
        with self.assertRaises(ValueError):
            validate_model_params(missing_es)

        # Missing required model section
        missing_model = copy.deepcopy(base_cfg)
        del missing_model["models"]["xgboost"]
        with self.assertRaises(ValueError):
            validate_model_params(missing_model)


if __name__ == "__main__":
    unittest.main()
