"""
Hyperparameter Grid Search Configuration Loader and Validator.
Loads and validates configs/model_params.json for Random Forest, LightGBM,
and XGBoost classifiers, enforcing reproducibility (random_state=42),
early_stopping_rounds on boosting models, and valid numeric parameter bounds.

Assigned for Week 6 Task 6.3 (Issue #156) - Assigned to @mithunkarthik07.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PARAMS_PATH = PROJECT_ROOT / "configs" / "model_params.json"
REQUIRED_MODELS: Tuple[str, ...] = ("random_forest", "lightgbm", "xgboost")
BOOSTING_MODELS: Tuple[str, ...] = ("lightgbm", "xgboost")

# Numeric bounds: param -> (min_val, max_val, min_inclusive, max_inclusive)
NUMERIC_PARAM_BOUNDS: Dict[str, Tuple[float, float, bool, bool]] = {
    "n_estimators": (1, 10000, True, True),
    "max_depth": (1, 64, True, True),
    "learning_rate": (0.0, 1.0, False, True),
    "num_leaves": (2, 4096, True, True),
    "subsample": (0.0, 1.0, False, True),
    "colsample_bytree": (0.0, 1.0, False, True),
    "min_samples_split": (2, 1000, True, True),
    "min_samples_leaf": (1, 1000, True, True),
    "min_child_samples": (1, 1000, True, True),
    "min_child_weight": (0.0, 1000.0, False, True),
    "reg_lambda": (0.0, 1000.0, True, True),
    "early_stopping_rounds": (1, 500, True, True),
}


def _validate_numeric_value(name: str, val: Any) -> None:
    """Validates a single numeric parameter against NUMERIC_PARAM_BOUNDS."""
    if name not in NUMERIC_PARAM_BOUNDS:
        return
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Parameter '{name}' must be numeric, got {type(val).__name__}.")

    min_v, max_v, min_inc, max_inc = NUMERIC_PARAM_BOUNDS[name]
    lower_ok = (val >= min_v) if min_inc else (val > min_v)
    upper_ok = (val <= max_v) if max_inc else (val < max_v)
    if not (lower_ok and upper_ok):
        l_br = "[" if min_inc else "("
        u_br = "]" if max_inc else ")"
        raise ValueError(
            f"Parameter '{name}'={val} is out of valid bounds {l_br}{min_v}, {max_v}{u_br}."
        )


def validate_model_params(config: Dict[str, Any]) -> None:
    """
    Validates full model_params.json dictionary structure, required sections,
    random_state reproducibility, early stopping, and numeric bounds.
    """
    if not isinstance(config, dict) or "models" not in config:
        raise ValueError("Configuration must be a JSON object containing a 'models' section.")

    models = config["models"]
    if not isinstance(models, dict):
        raise ValueError("'models' section must be a dictionary.")

    for model_name in REQUIRED_MODELS:
        if model_name not in models:
            raise ValueError(f"Missing required model section: '{model_name}'.")

        section = models[model_name]
        if not isinstance(section, dict):
            raise ValueError(f"Model section '{model_name}' must be a dictionary.")

        if "default_params" not in section or "param_grid" not in section:
            raise ValueError(
                f"Model '{model_name}' must define both 'default_params' and 'param_grid'."
            )

        defaults = section["default_params"]
        grid = section["param_grid"]
        if not isinstance(defaults, dict) or not defaults:
            raise ValueError(f"'{model_name}.default_params' must be a non-empty dictionary.")
        if not isinstance(grid, dict) or not grid:
            raise ValueError(f"'{model_name}.param_grid' must be a non-empty dictionary.")

        if defaults.get("random_state") != 42:
            raise ValueError(
                f"'{model_name}.default_params.random_state' must be 42 for reproducibility."
            )

        if model_name in BOOSTING_MODELS:
            if "early_stopping_rounds" not in defaults:
                raise ValueError(
                    f"Boosting model '{model_name}.default_params' must define 'early_stopping_rounds'."
                )

        for param_name, param_val in defaults.items():
            _validate_numeric_value(param_name, param_val)

        for param_name, candidates in grid.items():
            if not isinstance(candidates, list) or len(candidates) == 0:
                raise ValueError(
                    f"'{model_name}.param_grid.{param_name}' must be a non-empty list."
                )
            for candidate in candidates:
                _validate_numeric_value(param_name, candidate)


def load_model_params(
    config_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Loads and validates the tree-based hyperparameter configuration JSON.
    """
    path = Path(config_path) if config_path else DEFAULT_MODEL_PARAMS_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Model parameter config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        config = json.load(f)

    validate_model_params(config)
    return config


def get_model_default_params(
    model_name: str,
    config_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Returns validated default hyperparameters for the specified model."""
    config = load_model_params(config_path)
    if model_name not in config["models"]:
        raise KeyError(f"Unknown model '{model_name}'. Available: {list(config['models'].keys())}")
    return dict(config["models"][model_name]["default_params"])


def get_model_param_grid(
    model_name: str,
    config_path: Optional[Union[str, Path]] = None,
) -> Dict[str, List[Any]]:
    """Returns validated grid-search parameter space for the specified model."""
    config = load_model_params(config_path)
    if model_name not in config["models"]:
        raise KeyError(f"Unknown model '{model_name}'. Available: {list(config['models'].keys())}")
    return {k: list(v) for k, v in config["models"][model_name]["param_grid"].items()}
