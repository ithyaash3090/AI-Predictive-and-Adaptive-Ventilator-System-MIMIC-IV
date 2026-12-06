"""
Leakage-Free Clinical Feature Preprocessor (Median Imputation + StandardScaler).
Wraps training-fold-only median imputation and StandardScaler standardization
for numpy arrays and pandas DataFrames, handling all-NaN columns and
transform-before-fit guards cleanly so validation/test statistics never leak.

Assigned for Week 5 Task 5.3 (Issue #118) - Assigned to @mithunkarthik07.
"""

from __future__ import annotations

from typing import List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ArrayLike2D = Union[np.ndarray, pd.DataFrame]


class ClinicalFeaturePreprocessor:
    """
    Leakage-free fit/transform preprocessor combining column-wise median
    imputation with StandardScaler standardization.

    All imputation medians, means, and standard deviations are learned strictly
    during `fit(X)` on the training split and reused during `transform(X)`.
    """

    def __init__(self, all_nan_fill_value: float = 0.0) -> None:
        self.all_nan_fill_value = float(all_nan_fill_value)
        self.scaler_: Optional[StandardScaler] = None
        self.medians_: Optional[np.ndarray] = None
        self.all_nan_columns_: Optional[np.ndarray] = None
        self.feature_names_in_: Optional[List[str]] = None
        self.n_features_in_: Optional[int] = None
        self.is_fitted_: bool = False

    @staticmethod
    def _to_float_array(X: ArrayLike2D) -> Tuple[np.ndarray, bool, Optional[pd.Index], Optional[pd.Index]]:
        """
        Converts DataFrame or numpy array to a 2D float64 numpy array,
        replacing +/-inf with NaN.
        """
        is_df = isinstance(X, pd.DataFrame)
        if is_df:
            index = X.index
            columns = X.columns
            arr = X.to_numpy(dtype=np.float64, copy=True)
        else:
            index = None
            columns = None
            arr = np.asarray(X, dtype=np.float64).copy()

        if arr.ndim != 2:
            raise ValueError(f"Expected 2D input array/DataFrame, got shape {arr.shape}.")
        if arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError(f"Input X must be non-empty, got shape {arr.shape}.")

        # Treat +/-inf as missing so median/scaler never blow up
        arr[~np.isfinite(arr)] = np.nan
        return arr, is_df, index, columns

    def _impute_with_learned_medians(self, arr: np.ndarray) -> np.ndarray:
        """Replaces NaN entries using medians learned during fit()."""
        assert self.medians_ is not None
        imputed = arr.copy()
        nan_rows, nan_cols = np.where(np.isnan(imputed))
        if len(nan_rows) > 0:
            imputed[nan_rows, nan_cols] = self.medians_[nan_cols]
        return imputed

    def fit(self, X: ArrayLike2D, y: Optional[object] = None) -> "ClinicalFeaturePreprocessor":
        """
        Learns column-wise medians and StandardScaler parameters strictly from X.
        All-NaN columns in the training split fall back to `all_nan_fill_value`
        without dropping features or raising errors.
        """
        _ = y  # sklearn-compatible signature
        arr, is_df, _, columns = self._to_float_array(X)

        self.n_features_in_ = int(arr.shape[1])
        self.feature_names_in_ = [str(c) for c in columns] if (is_df and columns is not None) else None

        all_nan_mask = np.all(np.isnan(arr), axis=0)
        medians = np.full(self.n_features_in_, self.all_nan_fill_value, dtype=np.float64)
        valid_cols = ~all_nan_mask
        if np.any(valid_cols):
            medians[valid_cols] = np.nanmedian(arr[:, valid_cols], axis=0)

        self.all_nan_columns_ = all_nan_mask
        self.medians_ = medians

        arr_imputed = self._impute_with_learned_medians(arr)
        scaler = StandardScaler()
        scaler.fit(arr_imputed)
        self.scaler_ = scaler
        self.is_fitted_ = True
        return self

    def transform(
        self,
        X: ArrayLike2D,
        preserve_dataframe: bool = True,
    ) -> ArrayLike2D:
        """
        Applies learned training-split median imputation and StandardScaler
        transformation to X. Raises RuntimeError if called before fit().
        """
        if not self.is_fitted_ or self.scaler_ is None or self.medians_ is None:
            raise RuntimeError(
                "ClinicalFeaturePreprocessor must be fitted via fit() before calling transform()."
            )

        arr, is_df, index, columns = self._to_float_array(X)
        if arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Feature dimension mismatch: expected {self.n_features_in_} features, "
                f"got {arr.shape[1]}."
            )

        arr_imputed = self._impute_with_learned_medians(arr)
        arr_scaled = self.scaler_.transform(arr_imputed)

        if is_df and preserve_dataframe:
            return pd.DataFrame(arr_scaled, index=index, columns=columns)
        return arr_scaled

    def fit_transform(
        self,
        X: ArrayLike2D,
        y: Optional[object] = None,
        preserve_dataframe: bool = True,
    ) -> ArrayLike2D:
        """Fits on X and returns the imputed and standardized X."""
        return self.fit(X, y=y).transform(X, preserve_dataframe=preserve_dataframe)
