"""
Utility helpers for prediction-time feature alignment.
"""
from typing import Iterable, List
import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)


def align_features_for_prediction(X: pd.DataFrame,
                                  expected: Iterable[str],
                                  default_value: float = 0.0,
                                  dtype=float) -> pd.DataFrame:
    """
    Align DataFrame X to contain exactly the expected columns in the expected order.

    - Adds any missing expected columns filled with `default_value`.
    - Drops any extra columns not present in expected.
    - Reorders columns to match expected.
    - Forces dtype (numeric) so models get the correct types.

    Returns a new DataFrame (copy) with columns == expected.
    """
    expected_list: List[str] = list(expected)
    X = X.copy()

    # Add missing expected columns with default
    added = []
    for col in expected_list:
        if col not in X.columns:
            X[col] = default_value
            added.append(col)

    if added:
        logger.info("Added missing columns for prediction: %s", added)

    # Drop unexpected columns
    extra_cols = [c for c in X.columns if c not in expected_list]
    if extra_cols:
        logger.info("Dropping unexpected columns for prediction: %s", extra_cols)
        X = X.drop(columns=extra_cols)

    # Reorder
    X = X[expected_list]

    # Ensure numeric dtype (float)
    X = X.astype(dtype)

    return X
