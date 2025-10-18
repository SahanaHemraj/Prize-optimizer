import sys
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional

import json
from datetime import datetime
import csv
import json


import os
import traceback
import pandas as pd
import numpy as np

import numpy as np
import pandas as pd

import logging

logger = logging.getLogger(__name__)

from app.utils.feature_engineering import FeatureEngineer

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
def load_pickle_model(path: Path) -> Any:
    """Load a pickle. Handles dict wrappers that trainers might save."""
    with open(path, "rb") as f:
        obj = pickle.load(f)
    return obj

def unwrap_estimator(obj: Any) -> Any:
    """
    Given the loaded pickle object, find the estimator (object with .predict()).
    Supports: raw estimator, dict {'model': estimator, ...} or {'estimator': ...}.
    """
    if hasattr(obj, "predict"):
        return obj  # raw estimator
    if isinstance(obj, dict):
        # common names
        for k in ("model", "estimator", "best_model"):
            if k in obj and hasattr(obj[k], "predict"):
                return obj[k]
        # fallback: first dict value that looks like an estimator
        for v in obj.values():
            if hasattr(v, "predict"):
                return v
    raise SystemExit("Could not find estimator with predict() in the pickle. Inspect the file.")

def get_expected_feature_list(obj: Any) -> Optional[List[str]]:
    """
    Return the expected feature names the estimator was trained on.
    Prefer explicit saved list in pickle (e.g. obj['feature_names']) else try sklearn attribute.
    """
    if isinstance(obj, dict) and "feature_names" in obj:
        return list(obj["feature_names"])
    # sklearn attribute if present on estimator
    est = unwrap_estimator(obj)
    if hasattr(est, "feature_names_in_"):
        return list(est.feature_names_in_)
    return None

def get_feature_means(obj: Any) -> Dict[str, float]:
    """Return a dict of feature means if model bundle saved them; else empty dict."""
    if isinstance(obj, dict) and "feature_means" in obj:
        return dict(obj["feature_means"])
    return {}

def align_features_for_prediction(X: pd.DataFrame, expected: List[str], means: Dict[str, float]) -> pd.DataFrame:
    """
    Ensure X contains exactly expected columns in the expected order,
    adding missing columns with sensible defaults (means -> 0.0) and dropping extras.
    """
    # add missing expected columns
    for col in expected:
        if col not in X.columns:
            default = means.get(col, 0.0)
            # ensure numeric dtype
            X[col] = float(default)

    # drop unexpected ones
    extra_cols = [c for c in X.columns if c not in expected]
    if extra_cols:
        X = X.drop(columns=extra_cols)

    # reorder and cast to float
    X = X[expected].astype(float)

    return X

def build_numeric_feature_matrix(product_id: str) -> pd.DataFrame:
    """
    Use FeatureEngineer to build product features and return numeric-only DataFrame,
    removing the target column if present.
    """
    fe = FeatureEngineer()
    features = fe.generate_product_features(product_id=product_id)
    X = features.select_dtypes(include=["number"]).copy()
    if "historical_quantity" in X.columns:
        X = X.drop(columns=["historical_quantity"])
    return X

def predict_for_product(product_id: str, model_path: str):
    p = Path(model_path)
    if not p.exists():
        raise SystemExit(f"Model file not found: {model_path}")

    obj = load_pickle_model(p)
    estimator = unwrap_estimator(obj)
    expected = get_expected_feature_list(obj)
    means = get_feature_means(obj)

    # build numeric features like trainer
    # build numeric features like trainer
        # build numeric features like trainer
    X = build_numeric_feature_matrix(product_id)

    # remember original numeric columns so we can report which ones we added later
    original_cols = set(X.columns)

    # Ensure we have an expected list of feature names. Prefer saved list; fall back to estimator attr.
    if expected is None:
        if hasattr(estimator, "feature_names_in_"):
            expected = list(estimator.feature_names_in_)
        else:
            raise SystemExit(
                "Model doesn't expose expected feature names and trainer didn't save them. "
                "Either update trainer to save feature list or inspect the model."
            )

    # Align features ALWAYS (add missing expected cols, drop extras, reorder, cast to float)
    X = align_features_for_prediction(X, expected, means)

    # compute which expected columns we had to add (present in expected but not in original_cols)
    added_defaults = [c for c in expected if c not in original_cols]


    # pick last (most recent) row as 2D input
    x_row = X.iloc[[-1]]

    # predict
    pred = estimator.predict(x_row)


    
    out_csv = "predictions.csv"

    try:
        # Normalize prediction to single float if possible
        arr = np.asarray(pred)
        if arr.size:
            pred_val = float(arr.ravel()[0])
        else:
            pred_val = float(pred)

        # Use local variables we already have (product_id, model_path, x_row)
        # fall back to function args if needed
        _product_id = product_id
        _model_path = str(p)
        _xrow = x_row

        # sanitize column names (remove newlines/quotes) and export as JSON list
        cols_clean = [str(c).replace('\n', ' ').replace('"', '').strip() for c in getattr(_xrow, "columns", [])]

        result = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "product_id": _product_id,
            "model_path": _model_path,
            "input_shape": f"{getattr(_xrow, 'shape', '')}",
            "prediction": pred_val,
            "input_cols": ";".join(cols_clean)
        }

        df = pd.DataFrame([result])
        if os.path.exists(out_csv):
            df.to_csv(out_csv, mode="a", header=False, index=False)
        else:
            df.to_csv(out_csv, index=False)

        logger.info(f"Saved prediction for {_product_id} -> {out_csv}")

    except Exception as e:
        logger.error("Failed to write prediction to CSV: %s\n%s", e, traceback.format_exc())
    # --- END improved append-prediction-to-csv block ---





    return {
        "product_id": product_id,
        "model_path": str(p),
        "input_shape": x_row.shape,
        "prediction": pred,
        "added_defaults": added_defaults,
    }

def main(argv):
    if len(argv) < 3:
        print("Usage: python scripts/predict.py PRODUCT_ID MODEL_PATH")
        return
    product_id = argv[1]
    model_path = argv[2]
    res = predict_for_product(product_id, model_path)
    print("Prediction result:")
    print(f" product_id: {res['product_id']}")
    print(f" model_path: {res['model_path']}")
    print(f" input_shape: {res['input_shape']}")
    print(f" prediction: {res['prediction']}")

if __name__ == "__main__":
    main(sys.argv)
