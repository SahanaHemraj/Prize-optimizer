#!/usr/bin/env python3
"""
Batch-run predictions for every model file in models/price_optimization/1.0.0/
Appends each prediction into predictions.csv (created in repo root).
"""

import sys
from pathlib import Path
import logging
from typing import Iterable
import os

# Ensure project import path
os.environ.setdefault("PYTHONPATH", os.getcwd())

# Import your existing predict module
from scripts import predict

MODEL_DIR = Path("models/price_optimization/1.0.0")
GLOB_PATTERNS = ("*.pkl", "*.joblib")

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def list_model_files(model_dir: Path, patterns: Iterable[str]):
    """Yield model files matching glob patterns inside model_dir."""
    for patt in patterns:
        for p in sorted(model_dir.glob(patt)):
            yield p

def run_batch(model_dir: Path = MODEL_DIR):
    """Main loop: find model files and call predict.predict_for_product on each."""
    if not model_dir.exists():
        raise SystemExit(f"Model directory not found: {model_dir}")

    files = list(list_model_files(model_dir, GLOB_PATTERNS))
    if not files:
        logger.warning("No model files found in %s", model_dir)
        return 0

    logger.info("Found %d model(s) to predict", len(files))

    failures = 0
    for p in files:
        try:
            logger.info("Predicting with model: %s", p.name)
            product_id = p.stem  # e.g. P0044 from P0044.pkl
            res = predict.predict_for_product(product_id, str(p))
            logger.info("✅ OK: %s -> prediction=%s", p.name, res.get("prediction"))
        except Exception as e:
            failures += 1
            logger.exception("❌ Failed prediction for %s: %s", p.name, e)

    logger.info("Batch complete. failures=%d", failures)
    return failures

if __name__ == "__main__":
    rc = run_batch()
    sys.exit(1 if rc else 0)
