from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from data.preprocess import RAW_NUMERIC, ROOT, get_raw_columns

MODELS_DIR = ROOT / "models"

# Tên hiển thị -> file trong models/ (mô hình đầu tiên là mặc định)
MODEL_FILES = {
    "XGBoost": "xgboost.pkl",
    "Random Forest": "random_forest.pkl",
    "Linear Regression": "linear.pkl",
    "Ridge Regression": "ridge.pkl",
    "Lasso Regression": "lasso.pkl",
}


def model_path(name):
    """Đường dẫn file của mô hình `name`; KeyError nếu tên không hợp lệ."""
    return MODELS_DIR / MODEL_FILES[name]


def available_models():
    """Tên các mô hình đã có file trong models/."""
    return [n for n in MODEL_FILES if model_path(n).exists()]


@lru_cache(maxsize=10)
def _load(path, modified_time):
    return joblib.load(path)


def load_model(name):
    """Nạp mô hình (có cache, tự nạp lại khi file thay đổi)."""
    path = model_path(name)
    return _load(str(path), path.stat().st_mtime)


def prepare(df):
    cols = get_raw_columns()
    X = df.reindex(columns=cols).copy()
    for c in cols:
        if c in RAW_NUMERIC:
            X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
        else:
            X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
    return X


def predict_price(model, df):
    """Trả về mảng giá dự đoán (tỷ đồng) cho từng dòng của df."""
    return np.expm1(np.asarray(model.predict(prepare(df)), dtype=float))