import sys
from pathlib import Path

# Đảm bảo import được từ thư mục src/ dù chạy ở bất kỳ thư mục nào
SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso
from sklearn.pipeline import Pipeline

from data.metrics import evaluate, save_results
from data.preprocess import ROOT, build_preprocessor, load_split

VERSION = "v1"
ALPHAS = [1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
MODEL_PATH = ROOT / "models" / "lasso.pkl"


def build_pipeline(alpha, version=VERSION):
    return Pipeline([
        ("prep", build_preprocessor(version)),
        ("model", Lasso(alpha=alpha, max_iter=50000)),
    ])


def main():
    print("--- Lasso Regression ---")
    X_train, y_train = load_split("train", VERSION)
    X_dev, y_dev = load_split("dev", VERSION)

    rows, pipes = [], {}
    for alpha in ALPHAS:
        pipe = build_pipeline(alpha).fit(X_train, y_train)
        tr, dv = evaluate(y_train, pipe.predict(X_train)), evaluate(y_dev, pipe.predict(X_dev))
        coef = pipe.named_steps["model"].coef_
        rows.append({
            "model": "lasso", "alpha": alpha,
            "train_MAE": tr["MAE"], "dev_MAE": dv["MAE"], "gap_MAE": dv["MAE"] - tr["MAE"],
            "train_MAPE_%": tr["MAPE_%"], "dev_MAPE_%": dv["MAPE_%"],
            "dev_R2_log": dv["R2_log"],
            "nonzero_coef": int(np.sum(coef != 0)), "total_coef": int(coef.size),
        })
        pipes[alpha] = pipe

    res = pd.DataFrame(rows)
    print(res.round(3).to_string(index=False))

    best_alpha = res.loc[res["dev_MAE"].idxmin(), "alpha"]
    print(f"\nLasso: alpha tốt nhất theo dev MAE = {best_alpha}")
    if best_alpha in (min(ALPHAS), max(ALPHAS)):
        print(f"  CẢNH BÁO: alpha tốt nhất nằm ở biên lưới [{min(ALPHAS)}, {max(ALPHAS)}]")

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(pipes[best_alpha], MODEL_PATH)
    print(f"[Đã lưu mô hình] {MODEL_PATH}")
    save_results(res, "results_lasso.csv")


if __name__ == "__main__":
    main()