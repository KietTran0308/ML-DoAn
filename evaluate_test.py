import argparse
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import joblib
import numpy as np
import pandas as pd

from data.metrics import REPORTS_DIR, evaluate, save_results
from data.preprocess import DATA_DIR, ROOT, TARGET, get_raw_columns, load_split
from train.trainBaseLine import DistrictMedianBaseline

MODEL_FILES = {
    "xgboost": "xgboost.pkl",
    "random_forest": "random_forest.pkl",
    "linear": "linear.pkl",
    "ridge": "ridge.pkl",
    "lasso": "lasso.pkl",
}
# Ngưỡng khoảng giá lấy từ các tứ phân vị của dữ liệu sạch (Bảng 2.3)
Q1, Q3 = 4.70, 7.85
N_TOP_ERRORS = 10


def price_bucket_table(y, pred):
    """Bảng 4.5: MAE và sai số có dấu trung bình (dự đoán - ghi nhận) theo ba khoảng giá."""
    err = pred - y
    edges = [(-np.inf, Q1, f"Dưới {Q1:.2f} tỷ đồng"),
             (Q1, Q3, f"Từ {Q1:.2f} đến {Q3:.2f} tỷ đồng"),
             (Q3, np.inf, f"Trên {Q3:.2f} tỷ đồng")]
    rows = []
    for i, (lo, hi, label) in enumerate(edges):
        # nhóm giữa gồm cả hai đầu mút; nhóm dưới/trên là khoảng mở như trong báo cáo
        mask = (y < hi) if i == 0 else (y > lo) if i == 2 else ((y >= lo) & (y <= hi))
        rows.append({"khoang_gia": label, "so_mau": int(mask.sum()),
                     "MAE": float(np.abs(err[mask]).mean()),
                     "sai_so_co_dau_TB": float(err[mask].mean())})
    return pd.DataFrame(rows)


def top_errors_table(df_raw, y, pred, n=N_TOP_ERRORS):
    """Bảng 4.6: n bản ghi có |sai số| lớn nhất kèm các cột bị thiếu."""
    out = df_raw.reset_index(drop=True).copy()
    out["gia_ghi_nhan"], out["gia_du_doan"] = y, pred
    out["sai_so_tuyet_doi"] = np.abs(pred - y)
    cols = [c for c in get_raw_columns() if c != "district"]
    out["thuoc_tinh_thieu"] = out[cols].isna().apply(lambda r: ", ".join(r.index[r]), axis=1)
    keep = ["district", "area", "gia_ghi_nhan", "gia_du_doan", "sai_so_tuyet_doi", "thuoc_tinh_thieu"]
    return out.sort_values("sai_so_tuyet_doi", ascending=False).head(n)[keep]


def scatter_plot(y, pred, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.scatter(y, pred, s=12, alpha=0.45)
    lim = [0, max(y.max(), pred.max()) * 1.03]
    ax.plot(lim, lim, "r--", lw=1, label=r"$\hat{y}=y$")
    ax.set(xlim=lim, ylim=lim, xlabel="Giá ghi nhận (tỷ đồng)", ylabel="Giá dự đoán (tỷ đồng)", title=title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="xgboost", choices=MODEL_FILES)
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    args = ap.parse_args()

    X_train, y_train = load_split("train")
    X, y_log = load_split(args.split)
    y = np.expm1(y_log.to_numpy())

    base = DistrictMedianBaseline().fit(X_train, y_train)
    model = joblib.load(ROOT / "models" / MODEL_FILES[args.model])
    pred_log = model.predict(X)
    pred = np.expm1(pred_log)

    res = pd.DataFrame([{"model": "baseline_district_median", "split": args.split, **evaluate(y_log, base.predict(X))},
                        {"model": args.model, "split": args.split, **evaluate(y_log, pred_log)}])
    base_mae, model_mae = res["MAE"].iloc[0], res["MAE"].iloc[1]
    res["MAE_giam_so_voi_baseline_%"] = [0.0, (base_mae - model_mae) / base_mae * 100]
    print(res.round(3).to_string(index=False))

    buckets = price_bucket_table(y, pred)
    raw = pd.read_csv(DATA_DIR / f"{args.split}.csv", encoding="utf-8-sig").dropna(subset=[TARGET])
    top = top_errors_table(raw[get_raw_columns()], y, pred)
    print("\n", buckets.round(3).to_string(index=False))
    print("\n", top.round(3).to_string(index=False))

    suffix = "" if args.split == "test" else f"_{args.split}"
    save_results(res, f"results_test{suffix}.csv")
    save_results(buckets, f"error_by_price_bucket{suffix}.csv")
    save_results(top, f"top_errors{suffix}.csv")
    scatter_plot(y, pred, REPORTS_DIR / f"pred_vs_actual{suffix}.png",
                 f"Giá ghi nhận và giá dự đoán ({args.model}, tập {args.split})")
    print(f"[Đã lưu hình] {REPORTS_DIR / f'pred_vs_actual{suffix}.png'}")


if __name__ == "__main__":
    main()