"""Chia dữ liệu thành train / dev / test = 70 / 15 / 15 từ file ĐÃ LỌC (hcm_housing_filtered.csv).

Chạy (sau cleanData.py):  python -m src.data.splitData
Ghi đè: data/processed/train.csv, dev.csv, test.csv
Tập test bị khóa: không dùng cho đến khi chốt mô hình (T40).
"""
import sys
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# Đảm bảo import được từ thư mục src/ dù chạy ở bất kỳ thư mục nào
SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data.preprocess import DATA_DIR, DEDUP_KEY, FILTERED_FILE

SEED = 42
MIN_PER_STRATUM = 10


def stratum(df):
    counts = df["district"].map(df["district"].value_counts())
    return df["district"].where(counts >= MIN_PER_STRATUM, "other")


def split(df):
    key = stratum(df)
    train, temp = train_test_split(df, test_size=0.30, random_state=SEED, stratify=key)
    dev, test = train_test_split(temp, test_size=0.50, random_state=SEED, stratify=stratum(temp))
    return train, dev, test


def check_no_leak(train, dev, test):
    keys = {n: set(map(tuple, d[DEDUP_KEY].astype(str).values))
            for n, d in {"train": train, "dev": dev, "test": test}.items()}
    for a, b in [("train", "dev"), ("train", "test"), ("dev", "test")]:
        both = len(keys[a] & keys[b])
        assert both == 0, f"Rò rỉ: {both} căn nhà xuất hiện ở cả {a} và {b}"


def main():
    df = pd.read_csv(FILTERED_FILE, encoding="utf-8-sig")
    assert not df.duplicated(DEDUP_KEY).any(), "File filtered còn tin đăng trùng. Chạy lại cleanData.py"

    train, dev, test = split(df)
    check_no_leak(train, dev, test)

    print(f"Nguồn: {FILTERED_FILE.name} = {len(df)} dòng")
    for name, d in [("train", train), ("dev", dev), ("test", test)]:
        print(f"{name:<5}: {len(d):>5} dòng ({len(d) / len(df):.1%}) | giá trung vị {d['price'].median():.2f} tỷ")
        d.to_csv(DATA_DIR / f"{name}.csv", index=False, encoding="utf-8-sig")
    print("[OK] Không có căn nhà nào xuất hiện ở 2 tập. Đã lưu train/dev/test.")


if __name__ == "__main__":
    main()