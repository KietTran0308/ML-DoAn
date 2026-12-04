import sys
from pathlib import Path
import pandas as pd

# Đảm bảo import được từ thư mục src/ dù chạy ở bất kỳ thư mục nào
SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data.metrics import save_results
from data.preprocess import CLEAN_FILE, DEDUP_KEY, FILTERED_FILE

# Ngưỡng: sửa ở đây rồi chạy lại, bảng kết quả tự cập nhật
AREA_MIN, AREA_MAX = 10, 200           # m2
FRONTAGE_MAX = 20                      # m
PPM_RATIO_LOW, PPM_RATIO_HIGH = 1 / 3, 3   # giá/m2 so với trung vị giá/m2 CỦA CÙNG QUẬN
MAX_DROP_PCT = 2.0                     # nguyên tắc nhóm: loại không quá ~2% dữ liệu
CITY_LABEL = "Thành phố Thủ Đức"                       # nhãn gộp trong vài tin đăng
CITY_PARTS = ["Thủ Đức", "Quận 2", "Quận 9"]          # 3 vùng cũ hợp thành TP Thủ Đức; dữ liệu còn dùng nhãn cũ


def fix_district_labels(df):
    df = df.copy()
    is_city = df["district"] == CITY_LABEL
    ref = df[df["district"].isin(CITY_PARTS)]
    ward_to_district = ref.groupby("ward")["district"].agg(lambda s: s.mode().iat[0])
    df.loc[is_city, "district"] = df.loc[is_city, "ward"].map(ward_to_district).fillna("Thủ Đức")
    return df


def drop_duplicate_listings(df):
    """Gộp các tin đăng trùng căn nhà (cùng DEDUP_KEY), giữ dòng có ít ô thiếu nhất.

    Tin đăng lại thường chỉ khác nhau ở vài cột bị thiếu nên drop_duplicates() thường không bắt được.
    Nếu để lại, cùng 1 căn có thể rơi vào cả train lẫn dev/test -> điểm đánh giá bị lạc quan (rò rỉ).
    """
    n_missing = df.isna().sum(axis=1)
    kept = (df.assign(_n_missing=n_missing)
              .sort_values("_n_missing", kind="stable")
              .drop_duplicates(subset=DEDUP_KEY, keep="first")
              .drop(columns="_n_missing")
              .sort_index())
    return kept


def outlier_rules(df):
    """Trả về dict {tên quy tắc: mask True = dòng vi phạm}."""
    ppm = df["price"] * 1000 / df["area"]                  # triệu đồng / m2
    ratio = ppm / ppm.groupby(df["district"]).transform("median")
    return {
        f"area < {AREA_MIN} m2": df["area"] < AREA_MIN,
        f"area > {AREA_MAX} m2": df["area"] > AREA_MAX,
        f"frontage > {FRONTAGE_MAX} m": df["frontage"] > FRONTAGE_MAX,
        f"giá/m2 < {PPM_RATIO_LOW:.2f} x trung vị quận": ratio < PPM_RATIO_LOW,
        f"giá/m2 > {PPM_RATIO_HIGH:g} x trung vị quận": ratio > PPM_RATIO_HIGH,
    }


def remove_outliers(df):
    """Trả về (df đã lọc, bảng thống kê từng quy tắc)."""
    rules = outlier_rules(df)
    hits = pd.concat(rules, axis=1)
    drop = hits.any(axis=1)
    only = hits[hits.sum(axis=1) == 1]                     # dòng chỉ vi phạm đúng 1 quy tắc
    table = pd.DataFrame({
        "rule": list(rules),
        "n_rows": [int(m.sum()) for m in rules.values()],
        "pct_of_total": [round(m.mean() * 100, 2) for m in rules.values()],
        "n_only_this_rule": [int(only[k].sum()) for k in rules],
    })
    total = pd.DataFrame([{"rule": "TỔNG (hợp các quy tắc)", "n_rows": int(drop.sum()),
                           "pct_of_total": round(drop.mean() * 100, 2),
                           "n_only_this_rule": ""}])
    return df[~drop].copy(), pd.concat([table, total], ignore_index=True)


def main():
    df = pd.read_csv(CLEAN_FILE, encoding="utf-8-sig").dropna(subset=["price"])
    print(f"Ban đầu: {len(df)} dòng")

    n_city = int((df["district"] == CITY_LABEL).sum())
    df = fix_district_labels(df)
    print(f"Sửa nhãn quận '{CITY_LABEL}': {n_city} dòng")

    n0 = len(df)
    df = drop_duplicate_listings(df)
    print(f"Gộp tin đăng trùng (theo {DEDUP_KEY}): loại {n0 - len(df)} dòng -> còn {len(df)}")

    # Kiểm tra giá bị cắt trần: nếu nhiều dòng dồn đúng 1 giá = giá lớn nhất -> dữ liệu bị giới hạn
    top = df["price"].value_counts().head(3)
    print(f"Giá lớn nhất = {df['price'].max()}; dòng có giá = {df['price'].max()}: "
          f"{int((df['price'] == df['price'].max()).sum())}")
    print("3 mức giá phổ biến nhất:", top.to_dict())
    print(f"Dòng có giá = 10.0: {int((df['price'] == 10).sum())}, giá > 10: {int((df['price'] > 10).sum())}")

    clean, table = remove_outliers(df)
    print("\n" + table.to_string(index=False))
    pct = table.iloc[-1]["pct_of_total"]
    print(f"\nCòn lại: {len(clean)} dòng (loại {len(df) - len(clean)} = {pct}%)")
    if pct > MAX_DROP_PCT:
        print(f"CẢNH BÁO: loại {pct}% > {MAX_DROP_PCT}%. Cân nhắc nới ngưỡng.")

    FILTERED_FILE.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(FILTERED_FILE, index=False, encoding="utf-8-sig")
    print(f"[Đã lưu dữ liệu sạch] {FILTERED_FILE}")
    save_results(table, "outlier_decision.csv")


if __name__ == "__main__":
    main()