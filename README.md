# Dự đoán giá nhà tại TP. Hồ Chí Minh

Đồ án môn Machine Learning · Nhóm 01 · GVHD: Ths. Nguyễn Thanh Phước

Dự đoán giá nhà (đơn vị: **tỷ đồng**) từ các thông tin như quận/huyện, diện tích, số tầng, mặt tiền, pháp lý... Dự án so sánh Baseline (trung vị theo quận), Linear / Ridge / Lasso, Random Forest và XGBoost, kèm API (FastAPI) và giao diện web (Streamlit).

Nguồn dữ liệu: https://www.kaggle.com/datasets/nguyentiennhan/vietnam-housing-dataset-2024

## Cấu trúc thư mục

```text
data/raw/          dữ liệu gốc
data/processed/    dữ liệu sau xử lý: clean -> filtered -> train / dev / test
notebooks/         01 làm sạch · 02 phân tích phân phối & ngoại lai · 03 tương quan & chọn đặc trưng
src/data/          tiền xử lý (preprocess), lọc ngoại lai (cleanData), chia tập (splitData), thước đo (metrics)
src/train/         huấn luyện các mô hình: Baseline, Linear, Ridge, Lasso, Random Forest, XGBoost
models/            mô hình đã huấn luyện (*.pkl, không đưa lên git)
reports/           bảng kết quả (csv/json) do các script sinh ra
api/api.py         API dự đoán (FastAPI)
predict.py         module nạp mô hình và dự đoán dùng chung cho API & giao diện
app.py             giao diện web (Streamlit)
```

## Cài đặt

Cần Python 3.12 trở lên.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows;  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Chạy toàn bộ quy trình

Chạy từ thư mục gốc của dự án, theo đúng thứ tự:

| Bước | Lệnh                                                                | Kết quả |
|---|---------------------------------------------------------------------|---|
| 1. Làm sạch | chạy `notebooks/01_lam_sach_va_chuan_hoa_du_lieu.ipynb`             | `data/processed/hcm_housing_clean.csv` |
| 2. Gộp tin trùng + lọc ngoại lai | `python src/data/cleanData.py`                                      | `hcm_housing_filtered.csv`, `reports/outlier_decision.csv` |
| 3. Chia 70/15/15 | `python src/data/splitData.py`                                      | `train.csv`, `dev.csv`, `test.csv` |
| 4. Huấn luyện | `python src/train/trainBaseLine.py`                                 | `reports/results_baseline.csv` |
| | `python src/train/trainLinear.py`                                   | `models/linear.pkl` |
| | `python src/train/trainLasso.py`                                    | `models/lasso.pkl` |
| | `python src/train/trainRidge.py`                                    | `models/ridge.pkl` |
| | `python src/train/trainRF.py`                                       | `models/random_forest.pkl` |
| | `python src/train/trainXGB.py` (thêm `--skip-tuning` để chạy nhanh) | `models/xgboost.pkl` |
| 5. Đánh giá cuối trên test (chạy một lần) | `python src/evaluate_test.py` (thêm `--split dev` để chạy thử không đụng test) | `reports/results_test.csv`, `error_by_price_bucket.csv`, `top_errors.csv`, `pred_vs_actual.png` |

Bước 3 ghi đè `train/dev/test.csv`, nên sau khi chạy lại bước 2-3 phải huấn luyện lại ở bước 4.

## Chạy API và giao diện

Mở hai cửa sổ terminal ở thư mục gốc:

```bash
uvicorn api.api:app --port 8000      # API: http://127.0.0.1:8000/docs
streamlit run app.py                 # giao diện web
```

Trang "Dự đoán giá nhà" của giao diện gọi API ở cổng 8000, nên phải bật API trước.

Có thể thử API trực tiếp trên trình duyệt tại `http://127.0.0.1:8000/docs` (mục `POST /predict` → *Try it out*).

## Quy ước đánh giá

- Mô hình học trên `log1p(price)`; các chỉ số MAE, RMSE, MAPE tính lại trên thang giá gốc (tỷ đồng).
- Chọn mô hình và siêu tham số chỉ dựa trên **train + dev**. Tập **test** chỉ dùng một lần ở bước cuối.
- Kết quả hiện tại nằm trong `reports/`.

## Hạn chế của dữ liệu

- Giá là **giá rao bán** trên tin đăng, không phải giá giao dịch thực tế.
- Giá bị cắt trần quanh 10 tỷ đồng (gần như không có căn nào trên 10 tỷ), nên mô hình không phù hợp để định giá nhà trên mức này.
- Dữ liệu không có yếu tố thời gian; nhiều cột bị thiếu (hướng nhà ~73%, nội thất ~48%, mặt tiền ~39%).