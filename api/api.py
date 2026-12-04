import sys
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from predict import MODEL_FILES, available_models, load_model, model_path, predict_price


app = FastAPI(title="API dự đoán giá nhà TP.HCM")


class House(BaseModel):
    model: str = Field("XGBoost", examples=["XGBoost"])
    area: float = Field(gt=0, examples=[60])
    district: str = Field(min_length=1, examples=["Gò Vấp"])
    floors: Optional[int] = Field(None, ge=1, examples=[3])
    bedrooms: Optional[int] = Field(None, ge=1, examples=[3])
    bathrooms: Optional[int] = Field(None, ge=1, examples=[3])
    frontage: Optional[float] = Field(None, gt=0, examples=[4.5])
    access_road: Optional[float] = Field(None, gt=0, examples=[6])
    legal_status: Optional[str] = Field(None, examples=["Have certificate"])
    furniture_state: Optional[str] = Field(None, examples=["Full"])
    house_direction: Optional[str] = Field(None, examples=["Đông"])


@app.get("/models")
def list_models():
    return {"models": available_models()}


@app.post("/predict")
def predict(house: House):
    if house.model not in MODEL_FILES:
        raise HTTPException(400, f"Không có mô hình tên '{house.model}'")
    path = model_path(house.model)
    if not path.exists():
        raise HTTPException(404, f"Không tìm thấy file {path.name}")
    try:
        model = load_model(house.model)
    except Exception as e:
        raise HTTPException(500, f"Không nạp được model: {e}")

    data = house.model_dump(exclude={"model"})
    try:
        price = float(predict_price(model, pd.DataFrame([data]))[0])
    except Exception as e:
        raise HTTPException(500, f"Không dự đoán được: {e}")
    return {"model": house.model, "predicted_price": round(price, 2), "unit": "tỷ đồng"}