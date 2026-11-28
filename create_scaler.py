from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT.parent / "VN Student Performance.xlsx"
MODEL_PATH = ROOT / "model" / "random_forest_model.pkl"
SCALER_PATH = ROOT / "scaler" / "scaler.pkl"
TARGET_COLUMN = "MATH"


def create_scaler():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy dữ liệu huấn luyện: {DATA_PATH}")

    data = pd.read_excel(DATA_PATH, sheet_name=0).copy()
    physics = data["PHYSICS"]
    chemistry = data["CHEMISTRY"]
    biology = data["BIOLOGY"]
    science_sum = physics + chemistry + biology
    science_avg = science_sum / 3.0
    humanities_avg = (data["LITERATURE"] + data["ENGLISH"] + data["HISTORY"]) / 3.0

    data["PHYSICS_CHEMISTRY_MULT"] = physics * chemistry
    data["PHYSICS_BIOLOGY_MULT"] = physics * biology
    data["SCIENCE_COMPLEX_INDEX"] = physics * 0.5 + chemistry * 0.3 + biology * 0.2
    data["SCIENCE_SUM"] = science_sum
    data["SCIENCE_AVG"] = science_avg
    data["HUMANITIES_AVG"] = humanities_avg
    data["ALL_OTHER_AVG"] = data[[
        "CHEMISTRY", "HISTORY", "LITERATURE", "BIOLOGY", "ENGLISH", "PHYSICS"
    ]].mean(axis=1)
    data["SCIENCE_HUMANITIES_DIFF"] = science_avg - humanities_avg

    numeric_columns = list(data.select_dtypes(include=[np.number]).columns)
    continuous_columns = [
        column for column in numeric_columns
        if column not in {"STUDENT_ID", "GENDER", TARGET_COLUMN}
    ]
    if not continuous_columns:
        raise ValueError("Không tìm thấy cột liên tục để fit scaler.")

    for column in numeric_columns:
        data[column] = data[column].fillna(data[column].median())

    scaler = StandardScaler()
    scaler.fit(data[continuous_columns])

    model = joblib.load(MODEL_PATH)
    model_features = set(getattr(model, "feature_names_in_", []))
    scaler_features = set(scaler.feature_names_in_)
    if not scaler_features.issubset(model_features):
        raise ValueError(
            "Scaler và model không đồng bộ. "
            f"Các cột scaler không có trong model: {sorted(scaler_features - model_features)}"
        )

    joblib.dump(scaler, SCALER_PATH)
    return scaler


if __name__ == "__main__":
    fitted_scaler = create_scaler()
    print(f"Đã lưu scaler: {SCALER_PATH}")
    print(f"Số dòng dùng để fit: {fitted_scaler.n_samples_seen_}")
    print(f"Số cột liên tục: {len(fitted_scaler.feature_names_in_)}")