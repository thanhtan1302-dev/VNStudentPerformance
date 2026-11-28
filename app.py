from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS


ROOT = Path(__file__).resolve().parent
ARTIFACTS = {
    "MATH": (ROOT / "model" / "random_forest_model.pkl", ROOT / "scaler" / "scaler.pkl"),
    "LITERATURE": (
        ROOT / "model" / "random_forest_literature_model.pkl",
        ROOT / "scaler" / "scaler_literature.pkl",
    ),
    "PHYSICS": (
        ROOT / "model" / "random_forest_physics_model.pkl",
        ROOT / "scaler" / "scaler_physics.pkl",
    ),
    "CHEMISTRY": (
        ROOT / "model" / "random_forest_chemistry_model.pkl",
        ROOT / "scaler" / "scaler_chemistry.pkl",
    ),
    "BIOLOGY": (
        ROOT / "model" / "random_forest_biology_model.pkl",
        ROOT / "scaler" / "scaler_biology.pkl",
    ),
    "HISTORY": (
        ROOT / "model" / "random_forest_history_model.pkl",
        ROOT / "scaler" / "scaler_history.pkl",
    ),
    "ENGLISH": (
        ROOT / "model" / "random_forest_english_model.pkl",
        ROOT / "scaler" / "scaler_english.pkl",
    ),
}
app = Flask(__name__, static_folder=None)
CORS(app)
models = {target: joblib.load(paths[0]) for target, paths in ARTIFACTS.items()}
FEATURES = {
    target: list(getattr(model, "feature_names_in_", []))
    for target, model in models.items()
}
scalers = {
    target: joblib.load(paths[1]) if paths[1].exists() else None
    for target, paths in ARTIFACTS.items()
}


def build_feature_frame(data, target):
    features_for_target = FEATURES[target]
    if not features_for_target:
        raise ValueError("Mô hình không cung cấp danh sách tên đặc trưng đầu vào.")

    scores = {subject: float(data["scores"][subject]) for subject in (
        "PHYSICS", "CHEMISTRY", "BIOLOGY", "LITERATURE", "HISTORY", "ENGLISH", "MATH"
    )}
    physics = scores["PHYSICS"]
    chemistry = scores["CHEMISTRY"]
    biology = scores["BIOLOGY"]
    science_avg = (physics + chemistry + biology) / 3
    humanities_avg = (scores["LITERATURE"] + scores["HISTORY"] + scores["ENGLISH"]) / 3
    gender = {"Nam": "M", "Nữ": "F", "M": "M", "F": "F"}.get(data["gender"])
    if gender is None:
        raise ValueError("Giới tính phải là Nam hoặc Nữ.")

    numeric = pd.DataFrame([{
        "AGE": float(data["age"]),
        "GRADE": float(data["grade"]),
        "GENDER": 1 if gender == "M" else 0,
        "FATHER_AGE": float(data["father_age"]),
        "MOTHER_AGE": float(data["mother_age"]),
        "CHEMISTRY": chemistry,
        "HISTORY": scores["HISTORY"],
        "LITERATURE": scores["LITERATURE"],
        "BIOLOGY": biology,
        "ENGLISH": scores["ENGLISH"],
        "PHYSICS": physics,
        "MATH": scores["MATH"],
        "PHYSICS_CHEMISTRY_MULT": physics * chemistry,
        "PHYSICS_BIOLOGY_MULT": physics * biology,
        "SCIENCE_COMPLEX_INDEX": physics * 0.5 + chemistry * 0.3 + biology * 0.2,
        "SCIENCE_SUM": physics + chemistry + biology,
        "SCIENCE_AVG": science_avg,
        "HUMANITIES_AVG": humanities_avg,
        "ALL_OTHER_AVG": sum(scores[subject] for subject in (
            "PHYSICS", "CHEMISTRY", "BIOLOGY", "LITERATURE", "HISTORY", "ENGLISH"
        )) / 6,
        "SCIENCE_HUMANITIES_DIFF": science_avg - humanities_avg,
        "MATH_ENGLISH_MULT": scores["MATH"] * scores["ENGLISH"],
        "MATH_HISTORY_MULT": scores["MATH"] * scores["HISTORY"],
        "LIT_COMPLEX_INDEX": (
            scores["ENGLISH"] * 0.5
            + scores["HISTORY"] * 0.3
            + scores["MATH"] * 0.2
        ),
        "MATH_CHEMISTRY_MULT": scores["MATH"] * chemistry,
        "MATH_BIOLOGY_MULT": scores["MATH"] * biology,
        "PHY_COMPLEX_INDEX": (
            scores["MATH"] * 0.5
            + chemistry * 0.3
            + biology * 0.2
        ),
        "MATH_PHYSICS_MULT": scores["MATH"] * physics,
        "CHEM_COMPLEX_INDEX": (
            scores["MATH"] * 0.5
            + physics * 0.3
            + biology * 0.2
        ),
        "BIO_COMPLEX_INDEX": (
            scores["MATH"] * 0.5
            + physics * 0.3
            + chemistry * 0.2
        ),
        "LIT_ENGLISH_MULT": scores["LITERATURE"] * scores["ENGLISH"],
        "HIST_COMPLEX_INDEX": (
            scores["LITERATURE"] * 0.5
            + scores["ENGLISH"] * 0.3
            + scores["MATH"] * 0.2
        ),
        "LIT_MATH_MULT": scores["LITERATURE"] * scores["MATH"],
        "ENG_COMPLEX_INDEX": (
            scores["LITERATURE"] * 0.5
            + scores["HISTORY"] * 0.3
            + scores["MATH"] * 0.2
        ),
    }])

    scaler = scalers[target]
    if scaler is None:
        scaler_path = ARTIFACTS[target][1]
        raise RuntimeError(
            f"Thiếu {scaler_path.name} đã huấn luyện. "
            "Không thể dự đoán đúng nếu chỉ có tệp mô hình."
        )

    scaler_columns = list(getattr(scaler, "feature_names_in_", numeric.columns))
    missing_scaler_columns = [column for column in scaler_columns if column not in numeric.columns]
    if missing_scaler_columns:
        raise ValueError(f"Scaler yêu cầu các cột không có trong dữ liệu: {missing_scaler_columns}")
    scaled = scaler.transform(numeric.loc[:, scaler_columns])
    scaled_frame = pd.DataFrame(scaled, columns=scaler_columns, index=numeric.index)
    numeric.loc[:, scaler_columns] = scaled_frame

    category_values = pd.DataFrame({
        "Area": pd.Categorical([data["area"]], categories=["Mountainous", "Rural", "Urban"]),
        "Father_Job": pd.Categorical([data["father_job"]], categories=[
            "Khác", "Kinh_Doanh_Nho", "Lao_Động_Phổ_Thông", "Nông_Lâm_Ngư_Nghiệp"
        ]),
        "Mother_Job": pd.Categorical([data["mother_job"]], categories=[
            "Khác", "Kinh_Doanh_Nho", "Lao_Động_Phổ_Thông", "Nông_Lâm_Ngư_Nghiệp"
        ]),
    })
    encoded = pd.get_dummies(category_values, prefix=category_values.columns, dtype=int)
    features = pd.concat([numeric, encoded], axis=1)
    return features.reindex(columns=features_for_target, fill_value=0)


@app.get("/")
def index():
    return send_from_directory(ROOT, "index.html")


@app.get("/<path:filename>")
def static_files(filename):
    if filename in {"app.js", "styles.css"}:
        return send_from_directory(ROOT, filename)
    return jsonify({"error": "Không tìm thấy tài nguyên."}), 404


@app.post("/api/predict")
def predict():
    data = request.get_json(silent=True) or {}
    try:
        predictions = {}
        for target in ARTIFACTS:
            row = build_feature_frame(data, target)
            prediction = float(models[target].predict(row)[0])
            if not pd.notna(prediction):
                raise ValueError("Mô hình trả về kết quả không hợp lệ.")
            predictions[target] = float(pd.Series([prediction]).clip(0, 10).iloc[0])
        return jsonify({"predictions": predictions})
    except (KeyError, TypeError, ValueError) as error:
        return jsonify({"error": str(error)}), 400
    except RuntimeError as error:
        return jsonify({"error": str(error)}), 503
    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({"error": "Không thể dự đoán. Hãy kiểm tra phiên bản thư viện và dữ liệu mô hình."}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)