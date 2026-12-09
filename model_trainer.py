from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from history_storage import load_history_from_database


BASE_DIR = Path(__file__).resolve().parent
CLEAN_DATA_PATH = BASE_DIR / "clean_data.csv"
HISTORY_PATH = BASE_DIR / "prediction_history.csv"
MODEL_PKL_DIR = BASE_DIR / "model_pkl"
MODEL_PKL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_PKL_DIR / "random_forest_model.pkl"
PREPROCESSING_PATH = MODEL_PKL_DIR / "random_forest_preprocessing.pkl"
VERSIONS_DIR = BASE_DIR / "model_versions"


def clean_job(job_name):
    if pd.isna(job_name):
        return "Khác"
    job = str(job_name).strip().lower()
    if any(key in job for key in ["farmer", "farming", "nuôi", "thủy", "fish", "livestock", "ngư", "nông", "lâm", "rẫy", "vườn"]):
        return "Nông_Lâm_Ngư_Nghiệp"
    if any(key in job for key in ["business", "sale", "shop", "buôn", "bán", "thương", "may", "tiệm", "freelance"]):
        return "Kinh_Doanh_Nho"
    if any(key in job for key in ["worker", "labor", "thợ", "công nhân", "lái xe", "bảo vệ", "phụ tá"]):
        return "Lao_Động_Phổ_Thông"
    return "Khác"


def history_rows_to_training_frame(history, preprocessing):
    usable = history.copy()
    usable["math_actual"] = pd.to_numeric(usable["math_actual"], errors="coerce")
    usable = usable.loc[usable["math_actual"].notna() & (usable["math_actual"] > 0)].copy()
    if usable.empty:
        return pd.DataFrame()

    rows = []
    for _, row in usable.iterrows():
        try:
            father_job = clean_job(row.get("father_job"))
            mother_job = clean_job(row.get("mother_job"))
            values = {
                "AGE": float(row["age"]),
                "GRADE": float(row["grade"]),
                "GENDER": 1 if str(row.get("gender", "Nam")).strip().lower().startswith("nam") else 0,
                "FATHER_AGE": float(row["father_age"]),
                "MOTHER_AGE": float(row["mother_age"]),
                "CHEMISTRY": float(row["CHEMISTRY"]),
                "HISTORY": float(row["HISTORY"]),
                "LITERATURE": float(row["LITERATURE"]),
                "BIOLOGY": float(row["BIOLOGY"]),
                "ENGLISH": float(row["ENGLISH"]),
                "PHYSICS": float(row["PHYSICS"]),
                "MATH": float(row["math_actual"]),
            }
            physics = values["PHYSICS"]
            chemistry = values["CHEMISTRY"]
            biology = values["BIOLOGY"]
            history_score = values["HISTORY"]
            literature = values["LITERATURE"]
            english = values["ENGLISH"]
            science_sum = physics + chemistry + biology
            values.update({
                "PHYSICS_CHEMISTRY_MULT": physics * chemistry,
                "PHYSICS_BIOLOGY_MULT": physics * biology,
                "SCIENCE_COMPLEX_INDEX": physics * 0.5 + chemistry * 0.3 + biology * 0.2,
                "SCIENCE_SUM": science_sum,
                "SCIENCE_AVG": science_sum / 3,
                "HUMANITIES_AVG": (literature + english + history_score) / 3,
                "ALL_OTHER_AVG": sum([
                    chemistry, history_score, literature, biology, english, physics
                ]) / 6,
                "SCIENCE_HUMANITIES_DIFF": (science_sum / 3) - ((literature + english + history_score) / 3),
            })

            area = str(row.get("residential_area", "")).strip()
            values.update({
                "Area_Mountainous": int(area == "Mountainous"),
                "Area_Rural": int(area == "Rural"),
                "Area_Urban": int(area == "Urban"),
                "Father_Job_Khác": int(father_job == "Khác"),
                "Father_Job_Kinh_Doanh_Nho": int(father_job == "Kinh_Doanh_Nho"),
                "Father_Job_Lao_Động_Phổ_Thông": int(father_job == "Lao_Động_Phổ_Thông"),
                "Father_Job_Nông_Lâm_Ngư_Nghiệp": int(father_job == "Nông_Lâm_Ngư_Nghiệp"),
                "Mother_Job_Khác": int(mother_job == "Khác"),
                "Mother_Job_Kinh_Doanh_Nho": int(mother_job == "Kinh_Doanh_Nho"),
                "Mother_Job_Lao_Động_Phổ_Thông": int(mother_job == "Lao_Động_Phổ_Thông"),
                "Mother_Job_Nông_Lâm_Ngư_Nghiệp": int(mother_job == "Nông_Lâm_Ngư_Nghiệp"),
            })

            frame = pd.DataFrame([values])
            for column, median in preprocessing["numeric_medians"].items():
                if column in frame.columns:
                    frame[column] = frame[column].fillna(median)
            for column in preprocessing["continuous_cols"]:
                if column not in frame.columns:
                    frame[column] = preprocessing["numeric_medians"].get(column, 0)
            frame[preprocessing["continuous_cols"]] = preprocessing["scaler"].transform(
                frame[preprocessing["continuous_cols"]]
            )
            rows.append(frame)
        except (TypeError, ValueError, KeyError):
            continue

    if not rows:
        return pd.DataFrame()
    result = pd.concat(rows, ignore_index=True)
    feature_columns = preprocessing["feature_columns"]
    result = result.reindex(columns=feature_columns + ["MATH"], fill_value=0)
    result["MATH"] = pd.to_numeric(result["MATH"], errors="coerce")
    return result


def retrain_random_forest():
    load_history_from_database(HISTORY_PATH)
    history_data_hash = get_history_data_hash()
    last_history_hash = get_last_trained_history_hash()
    if history_data_hash is not None and history_data_hash == last_history_hash:
        return {
            "trained": False,
            "reason": "no_new_data",
            "message": "Chưa có dữ liệu mới trong prediction_history.csv.",
        }

    if not CLEAN_DATA_PATH.exists():
        raise FileNotFoundError("Không tìm thấy clean_data.csv.")
    if not HISTORY_PATH.exists():
        raise FileNotFoundError("Không tìm thấy prediction_history.csv.")
    if not PREPROCESSING_PATH.exists():
        raise FileNotFoundError("Không tìm thấy random_forest_preprocessing.pkl.")

    preprocessing = joblib.load(PREPROCESSING_PATH)
    clean = pd.read_csv(CLEAN_DATA_PATH)
    history = pd.read_csv(HISTORY_PATH, encoding="utf-8-sig")
    history_rows = history_rows_to_training_frame(history, preprocessing)

    if history_rows.empty:
        raise ValueError("prediction_history.csv chưa có dòng hợp lệ với điểm Toán thực tế lớn hơn 0.")

    target = "MATH"
    if target not in clean.columns:
        raise ValueError("clean_data.csv không có cột mục tiêu MATH.")

    combined = pd.concat([clean, history_rows], ignore_index=True)
    combined = combined.drop_duplicates().reset_index(drop=True)

    feature_columns = preprocessing["feature_columns"]
    missing = [column for column in feature_columns if column not in combined.columns]
    if missing:
        raise ValueError("Thiếu cột dữ liệu huấn luyện: " + ", ".join(missing))

    X = combined.reindex(columns=feature_columns).apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(combined[target], errors="coerce")
    valid = X.notna().all(axis=1) & y.notna()
    X = X.loc[valid]
    y = y.loc[valid]

    if len(X) < 20:
        raise ValueError("Cần ít nhất 20 dòng dữ liệu hợp lệ để huấn luyện lại.")

    test_size = 0.2 if len(X) >= 10 else 0.25
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

    model = RandomForestRegressor(
        n_estimators=400,
        max_depth=15,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "MAE": float(mean_absolute_error(y_test, predictions)),
        "RMSE": float(mean_squared_error(y_test, predictions) ** 0.5),
        "R2": float(r2_score(y_test, predictions)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "total_rows": int(len(X)),
        "clean_rows": int(len(clean)),
        "history_rows_added": int(len(history_rows)),
    }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    version = f"rf_{timestamp}"
    version_dir = VERSIONS_DIR / version
    version_dir.mkdir(parents=True, exist_ok=False)

    merged_path = version_dir / "clean_data_with_history.csv"
    combined.to_csv(merged_path, index=False, encoding="utf-8-sig")

    model_path = version_dir / "random_forest_model.pkl"
    preprocessing_path = version_dir / "random_forest_preprocessing.pkl"
    joblib.dump(model, model_path)
    joblib.dump(preprocessing, preprocessing_path)

    report = {
        "version": version,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "algorithm": "RandomForestRegressor",
        "parameters": model.get_params(),
        "metrics": metrics,
        "data_files": {
            "clean_data": str(CLEAN_DATA_PATH),
            "history": str(HISTORY_PATH),
            "merged_training_data": str(merged_path),
        },
        "artifacts": {
            "model": str(model_path),
            "preprocessing": str(preprocessing_path),
        },
    }
    report_path = version_dir / "training_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest_path = VERSIONS_DIR / "model_versions.json"
    existing_versions = []
    if manifest_path.exists():
        try:
            manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            existing_versions = manifest_data.get("versions", [])
        except (json.JSONDecodeError, OSError):
            existing_versions = []

    history_snapshot_path = version_dir / "prediction_history.csv"
    shutil.copy2(HISTORY_PATH, history_snapshot_path)

    version_entry = {
        "version": version,
        "created_at": report["created_at"],
        "metrics": metrics,
        "model": str(model_path),
        "preprocessing": str(preprocessing_path),
        "training_report": str(report_path),
        "merged_training_data": str(merged_path),
        "history_snapshot": str(history_snapshot_path),
        "history_data_hash": history_data_hash,
    }
    existing_versions = [item for item in existing_versions if item.get("version") != version]
    existing_versions.append(version_entry)
    manifest = {
        "latest_version": version,
        "latest_created_at": report["created_at"],
        "latest_metrics": metrics,
        "history_data_hash": history_data_hash,
        "versions": sorted(existing_versions, key=lambda item: item.get("created_at", ""), reverse=True),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    backup_clean = version_dir / "clean_data_before_update.csv"
    shutil.copy2(CLEAN_DATA_PATH, backup_clean)

    temp_clean = CLEAN_DATA_PATH.with_suffix(".csv.tmp")
    temp_clean.unlink(missing_ok=True)
    try:
        combined.to_csv(temp_clean, index=False, encoding="utf-8-sig")
        temp_clean.replace(CLEAN_DATA_PATH)
    except PermissionError as error:
        temp_clean.unlink(missing_ok=True)
        raise PermissionError(
            "Không thể ghi clean_data.csv. Hãy đóng file CSV đang mở trong Excel hoặc công cụ khác rồi thử lại."
        ) from error

    temp_model = MODEL_PATH.with_suffix(".pkl.tmp")
    joblib.dump(model, temp_model)
    temp_model.replace(MODEL_PATH)

    temp_preprocessing = PREPROCESSING_PATH.with_suffix(".pkl.tmp")
    joblib.dump(preprocessing, temp_preprocessing)
    temp_preprocessing.replace(PREPROCESSING_PATH)

    report["trained"] = True
    report["backup_clean_data"] = str(backup_clean)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    return report


def get_history_data_hash():
    if not HISTORY_PATH.exists():
        return None
    history = pd.read_csv(HISTORY_PATH, encoding="utf-8-sig")
    usable = history.copy()
    usable["math_actual"] = pd.to_numeric(usable["math_actual"], errors="coerce")
    usable = usable.loc[usable["math_actual"].notna() & (usable["math_actual"] > 0)]
    if usable.empty:
        return hashlib.sha256(b"").hexdigest()
    normalized = usable.to_json(orient="records", force_ascii=False, date_format="iso")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def get_last_trained_history_hash():
    manifest_path = VERSIONS_DIR / "model_versions.json"
    if not manifest_path.exists():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return manifest.get("history_data_hash")
    except (json.JSONDecodeError, OSError):
        return None
