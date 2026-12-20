from pathlib import Path
from html import escape
from datetime import datetime
from uuid import uuid4
import json
import io

import joblib
import pandas as pd
import shap
import streamlit as st

from ui_styles import apply_app_styles, render_app_header
from model_trainer import retrain_random_forest
from history_storage import (
    load_history_from_database,
    save_history_to_database,
)


BASE_DIR = Path(__file__).resolve().parent
MODEL_PKL_DIR = BASE_DIR / "model_pkl"
MODEL_PKL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_PKL_DIR / "random_forest_model.pkl"
PREPROCESSING_PATH = MODEL_PKL_DIR / "random_forest_preprocessing.pkl"
HISTORY_PATH = BASE_DIR / "prediction_history.csv"


def format_history_timestamp(value):
    if pd.isna(value):
        return ""
    timestamp_text = str(value).strip()
    if not timestamp_text:
        return ""
    normalized = timestamp_text[:-1] + "+00:00" if timestamp_text.endswith("Z") else timestamp_text
    try:
        parsed = pd.Timestamp(normalized)
        if parsed.tz is not None:
            parsed = parsed.tz_convert(None)
        return parsed.strftime("%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError):
        return timestamp_text.replace("+07:00", "").replace("+07", "")


def load_latest_model_manifest():
    manifest_path = BASE_DIR / "model_versions" / "model_versions.json"
    if not manifest_path.exists():
        return None
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


HISTORY_COLUMNS = [
    "prediction_id",
    "timestamp",
    "student_id",
    "grade",
    "assessment_type",
    "age",
    "gender",
    "residential_area",
    "father_age",
    "father_job",
    "mother_age",
    "mother_job",
    "CHEMISTRY",
    "HISTORY",
    "LITERATURE",
    "BIOLOGY",
    "ENGLISH",
    "PHYSICS",
    "math_actual",
    "predicted_math",
    "risk_status",
    "absolute_error",
    "relative_accuracy_percent",
]

NUMERIC_HISTORY_COLUMNS = [
    "age", "grade", "father_age", "mother_age", "CHEMISTRY", "HISTORY",
    "LITERATURE", "BIOLOGY", "ENGLISH", "PHYSICS", "math_actual",
    "predicted_math", "absolute_error", "relative_accuracy_percent",
]


def normalize_history(history):
    history = history.copy()
    for column in HISTORY_COLUMNS:
        if column not in history.columns:
            history[column] = pd.NA

    history = history.reindex(columns=HISTORY_COLUMNS)
    history["prediction_id"] = history["prediction_id"].astype("string")
    history["student_id"] = history["student_id"].astype("string")
    for column in NUMERIC_HISTORY_COLUMNS:
        history[column] = pd.to_numeric(history[column], errors="coerce")
    history["predicted_math"] = history["predicted_math"].round(2)

    history = history.drop_duplicates(subset=["prediction_id"], keep="last")
    missing_ids = history["prediction_id"].isna() | (history["prediction_id"].str.strip() == "")
    if missing_ids.any():
        history.loc[missing_ids, "prediction_id"] = [str(uuid4()) for _ in range(int(missing_ids.sum()))]

    history["prediction_id"] = history["prediction_id"].astype(str)
    return history.reset_index(drop=True)


def load_prediction_history():
    history = load_history_from_database(HISTORY_PATH)
    if history is None:
        if not HISTORY_PATH.exists():
            return pd.DataFrame(columns=HISTORY_COLUMNS)
        read_options = {
            "dtype": {"prediction_id": "string", "student_id": "string"},
            "sep": None,
            "engine": "python",
        }
        try:
            history = pd.read_csv(HISTORY_PATH, encoding="utf-8-sig", **read_options)
        except UnicodeDecodeError:
            history = pd.read_csv(HISTORY_PATH, encoding="cp1258", **read_options)
    return normalize_history(history)


def save_prediction_history(history):
    history = normalize_history(history)
    save_history_to_database(history)
    legacy_temporary_path = HISTORY_PATH.with_suffix(".csv.tmp")
    legacy_temporary_path.unlink(missing_ok=True)

    temporary_path = HISTORY_PATH.with_name(f"{HISTORY_PATH.stem}.{uuid4().hex}.tmp")

    try:
        history.to_csv(temporary_path, index=False, encoding="utf-8-sig")
        with temporary_path.open("rb") as source, HISTORY_PATH.open("wb") as target:
            target.write(source.read())
            target.flush()
        temporary_path.unlink(missing_ok=True)
    except PermissionError as error:
        temporary_path.unlink(missing_ok=True)
        raise PermissionError(
            f"Không thể ghi file lịch sử '{HISTORY_PATH}'. Hãy đóng file CSV nếu đang mở trong Excel hoặc chương trình khác, rồi nhấn lại nút."
        ) from error


def recalculate_history_row(row, model, preprocessing):
    normalized_jobs = {
        "Nông, lâm, ngư nghiệp": "Farmer",
        "Kinh doanh": "Business",
        "Lao động phổ thông": "Worker",
        "Khác": "Others",
    }
    values = {
        "AGE": float(row["age"]),
        "GRADE": int(float(row["grade"])),
        "GENDER": {"Nam": "M", "Nữ": "F"}.get(str(row["gender"]), str(row["gender"])),
        "RESIDENTIAL_AREA": row["residential_area"],
        "FATHER_AGE": float(row["father_age"]),
        "FATHER_JOB": normalized_jobs.get(row["father_job"], row["father_job"]),
        "MOTHER_AGE": float(row["mother_age"]),
        "MOTHER_JOB": normalized_jobs.get(row["mother_job"], row["mother_job"]),
        "CHEMISTRY": float(row["CHEMISTRY"]),
        "HISTORY": float(row["HISTORY"]),
        "LITERATURE": float(row["LITERATURE"]),
        "BIOLOGY": float(row["BIOLOGY"]),
        "ENGLISH": float(row["ENGLISH"]),
        "PHYSICS": float(row["PHYSICS"]),
    }
    features = build_feature_row(values, preprocessing)
    prediction = round(float(model.predict(features)[0]), 2)

    if prediction >= 6.5:
        risk_status = "An toàn"
    elif prediction >= 5.0:
        risk_status = "Cần theo dõi"
    else:
        risk_status = "Nguy cơ cao"

    actual = pd.to_numeric(pd.Series([row["math_actual"]]), errors="coerce").iloc[0]
    risk_status = get_combined_math_risk(actual, prediction)

    if pd.notna(actual) and actual > 0:
        absolute_error = abs(prediction - float(actual))
        relative_accuracy = 100 * (1 - absolute_error / float(actual))
        relative_accuracy = max(0.0, min(100.0, relative_accuracy))
    else:
        absolute_error = pd.NA
        relative_accuracy = pd.NA

    return prediction, risk_status, absolute_error, relative_accuracy


def recalculate_history(history, model, preprocessing, session_id=None):
    history = history.copy()
    indexes = (
        history.index[history["prediction_id"].astype(str) == str(session_id)].tolist()
        if session_id is not None
        else history.index.tolist()
    )
    for row_index in indexes:
        prediction, risk_status, absolute_error, relative_accuracy = recalculate_history_row(
            history.loc[row_index], model, preprocessing
        )
        history.loc[row_index, "predicted_math"] = prediction
        history.loc[row_index, "risk_status"] = risk_status
        history.loc[row_index, "absolute_error"] = absolute_error
        history.loc[row_index, "relative_accuracy_percent"] = relative_accuracy
    return history


HISTORY_LABELS = {
    "prediction_id": "Mã phiên",
    "timestamp": "Thời gian",
    "student_id": "Mã học sinh",
    "grade": "Khối lớp",
    "assessment_type": "Loại điểm",
    "age": "Tuổi",
    "gender": "Giới tính",
    "residential_area": "Khu vực",
    "father_age": "Tuổi bố",
    "father_job": "Nghề bố",
    "mother_age": "Tuổi mẹ",
    "mother_job": "Nghề mẹ",
    "CHEMISTRY": "Hóa học",
    "HISTORY": "Lịch sử",
    "LITERATURE": "Ngữ văn",
    "BIOLOGY": "Sinh học",
    "ENGLISH": "Tiếng Anh",
    "PHYSICS": "Vật lý",
    "math_actual": "Toán thực tế",
    "predicted_math": "Toán dự đoán",
    "risk_status": "Trạng thái",
    "absolute_error": "Sai số tuyệt đối",
    "relative_accuracy_percent": "Độ chính xác tương đối (%)",
}


def history_option_label(history, session_id):
    row = history.loc[history["prediction_id"].astype(str) == session_id].iloc[0]
    student_code = row["student_id"]
    student_label = str(student_code) if pd.notna(student_code) and str(student_code) else "Không mã"
    timestamp_label = format_history_timestamp(row["timestamp"])
    return f"{student_label} · {row['assessment_type']} · {timestamp_label}"


def resolve_model_artifact_path(path_value):
    if not path_value:
        return None
    path = Path(str(path_value))
    if not path.is_absolute():
        path = BASE_DIR / path
    return path.resolve()


def get_available_model_versions(manifest):
    if not manifest:
        return []

    available = []
    seen = set()
    for entry in manifest.get("versions", []):
        version = str(entry.get("version", "")).strip()
        if not version or version in seen:
            continue

        version_dir = BASE_DIR / "model_versions" / version
        model_path = version_dir / "random_forest_model.pkl"
        preprocessing_path = version_dir / "random_forest_preprocessing.pkl"

        if not model_path.exists() or not preprocessing_path.exists():
            manifest_model_path = resolve_model_artifact_path(entry.get("model"))
            manifest_preprocessing_path = resolve_model_artifact_path(entry.get("preprocessing"))
            if manifest_model_path and manifest_model_path.exists():
                model_path = manifest_model_path
            if manifest_preprocessing_path and manifest_preprocessing_path.exists():
                preprocessing_path = manifest_preprocessing_path

        if not model_path.exists() or not preprocessing_path.exists():
            continue

        seen.add(version)
        available.append({
            "version": version,
            "created_at": entry.get("created_at", ""),
            "metrics": entry.get("metrics", {}),
            "model_path": model_path,
            "preprocessing_path": preprocessing_path,
        })
    return available


@st.cache_resource
def load_artifacts(model_path=None, preprocessing_path=None):
    model_path = resolve_model_artifact_path(model_path) if model_path else MODEL_PATH
    preprocessing_path = resolve_model_artifact_path(preprocessing_path) if preprocessing_path else PREPROCESSING_PATH
    if not model_path.exists() or not preprocessing_path.exists():
        raise FileNotFoundError(
            "Chưa có mô hình hoặc phiên bản đã chọn không còn tồn tại."
        )
    model = joblib.load(model_path)
    preprocessing = joblib.load(preprocessing_path)

    required_keys = {"numeric_medians", "continuous_cols", "scaler", "feature_columns"}
    missing_keys = required_keys.difference(preprocessing)
    if missing_keys:
        raise ValueError(
            "Metadata preprocessing bị thiếu: " + ", ".join(sorted(missing_keys))
        )

    feature_columns = preprocessing["feature_columns"]
    if not feature_columns or len(feature_columns) != len(set(feature_columns)):
        raise ValueError("Danh sách đặc trưng trong preprocessing không hợp lệ.")

    model_n_features = getattr(model, "n_features_in_", None)
    if model_n_features is not None and int(model_n_features) != len(feature_columns):
        raise ValueError(
            f"Mô hình yêu cầu {model_n_features} đặc trưng, nhưng preprocessing cung cấp {len(feature_columns)}."
        )
    return model, preprocessing


@st.cache_resource
def load_shap_explainer(_model):
    return shap.TreeExplainer(_model)


def clean_job(job_name):
    if pd.isna(job_name):
        return "Khác"
    job = str(job_name).strip().lower()

    if any(key in job for key in ["farmer", "farming", "nuôi", "thủy", "famer", "fish", "aquaculture", "livestock", "ngư", "nông", "lâm", "rẫy", "vườn"]):
        return "Nông_Lâm_Ngư_Nghiệp"
    if any(key in job for key in ["business", "bussiness", "sale", "shop", "tailor", "nail", "buôn", "bán", "thương", "may", "tiệm", "freelancer", "freelance"]):
        return "Kinh_Doanh_Nho"
    if any(key in job for key in ["worker", "earner", "photographer", "labor", "carpenter", "instructor", "security", "driver", "mechanic", "mason", "electrician", "thợ", "công nhân", "lái xe", "bảo vệ", "phụ tá"]):
        return "Lao_Động_Phổ_Thông"
    return "Khác"


def build_feature_row(values, preprocessing):
    row = dict(values)
    row["FATHER_JOB_CLEANED"] = clean_job(row["FATHER_JOB"])
    row["MOTHER_JOB_CLEANED"] = clean_job(row["MOTHER_JOB"])
    row["PHYSICS_CHEMISTRY_MULT"] = row["PHYSICS"] * row["CHEMISTRY"]
    row["PHYSICS_BIOLOGY_MULT"] = row["PHYSICS"] * row["BIOLOGY"]
    row["SCIENCE_COMPLEX_INDEX"] = (
        row["PHYSICS"] * 0.5 + row["CHEMISTRY"] * 0.3 + row["BIOLOGY"] * 0.2
    )
    row["SCIENCE_SUM"] = row["PHYSICS"] + row["CHEMISTRY"] + row["BIOLOGY"]
    row["SCIENCE_AVG"] = row["SCIENCE_SUM"] / 3.0
    row["HUMANITIES_AVG"] = (
        row["LITERATURE"] + row["ENGLISH"] + row["HISTORY"]
    ) / 3.0
    row["ALL_OTHER_AVG"] = sum(
        row[subject]
        for subject in ["CHEMISTRY", "HISTORY", "LITERATURE", "BIOLOGY", "ENGLISH", "PHYSICS"]
    ) / 6.0
    row["SCIENCE_HUMANITIES_DIFF"] = row["SCIENCE_AVG"] - row["HUMANITIES_AVG"]

    frame = pd.DataFrame([row])
    for column, median in preprocessing["numeric_medians"].items():
        if column in frame.columns:
            frame[column] = frame[column].fillna(median)

    continuous_cols = preprocessing["continuous_cols"]
    frame[continuous_cols] = preprocessing["scaler"].transform(frame[continuous_cols])
    frame["GENDER"] = frame["GENDER"].map({"M": 1, "F": 0})
    frame = frame.drop(
        columns=["STUDENT_ID", "FATHER_JOB", "MOTHER_JOB"], errors="ignore"
    )
    frame = pd.get_dummies(
        frame,
        columns=["RESIDENTIAL_AREA", "FATHER_JOB_CLEANED", "MOTHER_JOB_CLEANED"],
        prefix=["Area", "Father_Job", "Mother_Job"],
        dtype=int,
    )
    return frame.reindex(columns=preprocessing["feature_columns"], fill_value=0)


FEATURE_LABELS = {
    "AGE": "Tuổi học sinh",
    "GRADE": "Khối lớp",
    "FATHER_AGE": "Tuổi bố",
    "MOTHER_AGE": "Tuổi mẹ",
    "CHEMISTRY": "Hóa học",
    "HISTORY": "Lịch sử",
    "LITERATURE": "Ngữ văn",
    "BIOLOGY": "Sinh học",
    "ENGLISH": "Tiếng Anh",
    "PHYSICS": "Vật lý",
    "PHYSICS_CHEMISTRY_MULT": "Tương tác Vật lý × Hóa học",
    "PHYSICS_BIOLOGY_MULT": "Tương tác Vật lý × Sinh học",
    "SCIENCE_COMPLEX_INDEX": "Chỉ số tổng hợp KHTN",
    "SCIENCE_SUM": "Tổng điểm KHTN",
    "SCIENCE_AVG": "Trung bình KHTN",
    "HUMANITIES_AVG": "Trung bình KHXH và ngôn ngữ",
    "ALL_OTHER_AVG": "Trung bình 6 môn khác",
    "SCIENCE_HUMANITIES_DIFF": "Chênh lệch KHTN và KHXH",
    "GENDER": "Giới tính",
}


def format_feature_label(name):
    prefixes = {
        "Area_": "Khu vực: ",
        "Father_Job_": "Nghề bố: ",
        "Mother_Job_": "Nghề mẹ: ",
    }
    for prefix, label in prefixes.items():
        if name.startswith(prefix):
            return label + name.removeprefix(prefix)
    return FEATURE_LABELS.get(name, name)


def build_prediction_explanation(model, features, preprocessing, explainer):
    feature_names = preprocessing["feature_columns"]

    importance = pd.Series(
        model.feature_importances_, index=feature_names
    ).sort_values(ascending=False).head(5)
    global_features = pd.DataFrame(
        {
            "Đặc trưng": [format_feature_label(name) for name in importance.index],
            "Tầm quan trọng toàn cục (%)": (importance.values * 100).round(2),
        }
    )

    try:
        explanation = explainer(features)
        raw_values = getattr(explanation, "values", explanation)
        raw_values = raw_values[0] if getattr(raw_values, "ndim", 1) >= 1 else raw_values

        if hasattr(raw_values, "shape") and len(raw_values.shape) > 1:
            raw_values = raw_values[:, 0]
        contributions = [float(value) for value in raw_values]

        raw_base = getattr(explanation, "base_values", 0)
        if hasattr(raw_base, "flatten"):
            base_value = float(raw_base.flatten()[0])
        else:
            base_value = float(raw_base)

        if len(contributions) != len(feature_names):
            raise ValueError("SHAP trả về số lượng đặc trưng không khớp model.")

        ranked_indices = sorted(
            range(len(feature_names)),
            key=lambda index: abs(contributions[index]),
            reverse=True,
        )[:5]
        local_features = pd.DataFrame(
            {
                "Đặc trưng": [format_feature_label(feature_names[index]) for index in ranked_indices],
                "Đóng góp SHAP (điểm)": [round(contributions[index], 3) for index in ranked_indices],
            }
        )
        narratives = []
        for index in ranked_indices[:3]:
            contribution = contributions[index]
            if abs(contribution) < 0.01:
                continue
            direction = "cao hơn" if contribution > 0 else "thấp hơn"
            narratives.append(
                f"{format_feature_label(feature_names[index])} đóng góp "
                f"{contribution:+.2f} điểm, làm dự báo {direction} mức nền."
            )
        if not narratives:
            narratives.append("Các đặc trưng hiện tại chỉ làm thay đổi rất ít so với mức dự báo nền.")
        return base_value, narratives, local_features, global_features, None, feature_names, contributions
    except Exception as error:
        local_features = pd.DataFrame(
            {
                "Đặc trưng": [format_feature_label(name) for name in importance.index],
                "Tầm quan trọng toàn cục (%)": (importance.values * 100).round(2),
            }
        )
        return (
            float(model.predict(features)[0]),
            ["SHAP không khả dụng; ứng dụng đang dùng tầm quan trọng đặc trưng của Random Forest."],
            local_features,
            global_features,
            f"Không thể tạo giải thích SHAP: {error}",
            feature_names,
            [0.0] * len(feature_names),
        )


def build_history_recommendation(row):
    subject_labels = {
        "CHEMISTRY": "Hóa học",
        "HISTORY": "Lịch sử",
        "LITERATURE": "Ngữ văn",
        "BIOLOGY": "Sinh học",
        "ENGLISH": "Tiếng Anh",
        "PHYSICS": "Vật lý",
    }
    subjects = []
    for column, label in subject_labels.items():
        score = pd.to_numeric(pd.Series([row.get(column)]), errors="coerce").iloc[0]
        subjects.append((float(score) if pd.notna(score) else 0.0, label))

    subjects.sort(key=lambda item: item[0])
    lowest_subjects = subjects[:3]

    actual_math = pd.to_numeric(pd.Series([row.get("math_actual")]), errors="coerce").iloc[0]
    predicted_math = pd.to_numeric(pd.Series([row.get("predicted_math")]), errors="coerce").iloc[0]
    combined_math_risk = get_combined_math_risk(actual_math, predicted_math)

    recommendation_subjects = [(score, label) for score, label in lowest_subjects]
    if combined_math_risk == "Nguy cơ cao":
        actual_text = get_math_risk_status(actual_math)
        predicted_text = get_math_risk_status(predicted_math)

        if pd.notna(actual_math):
            math_score = float(actual_math)
        elif pd.notna(predicted_math):
            math_score = float(predicted_math)
        else:
            math_score = 0.0

        if not any(label == "Toán" for _, label in recommendation_subjects):
            recommendation_subjects = [(math_score, "Toán")] + recommendation_subjects[:2]

        return "Ưu tiên: " + "; ".join(
            f"{label} ({score:.1f})" for score, label in recommendation_subjects
        ) + f" | Trạng thái Toán: {combined_math_risk} (thực tế: {actual_text or 'chưa có'}; dự đoán: {predicted_text or 'chưa có'})"

    return "Ưu tiên: " + "; ".join(
        f"{label} ({score:.1f})" for score, label in recommendation_subjects
    ) + f" | Trạng thái Toán: {combined_math_risk}"


def get_math_risk_status(score):
    if pd.isna(score):
        return None
    score = float(score)
    if score >= 6.5:
        return "An toàn"
    if score >= 5.0:
        return "Cần theo dõi"
    return "Nguy cơ cao"


def get_combined_math_risk(actual_score, predicted_score):
    statuses = [
        get_math_risk_status(actual_score),
        get_math_risk_status(predicted_score),
    ]
    statuses = [status for status in statuses if status is not None]
    if "Nguy cơ cao" in statuses:
        return "Nguy cơ cao"
    if "Cần theo dõi" in statuses:
        return "Cần theo dõi"
    return "An toàn"


def get_saved_student_profile(student_id_value):
    normalized_id = str(student_id_value).strip()
    if not normalized_id:
        return None

    history = load_prediction_history()
    matches = history.loc[
        history["student_id"].astype("string").str.strip() == normalized_id
    ]
    if matches.empty:
        return None

    return matches.iloc[-1]


def _subject_score_as_float(subject_scores, feature_name):
    value = None
    if isinstance(subject_scores, dict):
        value = subject_scores.get(feature_name)
    elif isinstance(subject_scores, pd.DataFrame) and feature_name in subject_scores.columns:
        value = subject_scores[feature_name]
    elif isinstance(subject_scores, pd.Series) and feature_name in subject_scores.index:
        value = subject_scores.loc[feature_name]
    elif isinstance(subject_scores, pd.DataFrame) and feature_name in subject_scores.columns:
        value = subject_scores[feature_name]
    elif isinstance(subject_scores, pd.Series) and feature_name in subject_scores.index:
        value = subject_scores.loc[feature_name]

    if isinstance(value, (pd.Series, pd.DataFrame)):
        values = value.to_numpy(dtype=object).ravel()
        value = values[-1] if len(values) else None

    numeric_value = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return float(numeric_value) if pd.notna(numeric_value) else 0.0


def build_subject_recommendations(feature_names, contributions, subject_scores):
    subject_labels = {
        "CHEMISTRY": "Hóa học",
        "HISTORY": "Lịch sử",
        "LITERATURE": "Ngữ văn",
        "BIOLOGY": "Sinh học",
        "ENGLISH": "Tiếng Anh",
        "PHYSICS": "Vật lý",
    }
    recommendations = []

    for feature_name, label in subject_labels.items():
        if feature_name not in feature_names:
            continue
        index = feature_names.index(feature_name)
        contribution = float(contributions[index])
        score = _subject_score_as_float(subject_scores, feature_name)
        if contribution < -0.01:
            impact = abs(contribution)
            recommendations.append((impact, score, feature_name, label, contribution))

    if not recommendations:
        ranked_by_score = sorted(
            ((
                _subject_score_as_float(subject_scores, feature_name),
                feature_name,
                label,
            ) for feature_name, label in subject_labels.items()),
            key=lambda item: item[0],
        )
        for score, feature_name, label in ranked_by_score[:3]:
            recommendations.append((0.0, score, feature_name, label, 0.0))

    recommendations.sort(key=lambda item: (-item[0], item[1]))
    return recommendations[:3]


st.set_page_config(
    page_title="Dự đoán điểm Toán",
    page_icon=":material/rocket_launch:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

apply_app_styles()
render_app_header()

model_manifest = load_latest_model_manifest()
available_model_versions = get_available_model_versions(model_manifest)
active_manifest_version = model_manifest.get("latest_version") if model_manifest else None

if "selected_model_version" not in st.session_state:
    st.session_state.selected_model_version = active_manifest_version

selected_version = st.session_state.get("selected_model_version")
selected_version_entry = next(
    (entry for entry in available_model_versions if entry["version"] == selected_version),
    None,
)

if selected_version_entry:
    try:
        model, preprocessing = load_artifacts(
            selected_version_entry["model_path"],
            selected_version_entry["preprocessing_path"],
        )
    except (FileNotFoundError, OSError, ValueError) as error:
        st.error(str(error))
        st.stop()
else:
    try:
        model, preprocessing = load_artifacts()
    except (FileNotFoundError, OSError, ValueError) as error:
        st.error(str(error))
        st.stop()

if "profile_lookup_id" not in st.session_state:
    st.session_state.profile_lookup_id = ""
if "profile_lookup_checked_id" not in st.session_state:
    st.session_state.profile_lookup_checked_id = ""
if "profile_lookup_result" not in st.session_state:
    st.session_state.profile_lookup_result = None
if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None
form_column, info_column = st.columns([1.55, 0.85], gap="large")

with form_column:
    with st.form("student_lookup_form"):
        st.markdown('<div class="section-label">Tìm kiếm hồ sơ học sinh</div>', unsafe_allow_html=True)
        lookup_column, action_column = st.columns([2.2, 1], vertical_alignment="bottom")
        with lookup_column:
            lookup_student_id = st.text_input(
                "Mã số học sinh",
                placeholder="Ví dụ: 000123",
                key="profile_lookup_id",
            )
        with action_column:
            check_profile_clicked = st.form_submit_button(
                "Kiểm tra thông tin",
                icon=":material/search:",
                width="stretch",
            )

    if check_profile_clicked:
        normalized_lookup_id = lookup_student_id.strip()
        if not normalized_lookup_id:
            st.session_state.profile_lookup_result = None
            st.warning("Vui lòng nhập mã học sinh trước khi kiểm tra.")
        else:
            saved_profile = get_saved_student_profile(normalized_lookup_id)
            if saved_profile is None:
                st.session_state.profile_lookup_result = None
                st.info(
                    f"Không tìm thấy mã học sinh {escape(normalized_lookup_id)} trong dữ liệu. "
                    "Bạn có thể nhập hồ sơ mới bên dưới."
                )
            else:
                st.session_state.profile_lookup_result = saved_profile.to_dict()
                st.session_state.profile_lookup_checked_id = normalized_lookup_id
                st.success(
                    f"Đã tìm thấy thông tin của mã học sinh {escape(normalized_lookup_id)}. "
                    "Các trường hồ sơ đã có đã được khóa."
                )

    student_id = lookup_student_id.strip()

    saved_profile = st.session_state.profile_lookup_result
    if st.session_state.profile_lookup_checked_id != student_id:
        saved_profile = None
    profile_exists = saved_profile is not None

    with st.form("student_prediction_form"):
        st.markdown('<div class="section-label">Hồ sơ học sinh</div>', unsafe_allow_html=True)

        if profile_exists:
            st.success("Đang sử dụng hồ sơ có sẵn; có thể chỉnh điểm các môn và điểm Toán thực tế.")

        profile_age, profile_grade = st.columns(2)
        with profile_age:
            if profile_exists:
                saved_age = int(float(saved_profile["age"]))
                age = st.selectbox(
                    "Tuổi", [15, 16, 17, 18],
                    index=[15, 16, 17, 18].index(saved_age)
                    if saved_age in [15, 16, 17, 18] else 2,
                    disabled=True,
                )
            else:
                age = st.selectbox("Tuổi", [15, 16, 17, 18], index=2)
        with profile_grade:
            if profile_exists:
                saved_grade = int(float(saved_profile["grade"]))
                grade = st.selectbox(
                    "Khối lớp", [10, 11, 12],
                    index=[10, 11, 12].index(saved_grade)
                    if saved_grade in [10, 11, 12] else 2,
                    disabled=True,
                )
            else:
                grade = st.selectbox("Khối lớp", [10, 11, 12], index=1)

        profile_gender, profile_area = st.columns(2)
        with profile_gender:
            if profile_exists:
                saved_gender = str(saved_profile["gender"])
                gender_label = st.selectbox(
                    "Giới tính", ["Nữ", "Nam"],
                    index=["Nữ", "Nam"].index(saved_gender)
                    if saved_gender in ["Nữ", "Nam"] else 0,
                    disabled=True,
                )
            else:
                gender_label = st.selectbox("Giới tính", ["Nữ", "Nam"])
        with profile_area:
            area_options = ["Rural", "Mountainous", "Urban"]
            if profile_exists:
                saved_area = str(saved_profile["residential_area"])
                residential_area = st.selectbox(
                    "Khu vực", area_options,
                    format_func={"Rural": "Nông thôn", "Mountainous": "Miền núi", "Urban": "Thành thị"}.get,
                    index=(
                        ["Rural", "Mountainous", "Urban"].index(str(saved_area))
                        if str(saved_area) in ["Rural", "Mountainous", "Urban"] else 0
                    ),
                    disabled=True,
                )
            else:
                residential_area = st.selectbox(
                    "Khu vực", area_options,
                    format_func={"Rural": "Nông thôn", "Mountainous": "Miền núi", "Urban": "Thành thị"}.get,
                )

        profile_father_age, profile_mother_age = st.columns(2)
        with profile_father_age:
            if profile_exists:
                father_age = st.number_input(
                    "Tuổi bố", 20, 90,
                    int(float(saved_profile["father_age"])),
                    disabled=True,
                )
            else:
                father_age = st.number_input("Tuổi bố", min_value=20, max_value=90, value=42)
        with profile_mother_age:
            if profile_exists:
                mother_age = st.number_input(
                    "Tuổi mẹ", 20, 90,
                    int(float(saved_profile["mother_age"])),
                    disabled=True,
                )
            else:
                mother_age = st.number_input("Tuổi mẹ", min_value=20, max_value=90, value=39)

        job_options = ["Nông, lâm, ngư nghiệp", "Kinh doanh", "Lao động phổ thông", "Khác"]
        parent_a, parent_b = st.columns(2)
        with parent_a:
            if profile_exists:
                saved_father_job = str(saved_profile["father_job"])
                father_job_label = st.selectbox(
                    "Nghề nghiệp của bố", job_options,
                    index=job_options.index(saved_father_job) if saved_father_job in job_options else 3,
                    disabled=True,
                )
            else:
                father_job_label = st.selectbox("Nghề nghiệp của bố", job_options)
        with parent_b:
            if profile_exists:
                saved_mother_job = str(saved_profile["mother_job"])
                mother_job_label = st.selectbox(
                    "Nghề nghiệp của mẹ", job_options,
                    index=job_options.index(saved_mother_job) if saved_mother_job in job_options else 3,
                    disabled=True,
                )
            else:
                mother_job_label = st.selectbox("Nghề nghiệp của mẹ", job_options)

        st.markdown('<div class="section-label">Điểm các môn đã biết</div>', unsafe_allow_html=True)
        assessment_type = st.selectbox(
            "Loại điểm",
            ["15 phút", "Giữa kỳ 1", "Cuối kỳ 1", "Giữa kỳ 2", "Cuối kỳ 2"],
        )
        subject_a, subject_b, subject_c = st.columns(3)
        with subject_a:
            chemistry = st.number_input("Hóa học", 0.0, 10.0, 7.5, 0.1, format="%.1f")
            history_score = st.number_input("Lịch sử", 0.0, 10.0, 7.5, 0.1, format="%.1f")
        with subject_b:
            literature = st.number_input("Ngữ văn", 0.0, 10.0, 7.5, 0.1, format="%.1f")
            biology = st.number_input("Sinh học", 0.0, 10.0, 7.5, 0.1, format="%.1f")
        with subject_c:
            english = st.number_input("Tiếng Anh", 0.0, 10.0, 7.5, 0.1, format="%.1f")
            physics = st.number_input("Vật lý", 0.0, 10.0, 7.5, 0.1, format="%.1f")

        st.markdown('<div class="section-label">Điểm Toán thực tế (tùy chọn)</div>', unsafe_allow_html=True)
        math_actual = st.number_input(
            "Điểm Toán để đối chiếu sau dự đoán",
            min_value=0.0,
            max_value=10.0,
            value=None,
            step=0.1,
            format="%.1f",
            placeholder="Để trống nếu chưa có điểm",
        )
        st.caption("Điểm này chỉ dùng để so sánh, không phải đầu vào của mô hình.")

        submitted = st.form_submit_button("Dự đoán điểm", width="stretch")

current_prediction_signature = (
    student_id,
    assessment_type,
    age,
    grade,
    gender_label,
    residential_area,
    father_age,
    father_job_label,
    mother_age,
    mother_job_label,
    chemistry,
    history_score,
    literature,
    biology,
    english,
    physics,
    math_actual,
)
prediction_result_slot = form_column.container()

with info_column:
    st.markdown('<div class="side-title">Phiên bản mô hình hiện tại</div>', unsafe_allow_html=True)

    if available_model_versions:
        version_choices = [entry["version"] for entry in available_model_versions]
        selected_index = version_choices.index(selected_version) if selected_version in version_choices else 0

        def format_model_version(version_name):
            entry = next((item for item in available_model_versions if item["version"] == version_name), None)
            if not entry:
                return version_name
            created_at = str(entry.get("created_at", ""))
            return f"{version_name} · {created_at}" if created_at else version_name

        pending_version = st.selectbox(
            "Chọn phiên bản mô hình",
            version_choices,
            index=selected_index,
            format_func=format_model_version,
            key="pending_model_version",
        )
        choose_version_clicked = st.button(
            "Áp dụng phiên bản đã chọn",
            icon=":material/history:",
            width="stretch",
            key="choose_model_version",
        )
        if choose_version_clicked:
            st.session_state.selected_model_version = pending_version
            st.session_state.last_prediction = None
            st.rerun()

    if selected_version_entry:
        display_version = selected_version_entry["version"]
        display_created_at = selected_version_entry["created_at"]
        display_metrics = selected_version_entry["metrics"]
    elif model_manifest:
        display_version = model_manifest["latest_version"]
        display_created_at = model_manifest["latest_created_at"]
        display_metrics = model_manifest["latest_metrics"]
    else:
        display_version = None
        display_created_at = None
        display_metrics = None

    if display_version:
        st.markdown(
            f'<div class="model-meta"><strong>Phiên bản:</strong> '
            f'<code>{escape(str(display_version))}</code></div>',
            unsafe_allow_html=True,
        )
        if display_created_at:
            st.markdown(
                f'<div class="model-meta">Cập nhật: '
                f'{escape(str(display_created_at))}</div>',
                unsafe_allow_html=True,
            )
        if display_metrics:
            st.metric("MAE", f"{display_metrics['MAE']:.4f} điểm")
            st.metric("RMSE", f"{display_metrics['RMSE']:.4f} điểm")
            st.metric("R²", f"{display_metrics['R2']:.4f}")
            st.caption(
                f"Huấn luyện: {display_metrics['train_rows']} dòng · "
                f"Kiểm thử: {display_metrics['test_rows']} dòng · "
                f"Tổng: {display_metrics['total_rows']} dòng"
            )
    else:
        st.markdown('<div class="small-note">Đánh giá trên tập test giữ riêng sau khi huấn luyện.</div>', unsafe_allow_html=True)
        st.metric("MAE", "0.4503 điểm")
        st.metric("RMSE", "0.5742 điểm")
        st.metric("R²", "0.7175")

    st.divider()
    st.markdown('<div class="side-title">Cập nhật mô hình</div>', unsafe_allow_html=True)
    st.caption("Ghép clean_data.csv với các dòng có điểm Toán thực tế trong prediction_history.csv.")

    retrain_clicked = st.button(
        "Huấn luyện lại Random Forest",
        icon=":material/model_training:",
        width="stretch",
        key="retrain_random_forest",
    )

    if retrain_clicked:
        try:
            with st.spinner("Đang kiểm tra dữ liệu mới..."):
                retrain_report = retrain_random_forest()

            if retrain_report.get("trained") is False:
                st.info(retrain_report["message"])
            else:
                load_artifacts.clear()
                st.cache_resource.clear()
                metrics = retrain_report["metrics"]
                st.session_state.selected_model_version = retrain_report["version"]
                st.session_state.last_prediction = None
                st.success(f"Đã train xong mô hình. Phiên bản mới: {retrain_report['version']}")
                st.metric("MAE mới", f"{metrics['MAE']:.4f} điểm")
                st.metric("RMSE mới", f"{metrics['RMSE']:.4f} điểm")
                st.metric("R² mới", f"{metrics['R2']:.4f}")
                st.caption(
                    f"Tập huấn luyện: {metrics['train_rows']} dòng; tập kiểm thử: {metrics['test_rows']} dòng; "
                    f"đã thêm: {metrics['history_rows_added']} dòng lịch sử."
                )
                st.rerun()
        except (FileNotFoundError, PermissionError, ValueError, KeyError) as error:
            st.error(f"Không thể huấn luyện lại: {error}")

    st.markdown(
        '<div class="small-note">Kết quả là ước tính từ dữ liệu hiện có, không thay thế điểm số thực tế. Sai số trên dữ liệu mới có thể khác.</div>',
        unsafe_allow_html=True,
    )

st.divider()
st.markdown('<div class="section-label">Nhật ký lịch sử dự báo</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="history-caption">Mỗi lần dự đoán được lưu vào prediction_history.csv. Chọn một phiên bên dưới để sửa điểm hoặc xóa; khi lưu điểm sửa, dự đoán và các chỉ số liên quan được tính lại.</div>',
    unsafe_allow_html=True,
)

history = load_prediction_history()
selected_student_id = student_id.strip()
show_all_history = st.session_state.get("show_all_prediction_history", False)
history_button_label = (
    "Chỉ xem mã học sinh hiện tại"
    if show_all_history
    else "Xem lịch sử toàn bộ học sinh"
)
if st.button(
    history_button_label,
    icon=":material/group_search:" if not show_all_history else ":material/person_search:",
    key="toggle_all_prediction_history",
):
    st.session_state.show_all_prediction_history = not show_all_history
    st.rerun()

if not selected_student_id and not show_all_history:
    st.info("Nhập mã học sinh trong phần Hồ sơ học sinh để xem nhật ký lịch sử dự báo.")
else:
    if not show_all_history:
        history = history.loc[
            history["student_id"].astype("string").str.strip() == selected_student_id
        ].reset_index(drop=True)

    if history.empty:
        if show_all_history:
            st.info("Chưa có phiên dự báo nào trong prediction_history.csv.")
        else:
            st.info(f"Chưa có phiên dự báo nào cho mã học sinh {escape(selected_student_id)}.")
    else:
        if show_all_history:
            st.caption(f"Đang hiển thị {len(history)} phiên dự báo của toàn bộ học sinh.")
        else:
            st.caption(f"Đang hiển thị lịch sử của mã học sinh {escape(selected_student_id)}.")

        history = history.sort_values("timestamp", ascending=False, na_position="last").reset_index(drop=True)
        summary_columns = [
            "timestamp",
            "student_id",
            "grade",
            "assessment_type",
            "CHEMISTRY",
            "HISTORY",
            "LITERATURE",
            "BIOLOGY",
            "ENGLISH",
            "PHYSICS",
            "math_actual",
            "predicted_math",
            "relative_accuracy_percent",
            "risk_status",
        ]
        summary_labels = {
            "timestamp": "Thời gian",
            "student_id": "Mã học sinh",
            "grade": "Khối lớp",
            "assessment_type": "Loại điểm",
            "CHEMISTRY": "Hóa học",
            "HISTORY": "Lịch sử",
            "LITERATURE": "Ngữ văn",
            "BIOLOGY": "Sinh học",
            "ENGLISH": "Tiếng Anh",
            "PHYSICS": "Vật lý",
            "math_actual": "Toán thực tế",
            "predicted_math": "Toán dự đoán",
            "relative_accuracy_percent": "Độ chính xác tương đối (%)",
            "risk_status": "Trạng thái",
        }
        history_summary = history[summary_columns].rename(columns=summary_labels).copy()
        history_summary["Thời gian"] = history["timestamp"].apply(format_history_timestamp)
        history_summary["Khuyến nghị"] = history.apply(build_history_recommendation, axis=1)
        st.dataframe(
            history_summary,
            column_config={
                "Độ chính xác tương đối (%)": st.column_config.NumberColumn(format="%.2f")
            },
            hide_index=True,
            height=260,
        )

        session_ids = history["prediction_id"].astype(str).tolist()
        selected_id = st.selectbox(
            "Chọn phiên để xem, sửa điểm hoặc xóa",
            session_ids,
            format_func=lambda session_id: history_option_label(history, session_id),
        )
        selected_mask = history["prediction_id"].astype(str) == selected_id
        selected_row = history.loc[selected_mask].iloc[0]
        with st.expander("Xem đầy đủ dữ liệu của phiên", expanded=False):
            details = selected_row.rename(index=HISTORY_LABELS).rename_axis("Trường").reset_index(name="Giá trị")
            details["Giá trị"] = details["Giá trị"].astype("string")
            st.dataframe(details, hide_index=True, width="stretch", height=420)

        st.markdown("**Chỉnh sửa phiên đã chọn**")
        with st.form(f"edit_history_form_{selected_id}"):
            edit_profile_1, edit_profile_2, edit_profile_3 = st.columns(3)
            with edit_profile_1:
                edited_student_id = st.text_input(
                    "Mã số học sinh",
                    value="" if pd.isna(selected_row["student_id"]) else str(selected_row["student_id"]),
                    key=f"edit_student_id_{selected_id}",
                )
                edited_age = st.selectbox(
                    "Tuổi", [15, 16, 17, 18],
                    index=[15, 16, 17, 18].index(int(float(selected_row["age"])))
                    if int(float(selected_row["age"])) in [15, 16, 17, 18] else 2,
                    key=f"edit_age_{selected_id}",
                )
            with edit_profile_2:
                edited_grade = st.selectbox(
                    "Khối lớp", [10, 11, 12],
                    index=[10, 11, 12].index(int(float(selected_row["grade"])))
                    if int(float(selected_row["grade"])) in [10, 11, 12] else 2,
                    key=f"edit_grade_{selected_id}",
                )
                edited_assessment = st.selectbox(
                    "Loại điểm",
                    ["15 phút", "Giữa kỳ 1", "Cuối kỳ 1", "Giữa kỳ 2", "Cuối kỳ 2"],
                    index=["15 phút", "Giữa kỳ 1", "Cuối kỳ 1", "Giữa kỳ 2", "Cuối kỳ 2"].index(str(selected_row["assessment_type"]))
                    if str(selected_row["assessment_type"]) in ["15 phút", "Giữa kỳ 1", "Cuối kỳ 1", "Giữa kỳ 2", "Cuối kỳ 2"] else 0,
                    key=f"edit_assessment_{selected_id}",
                )
            with edit_profile_3:
                edited_gender = st.selectbox(
                    "Giới tính", ["Nữ", "Nam"],
                    index=["Nữ", "Nam"].index(str(selected_row["gender"]))
                    if str(selected_row["gender"]) in ["Nữ", "Nam"] else 0,
                    key=f"edit_gender_{selected_id}",
                )
                edited_area = st.selectbox(
                    "Khu vực", ["Rural", "Mountainous", "Urban"],
                    format_func={"Rural": "Nông thôn", "Mountainous": "Miền núi", "Urban": "Thành thị"}.get,
                    index=(
                        ["Rural", "Mountainous", "Urban"].index(str(selected_row["residential_area"]))
                        if str(selected_row["residential_area"]) in ["Rural", "Mountainous", "Urban"] else 0
                    ),
                    key=f"edit_area_{selected_id}",
                )
            edit_parent_1, edit_parent_2 = st.columns(2)
            job_options = ["Nông, lâm, ngư nghiệp", "Kinh doanh", "Lao động phổ thông", "Khác"]
            with edit_parent_1:
                edited_father_age = st.number_input(
                    "Tuổi bố", 20, 90, int(float(selected_row["father_age"])), 1,
                    key=f"edit_father_age_{selected_id}",
                )
                father_job_value = str(selected_row["father_job"])
                edited_father_job = st.selectbox(
                    "Nghề bố", job_options,
                    index=job_options.index(father_job_value) if father_job_value in job_options else 3,
                    key=f"edit_father_job_{selected_id}",
                )
            with edit_parent_2:
                edited_mother_age = st.number_input(
                    "Tuổi mẹ", 20, 90, int(float(selected_row["mother_age"])), 1,
                    key=f"edit_mother_age_{selected_id}",
                )
                mother_job_value = str(selected_row["mother_job"])
                edited_mother_job = st.selectbox(
                    "Nghề mẹ", job_options,
                    index=job_options.index(mother_job_value) if mother_job_value in job_options else 3,
                    key=f"edit_mother_job_{selected_id}",
                )

            edit_a, edit_b, edit_c = st.columns(3)
            with edit_a:
                edited_chemistry = st.number_input("Hóa học", 0.0, 10.0, float(selected_row["CHEMISTRY"]), 0.1, format="%.1f", key=f"edit_chemistry_{selected_id}")
                edited_history_score = st.number_input("Lịch sử", 0.0, 10.0, float(selected_row["HISTORY"]), 0.1, format="%.1f", key=f"edit_history_score_{selected_id}")
            with edit_b:
                edited_literature = st.number_input("Ngữ văn", 0.0, 10.0, float(selected_row["LITERATURE"]), 0.1, format="%.1f", key=f"edit_literature_{selected_id}")
                edited_biology = st.number_input("Sinh học", 0.0, 10.0, float(selected_row["BIOLOGY"]), 0.1, format="%.1f", key=f"edit_biology_{selected_id}")
            with edit_c:
                edited_english = st.number_input("Tiếng Anh", 0.0, 10.0, float(selected_row["ENGLISH"]), 0.1, format="%.1f", key=f"edit_english_{selected_id}")
                edited_physics = st.number_input("Vật lý", 0.0, 10.0, float(selected_row["PHYSICS"]), 0.1, format="%.1f", key=f"edit_physics_{selected_id}")

            existing_actual = pd.to_numeric(pd.Series([selected_row["math_actual"]]), errors="coerce").iloc[0]
            edited_actual = st.number_input(
                "Điểm Toán thực tế",
                min_value=0.0,
                max_value=10.0,
                value=float(existing_actual) if pd.notna(existing_actual) else None,
                step=0.1,
                format="%.1f",
                key=f"edit_math_actual_{selected_id}",
            )
            update_clicked = st.form_submit_button("Lưu phiên đã chỉnh sửa", type="primary")

        def delete_selected_history(id_to_delete):
            remaining_history = load_prediction_history()
            remaining_history = remaining_history.loc[
                remaining_history["prediction_id"].astype(str) != str(id_to_delete)
            ].reset_index(drop=True)
            save_prediction_history(remaining_history)

        delete_confirmed = st.checkbox("Tôi xác nhận xóa phiên đã chọn", key=f"confirm_delete_{selected_id}")
        st.button(
            "Xóa phiên đã chọn",
            disabled=not delete_confirmed,
            key=f"delete_history_{selected_id}",
            on_click=delete_selected_history,
            args=(selected_id,),
        )

        if update_clicked:
            edit_validation_errors = []
            if not edited_student_id.strip():
                edit_validation_errors.append("Mã học sinh không được để trống.")
            if edited_father_age - edited_age < 18:
                edit_validation_errors.append("Tuổi bố trừ tuổi học sinh phải lớn hơn 18.")
            if edited_mother_age - edited_age < 18:
                edit_validation_errors.append("Tuổi mẹ trừ tuổi học sinh phải lớn hơn 18.")

            if edit_validation_errors:
                for edit_validation_error in edit_validation_errors:
                    st.error(edit_validation_error)
            else:
                history.loc[selected_mask, [
                    "student_id", "assessment_type", "age", "grade", "gender", "residential_area",
                    "father_age", "father_job", "mother_age", "mother_job", "CHEMISTRY", "HISTORY",
                    "LITERATURE", "BIOLOGY", "ENGLISH", "PHYSICS", "math_actual",
                ]] = [
                    edited_student_id.strip(), edited_assessment, edited_age, edited_grade, edited_gender,
                    edited_area, edited_father_age, edited_father_job, edited_mother_age, edited_mother_job,
                    edited_chemistry, edited_history_score, edited_literature, edited_biology,
                    edited_english, edited_physics, edited_actual,
                ]
                try:
                    history = recalculate_history(history, model, preprocessing, session_id=selected_id)
                    save_prediction_history(history)
                    st.success("Đã cập nhật phiên và tính lại kết quả dự báo.")
                    st.rerun()
                except (TypeError, ValueError, KeyError) as error:
                    st.error(f"Không thể cập nhật lịch sử: {error}")

if submitted:
    validation_errors = []
    normalized_student_id = student_id.strip()
    if not normalized_student_id:
        validation_errors.append("Mã học sinh không được để trống.")
    if father_age - age < 18:
        validation_errors.append("Tuổi bố trừ tuổi học sinh phải lớn hơn 18.")
    if mother_age - age < 18:
        validation_errors.append("Tuổi mẹ trừ tuổi học sinh phải lớn hơn 18.")

    if validation_errors:
        for validation_error in validation_errors:
            st.error(validation_error)
        st.stop()

    job_values = {
        "Nông, lâm, ngư nghiệp": "Farmer",
        "Kinh doanh": "Business",
        "Lao động phổ thông": "Worker",
        "Khác": "Others",
    }
    values = {
        "AGE": age,
        "GRADE": grade,
        "GENDER": "M" if gender_label == "Nam" else "F",
        "RESIDENTIAL_AREA": residential_area,
        "FATHER_AGE": father_age,
        "FATHER_JOB": job_values[father_job_label],
        "MOTHER_AGE": mother_age,
        "MOTHER_JOB": job_values[mother_job_label],
        "CHEMISTRY": chemistry,
        "HISTORY": history_score,
        "LITERATURE": literature,
        "BIOLOGY": biology,
        "ENGLISH": english,
        "PHYSICS": physics,
    }
    features = build_feature_row(values, preprocessing)
    prediction = round(float(model.predict(features)[0]), 2)

    if math_actual is not None and math_actual > 0:
        absolute_error = abs(prediction - math_actual)
        relative_accuracy = max(0.0, min(100.0, 100 * (1 - absolute_error / math_actual)))
    else:
        absolute_error = pd.NA
        relative_accuracy = pd.NA

    risk_label = get_combined_math_risk(math_actual, prediction)

    history_record = {
        "prediction_id": str(uuid4()),
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "student_id": normalized_student_id,
        "assessment_type": assessment_type,
        "age": age,
        "grade": grade,
        "gender": gender_label,
        "residential_area": residential_area,
        "father_age": father_age,
        "father_job": father_job_label,
        "mother_age": mother_age,
        "mother_job": mother_job_label,
        "CHEMISTRY": chemistry,
        "HISTORY": history_score,
        "LITERATURE": literature,
        "BIOLOGY": biology,
        "ENGLISH": english,
        "PHYSICS": physics,
        "math_actual": math_actual,
        "predicted_math": prediction,
        "risk_status": risk_label,
        "absolute_error": absolute_error,
        "relative_accuracy_percent": relative_accuracy,
    }

    prediction_history = load_prediction_history()
    prediction_history = pd.concat([prediction_history, pd.DataFrame([history_record])], ignore_index=True)
    save_prediction_history(prediction_history)

    st.session_state.last_prediction = {
        "signature": current_prediction_signature,
        "student_id": normalized_student_id,
        "assessment_type": assessment_type,
        "prediction": prediction,
        "risk_label": risk_label,
        "math_actual": math_actual,
        "absolute_error": absolute_error,
        "relative_accuracy": relative_accuracy,
        "features": features,
    }
    st.rerun()

last_prediction = st.session_state.last_prediction
if last_prediction and last_prediction["signature"] == current_prediction_signature:
    prediction = last_prediction["prediction"]
    risk_label = last_prediction["risk_label"]
    math_actual = last_prediction["math_actual"]
    absolute_error = last_prediction["absolute_error"]
    relative_accuracy = last_prediction["relative_accuracy"]
    normalized_student_id = last_prediction["student_id"]
    assessment_type = last_prediction["assessment_type"]
    features = last_prediction["features"]

    risk_class = "risk-safe" if risk_label == "An toàn" else ("risk-watch" if risk_label == "Cần theo dõi" else "risk-high")
    comparison_html = ""
    if math_actual is not None:
        if math_actual > 0:
            comparison_html = (
                f'<div class="result-note">Điểm Toán thực tế: {math_actual:.1f}</div>'
                f'<div class="result-note">Sai số tuyệt đối: {float(absolute_error):.2f} điểm</div>'
                f'<div class="result-note">Độ chính xác tương đối: {relative_accuracy:.2f}%</div>'
            )
        else:
            comparison_html = '<div class="result-note">Điểm Toán thực tế bằng 0; độ chính xác tương đối không xác định.</div>'

    with prediction_result_slot:
        st.markdown(
            f'<div class="result"><div class="result-label">Điểm Toán dự đoán</div>'
            f'<div class="result-score">{prediction:.2f}<span style="font-size:1.2rem"> / 10</span></div>'
            f'<div class="risk-badge {risk_class}">Trạng thái: {risk_label}</div>'
            f'<div class="result-note">Mã học sinh: {escape(normalized_student_id)} · Loại điểm: {escape(assessment_type)}</div>'
            '<div class="result-note">Ước tính bằng mô hình Random Forest đã huấn luyện.</div>'
            f'{comparison_html}</div>',
            unsafe_allow_html=True,
        )

        try:
            explainer = load_shap_explainer(model)
            base_value, narratives, shap_features, global_features, shap_error, feature_names, contributions = build_prediction_explanation(
                model, features, preprocessing, explainer
            )
        except Exception as error:
            base_value = prediction
            narratives = ["Không thể tạo giải thích SHAP cho kết quả dự đoán."]
            shap_features = pd.DataFrame()
            shap_error = str(error)
            feature_names = preprocessing["feature_columns"]
            contributions = [0.0] * len(feature_names)

        with st.expander("Giải thích kết quả bằng SHAP (XAI)", expanded=True):
            st.markdown(f'<div class="shap-content"><strong>Mức dự báo nền của mô hình:</strong> {base_value:.2f} điểm</div>', unsafe_allow_html=True)
            st.markdown('<div class="shap-content"><strong>Đóng góp cho học sinh này</strong></div>', unsafe_allow_html=True)
            for narrative in narratives:
                st.markdown(f"- {narrative}")
            if not shap_features.empty:
                st.dataframe(shap_features, hide_index=True, width="stretch", height=220)
            if shap_error:
                st.warning(f"Không thể tạo giải thích SHAP: {shap_error}")

BATCH_REQUIRED_COLUMNS = [
    "STUDENT_ID", "AGE", "GRADE", "GENDER", "RESIDENTIAL_AREA",
    "FATHER_AGE", "FATHER_JOB", "MOTHER_AGE", "MOTHER_JOB",
    "CHEMISTRY", "HISTORY", "LITERATURE", "BIOLOGY", "ENGLISH", "PHYSICS",
]

BATCH_COLUMN_ALIASES = {
    "STUDENT": "STUDENT_ID",
    "Mã học sinh": "STUDENT_ID",
    "Tuổi": "AGE",
    "Khối lớp": "GRADE",
    "Giới tính": "GENDER",
    "Khu vực": "RESIDENTIAL_AREA",
    "Tuổi bố": "FATHER_AGE",
    "Nghề bố": "FATHER_JOB",
    "Tuổi mẹ": "MOTHER_AGE",
    "Nghề mẹ": "MOTHER_JOB",
    "Hóa học": "CHEMISTRY",
    "Lịch sử": "HISTORY",
    "Ngữ văn": "LITERATURE",
    "Sinh học": "BIOLOGY",
    "Tiếng Anh": "ENGLISH",
    "Vật lý": "PHYSICS",
    "Toán thực tế": "MATH",
    "Điểm Toán thực tế": "MATH",
}


def normalize_batch_columns(dataframe):
    normalized = dataframe.copy()
    rename_map = {}
    for column in normalized.columns:
        column_text = str(column).strip()
        normalized_name = BATCH_COLUMN_ALIASES.get(column_text, column_text.upper().replace(" ", "_"))
        rename_map[column] = normalized_name
    return normalized.rename(columns=rename_map).reset_index(drop=True)


def normalize_batch_job(job_value):
    text = str(job_value).strip().lower()
    if not text or text in {"nan", "none", "null"}:
        return "Others"
    if any(token in text for token in ["farmer", "nông", "lâm", "ngư", "fish", "livestock"]):
        return "Farmer"
    if any(token in text for token in ["business", "kinh doanh", "small", "shop", "sale"]):
        return "Business"
    if any(token in text for token in ["worker", "labor", "công nhân", "thợ", "driver", "lái xe"]):
        return "Worker"
    return "Others"


def normalize_batch_gender(gender_value):
    text = str(gender_value).strip().lower()
    if text in {"nam", "m", "male", "1"}:
        return "M"
    if text in {"nữ", "nu", "f", "female", "0"}:
        return "F"
    return ""


def normalize_batch_area(area_value):
    area = str(area_value).strip()
    return {"Nông thôn": "Rural", "Miền núi": "Mountainous", "Thành thị": "Urban"}.get(area, area)


def format_batch_student_id(student_id):
    if pd.isna(student_id):
        return ""
    if isinstance(student_id, float) and student_id.is_integer():
        return str(int(student_id))
    return str(student_id).strip()


def predict_batch_dataframe(dataframe, model, preprocessing, assessment_type):
    batch = normalize_batch_columns(dataframe)
    missing_columns = [column for column in BATCH_REQUIRED_COLUMNS if column not in batch.columns]
    if missing_columns:
        return None, None, "Thiếu cột bắt buộc: " + ", ".join(missing_columns)

    batch["STUDENT_ID"] = batch["STUDENT_ID"].apply(format_batch_student_id)
    numeric_columns = [
        "AGE", "GRADE", "FATHER_AGE", "MOTHER_AGE", "CHEMISTRY", "HISTORY",
        "LITERATURE", "BIOLOGY", "ENGLISH", "PHYSICS",
    ]
    for column in numeric_columns:
        batch[column] = pd.to_numeric(batch[column], errors="coerce")
    batch["MATH"] = pd.to_numeric(batch["MATH"], errors="coerce") if "MATH" in batch.columns else pd.NA

    result = batch.copy()
    result["predicted_math"] = pd.NA
    result["risk_status"] = pd.NA
    result["absolute_error"] = pd.NA
    result["relative_accuracy_percent"] = pd.NA
    result["batch_error"] = ""
    result["assessment_type"] = assessment_type

    history_records = []
    now = datetime.now().astimezone().isoformat(timespec="seconds")

    for index, row in batch.iterrows():
        row_errors = []
        if not row["STUDENT_ID"]:
            row_errors.append("Thiếu mã học sinh")

        for column in numeric_columns:
            if pd.isna(row[column]):
                row_errors.append(f"Thiếu hoặc sai {column}")

        gender = normalize_batch_gender(row["GENDER"])
        if not gender:
            row_errors.append("Giới tính không hợp lệ")

        area = normalize_batch_area(row["RESIDENTIAL_AREA"])
        if area not in {"Rural", "Mountainous", "Urban"}:
            row_errors.append("Khu vực không hợp lệ")

        for column in ["AGE", "GRADE", "FATHER_AGE", "MOTHER_AGE"]:
            if pd.notna(row[column]) and row[column] < 0:
                row_errors.append(f"{column} âm")
        for column in ["CHEMISTRY", "HISTORY", "LITERATURE", "BIOLOGY", "ENGLISH", "PHYSICS"]:
            if pd.notna(row[column]) and not (0 <= float(row[column]) <= 10):
                row_errors.append(f"{column} ngoài khoảng 0-10")

        if row_errors:
            result.at[index, "batch_error"] = "; ".join(row_errors)
            continue

        try:
            values = {
                "AGE": float(row["AGE"]),
                "GRADE": int(float(row["GRADE"])),
                "GENDER": gender,
                "RESIDENTIAL_AREA": area,
                "FATHER_AGE": float(row["FATHER_AGE"]),
                "FATHER_JOB": normalize_batch_job(row["FATHER_JOB"]),
                "MOTHER_AGE": float(row["MOTHER_AGE"]),
                "MOTHER_JOB": normalize_batch_job(row["MOTHER_JOB"]),
                "CHEMISTRY": float(row["CHEMISTRY"]),
                "HISTORY": float(row["HISTORY"]),
                "LITERATURE": float(row["LITERATURE"]),
                "BIOLOGY": float(row["BIOLOGY"]),
                "ENGLISH": float(row["ENGLISH"]),
                "PHYSICS": float(row["PHYSICS"]),
            }
            features = build_feature_row(values, preprocessing)
            prediction = round(float(model.predict(features)[0]), 2)
            actual = pd.to_numeric(pd.Series([row["MATH"]]), errors="coerce").iloc[0]

            if pd.notna(actual) and float(actual) > 0:
                absolute_error = abs(prediction - float(actual))
                relative_accuracy = max(0.0, min(100.0, 100 * (1 - absolute_error / float(actual))))
            else:
                absolute_error = pd.NA
                relative_accuracy = pd.NA

            risk_status = get_combined_math_risk(actual, prediction)
            result.at[index, "predicted_math"] = prediction
            result.at[index, "risk_status"] = risk_status
            result.at[index, "absolute_error"] = absolute_error
            result.at[index, "relative_accuracy_percent"] = relative_accuracy

            history_records.append({
                "prediction_id": str(uuid4()),
                "timestamp": now,
                "student_id": row["STUDENT_ID"],
                "assessment_type": assessment_type,
                "age": row["AGE"],
                "grade": row["GRADE"],
                "gender": "Nam" if gender == "M" else "Nữ",
                "residential_area": area,
                "father_age": row["FATHER_AGE"],
                "father_job": str(row["FATHER_JOB"]).strip(),
                "mother_age": row["MOTHER_AGE"],
                "mother_job": str(row["MOTHER_JOB"]).strip(),
                "CHEMISTRY": row["CHEMISTRY"],
                "HISTORY": row["HISTORY"],
                "LITERATURE": row["LITERATURE"],
                "BIOLOGY": row["BIOLOGY"],
                "ENGLISH": row["ENGLISH"],
                "PHYSICS": row["PHYSICS"],
                "math_actual": actual,
                "predicted_math": prediction,
                "risk_status": risk_status,
                "absolute_error": absolute_error,
                "relative_accuracy_percent": relative_accuracy,
            })
        except (TypeError, ValueError, KeyError) as error:
            result.at[index, "batch_error"] = f"Không thể dự đoán: {error}"

    return batch, result, pd.DataFrame(history_records)


st.divider()
st.markdown('<div class="section-label">Dự đoán hàng loạt từ Excel</div>', unsafe_allow_html=True)
st.caption("Tải file Excel có các cột cấu trúc như ảnh mẫu: thông tin học sinh, điểm 6 môn và có thể có cột MATH là điểm Toán thực tế.")

template_batch = pd.DataFrame([{
    "STUDENT_ID": "99000020",
    "AGE": 15,
    "GRADE": 10,
    "GENDER": "M",
    "RESIDENTIAL_AREA": "Urban",
    "FATHER_AGE": 58,
    "FATHER_JOB": "Small Business",
    "MOTHER_AGE": 55,
    "MOTHER_JOB": "Farmer",
    "CHEMISTRY": 7.4,
    "HISTORY": 8.9,
    "LITERATURE": 8.0,
    "BIOLOGY": 8.6,
    "ENGLISH": 8.4,
    "PHYSICS": 8.2,
    "MATH": 7.9,
}])
template_buffer = io.BytesIO()
with pd.ExcelWriter(template_buffer, engine="openpyxl") as template_writer:
    template_batch.to_excel(template_writer, index=False, sheet_name="DuLieuHocSinh")

st.download_button(
    "Tải file Excel mẫu",
    data=template_buffer.getvalue(),
    file_name="mau_du_doan_hang_loat.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    icon=":material/download:",
    width="stretch",
)

uploaded_excel = st.file_uploader(
    "Chọn file Excel (.xlsx)",
    type=["xlsx"],
    key="batch_excel_uploader",
)

if uploaded_excel is not None:
    try:
        excel_dataframe = pd.read_excel(uploaded_excel)
        st.caption(f"Đã đọc {len(excel_dataframe)} dòng từ file Excel.")
        st.dataframe(excel_dataframe, hide_index=True, width="stretch", height=300, alt="Dữ liệu học sinh đọc từ file Excel")

        batch_assessment_type = st.selectbox(
            "Loại điểm cần dự báo cho toàn bộ file",
            ["15 phút", "Giữa kỳ 1", "Cuối kỳ 1", "Giữa kỳ 2", "Cuối kỳ 2"],
            key="batch_assessment_type",
        )

        run_batch_clicked = st.button(
            "Dự đoán toàn bộ dữ liệu",
            icon=":material/playlist_add_check:",
            width="stretch",
            key="run_batch_prediction",
        )

        if run_batch_clicked:
            with st.spinner("Đang dự đoán hàng loạt..."):
                normalized_batch, batch_result, batch_history = predict_batch_dataframe(
                    excel_dataframe, model, preprocessing, batch_assessment_type
                )

            if normalized_batch is None:
                st.error(batch_history if isinstance(batch_history, str) else "File Excel không hợp lệ.")
            else:
                valid_count = int(batch_result["predicted_math"].notna().sum())
                error_count = int((batch_result["batch_error"] != "").sum())
                if valid_count:
                    existing_history = load_prediction_history()
                    combined_history = pd.concat([existing_history, batch_history], ignore_index=True)
                    save_prediction_history(combined_history)
                    st.success(f"Đã dự đoán và lưu {valid_count} dòng hợp lệ vào lịch sử.")
                if error_count:
                    st.warning(f"Có {error_count} dòng không hợp lệ hoặc không thể dự đoán.")

                st.dataframe(
                    batch_result,
                    hide_index=True,
                    width="stretch",
                    height=360,
                    alt="Kết quả dự đoán hàng loạt cho dữ liệu Excel",
                )

                result_buffer = io.BytesIO()
                with pd.ExcelWriter(result_buffer, engine="openpyxl") as result_writer:
                    batch_result.to_excel(result_writer, index=False, sheet_name="KetQuaDuDoan")

                st.download_button(
                    "Tải kết quả dự đoán Excel",
                    data=result_buffer.getvalue(),
                    file_name="ket_qua_du_doan_hang_loat.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    icon=":material/table_view:",
                    width="stretch",
                )
    except Exception as error:
        st.error(f"Không thể đọc file Excel: {error}")