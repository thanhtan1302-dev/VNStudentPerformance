import json
import os
from pathlib import Path
from uuid import uuid4

import pandas as pd
import psycopg
from psycopg.types.json import Jsonb


TABLE_NAME = "public.prediction_history"


def _read_csv(path):
    read_options = {
        "dtype": {"prediction_id": "string", "student_id": "string"},
        "sep": None,
        "engine": "python",
    }
    try:
        return pd.read_csv(path, encoding="utf-8-sig", **read_options)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="cp1258", **read_options)


def _ensure_table(connection):
    connection.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
            prediction_id TEXT PRIMARY KEY,
            payload JSONB NOT NULL,
            position INTEGER NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
        """
    )


def _save_dataframe(connection, history):
    records = json.loads(history.to_json(orient="records", force_ascii=False))
    for position, record in enumerate(records):
        raw_prediction_id = record.get("prediction_id")
        prediction_id = str(raw_prediction_id).strip() if raw_prediction_id is not None else ""
        if not prediction_id:
            prediction_id = str(uuid4())
            record["prediction_id"] = prediction_id
        connection.execute(
            f"""
            INSERT INTO {TABLE_NAME} (prediction_id, payload, position)
            VALUES (%s, %s, %s)
            ON CONFLICT (prediction_id) DO UPDATE
            SET payload = EXCLUDED.payload, position = EXCLUDED.position
            """,
            (prediction_id, Jsonb(record), position),
        )

    prediction_ids = [
        str(record["prediction_id"])
        for record in records
    ]
    if prediction_ids:
        connection.execute(
            f"DELETE FROM {TABLE_NAME} WHERE NOT (prediction_id = ANY(%s))",
            (prediction_ids,),
        )
    else:
        connection.execute(f"DELETE FROM {TABLE_NAME}")


def _write_csv(history, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
    try:
        history.to_csv(temporary_path, index=False, encoding="utf-8-sig")
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def load_history_from_database(csv_path):
    database_url = os.environ.get("DATABASE_URL", "").strip()
    if not database_url:
        return None

    with psycopg.connect(database_url, connect_timeout=10) as connection:
        _ensure_table(connection)
        rows = connection.execute(
            f"SELECT payload FROM {TABLE_NAME} ORDER BY position, created_at"
        ).fetchall()

        if not rows and Path(csv_path).exists():
            legacy_history = _read_csv(csv_path)
            if not legacy_history.empty:
                _save_dataframe(connection, legacy_history)
                rows = connection.execute(
                    f"SELECT payload FROM {TABLE_NAME} ORDER BY position, created_at"
                ).fetchall()

    history = pd.DataFrame([row[0] for row in rows]) if rows else pd.DataFrame()
    if not history.empty:
        _write_csv(history, csv_path)
    return history


def save_history_to_database(history):
    database_url = os.environ.get("DATABASE_URL", "").strip()
    if not database_url:
        return

    with psycopg.connect(database_url, connect_timeout=10) as connection:
        _ensure_table(connection)
        _save_dataframe(connection, history)
