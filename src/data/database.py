import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pandas as pd

def _get_db_path() -> Path:
    return Path(os.getenv("DB_PATH", "data/app.db"))


def get_connection() -> sqlite3.Connection:
    db_path = _get_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 10000")
    return conn


def init_db() -> None:
    with closing(get_connection()) as conn:
        conn.execute(
            """
                CREATE TABLE IF NOT EXISTS predictions_log(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    input_data TEXT NOT NULL,
                    prediction REAL NOT NULL,
                    model_version TEXT DEFAULT 'v1',
                    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """
        )
        conn.execute(
            """
                CREATE TABLE IF NOT EXISTS feedback(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prediction_id INTEGER NOT NULL,
                    actual_value REAL NOT NULL,
                    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (prediction_id) REFERENCES predictions_log(id)
                )
            """
        )
        conn.commit()


def load_csv_to_db(
        csv_path: str = "data/Telco_Customer_Churn.csv",
        if_exists: str = 'replace'
) -> None:
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip().str.replace(r"\s+", " ", regex=True)
    with closing(get_connection()) as conn:
        df.to_sql('Telco_Customer_Churn', conn, if_exists=if_exists, index=False)
        conn.commit()


def table_exists(name: str = "Telco_Customer_Churn") -> bool:
    with closing(get_connection()) as conn:
        row = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
            (name,)
        ).fetchone()
        return row is not None


def get_training_data() -> list[dict]:
    with closing(get_connection()) as conn:
        rows = conn.execute("""
            SELECT * 
            FROM Telco_Customer_Churn
            WHERE Churn IS NOT NULL  
         """).fetchall()
        return [dict(row) for row in rows]


def get_churn_stats() -> dict:
    with closing(get_connection()) as conn:
        row = conn.execute("""
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) AS churned,
                ROUND(
                    100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*),
                    2
                ) AS churn_rate_pct,
                ROUND(AVG(MonthlyCharges), 2) AS avg_monthly_charges,
                ROUND(AVG(tenure), 2) AS avg_tenure
                FROM Telco_Customer_Churn
            """).fetchone()
        return dict(row)

            
def get_churn_by_contract() -> list[dict]:
    with closing(get_connection()) as conn:
        rows = conn.execute("""
            SELECT
                Contract,
                COUNT(*) AS total,
                SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) AS churned,
                ROUND(
                    100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*),
                    2
                ) AS churn_rate_pct
            FROM Telco_Customer_Churn
            GROUP BY Contract
            ORDER BY churn_rate_pct DESC
        """).fetchall()
    return [dict(row) for row in rows]


def log_prediction(
    input_data: dict[str, Any],
    prediction: float,
    model_version: str = "v1",
) -> int:
    with closing(get_connection()) as conn:
        cur = conn.execute("""
            INSERT INTO predictions_log(input_data, prediction, model_version)
            VALUES (?, ?, ?)
        """, (json.dumps(input_data, default=str), float(prediction), model_version))
        conn.commit()
        return cur.lastrowid


def get_recent(limit: int = 10) -> list[dict]:
    with closing(get_connection()) as conn:
        rows = conn.execute("""
            SELECT id, input_data, prediction, model_version, created_at
            FROM predictions_log
            ORDER BY id DESC
            LIMIT ?
        """, (limit,)).fetchall()
    return [
        {
            "id": row["id"],
            "input_data": json.loads(row["input_data"]),
            "prediction": row["prediction"],
            "model_version": row["model_version"],
            "created_at": row["created_at"],
        }
        for row in rows
    ]


def add_feedback(prediction_id: int, actual_value: float) -> int:
    with closing(get_connection()) as conn:
        cur = conn.execute(
            "INSERT INTO feedback (prediction_id, actual_value) VALUES (?, ?)",
            (int(prediction_id), float(actual_value)),
        )
        conn.commit()
        return cur.lastrowid


def get_production_metrics(threshold: float = 0.5) -> dict:
    with closing(get_connection()) as conn:
        rows = conn.execute("""
            SELECT p.prediction AS pred, f.actual_value AS actual
            FROM predictions_log AS p
            INNER JOIN feedback AS f ON f.prediction_id = p.id
        """).fetchall()

    if not rows:
        return {"n": 0, "f1": None, "precision": None, "recall": None, "accuracy": None}

    tp = fp = tn = fn = 0
    for row in rows:
        pred_class = 1 if float(row["pred"]) >= threshold else 0
        actual_class = int(float(row["actual"]))
        if pred_class == 1 and actual_class == 1:
            tp += 1
        elif pred_class == 1 and actual_class == 0:
            fp += 1
        elif pred_class == 0 and actual_class == 0:
            tn += 1
        else:
            fn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / len(rows)

    return {
        "n": len(rows),
        "f1": round(f1, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "accuracy": round(accuracy, 4),
    }


