"""Export the held-out next-day forecast evidence used by the dashboard's headline page.

Run from the repository root:
    python src/export_city_forecast_showcase.py

Writes reports/city_forecast_holdout.json and data/city_forecast_holdout_predictions.csv from the
checked-in model on the chronological test period only (dates the model never trained on).
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

from evaluation_utils import FEATURES, ROOT, chronological_split, load_ml_data

MODEL_PATH = ROOT / "models" / "airaware_random_forest_v3.joblib"
REPORT_PATH = ROOT / "reports" / "city_forecast_holdout.json"
PREDICTIONS_PATH = ROOT / "data" / "city_forecast_holdout_predictions.csv"


def build() -> tuple[dict, pd.DataFrame]:
    df = load_ml_data()
    train, test, test_start = chronological_split(df)
    model = joblib.load(MODEL_PATH)
    predicted = model.predict(test[FEATURES])
    out = pd.DataFrame({
        "Date": test["Date"].dt.strftime("%Y-%m-%d"),
        "City": test["City"].astype(str),
        "AQI_today": test["AQI"].round(1),
        "Actual_next_day": test["Next_Day_AQI"].round(1),
        "Predicted_next_day": np.round(predicted, 1),
    }).reset_index(drop=True)
    actual = test["Next_Day_AQI"].to_numpy()
    persistence = test["AQI"].to_numpy()
    model_mae = float(mean_absolute_error(actual, predicted))
    base_mae = float(mean_absolute_error(actual, persistence))
    per_city = []
    for city, rows in test.assign(pred=predicted).groupby("City"):
        m = float(mean_absolute_error(rows["Next_Day_AQI"], rows["pred"]))
        b = float(mean_absolute_error(rows["Next_Day_AQI"], rows["AQI"]))
        per_city.append({"city": str(city), "rows": int(len(rows)),
                         "model_mae": round(m, 2), "persistence_mae": round(b, 2),
                         "improvement_pct": round((b - m) / b * 100, 1) if b else None})
    per_city.sort(key=lambda r: r["city"])
    report = {
        "schema_version": 1,
        "model": MODEL_PATH.name,
        "test_start": str(test_start.date()),
        "test_end": str(test["Date"].max().date()),
        "last_training_feature_date": str(train["Date"].max().date()),
        "train_rows": int(len(train)), "test_rows": int(len(test)),
        "cities": int(test["City"].nunique()),
        "model_mae": round(model_mae, 2),
        "persistence_mae": round(base_mae, 2),
        "improvement_pct": round((base_mae - model_mae) / base_mae * 100, 1),
        "r2": round(float(r2_score(actual, predicted)), 3),
        "cities_beating_persistence": int(sum(1 for r in per_city if r["model_mae"] < r["persistence_mae"])),
        "per_city": per_city,
    }
    return report, out


def main() -> None:
    report, out = build()
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out.to_csv(PREDICTIONS_PATH, index=False)
    print(json.dumps({k: v for k, v in report.items() if k != "per_city"}, indent=2))


if __name__ == "__main__":
    main()
