from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed" / "ev_efficiency_training.csv"
MODEL_DIR = ROOT / "models"

FEATURES = [
    "make", "model", "model_year", "registered_electric_range_miles",
    "battery_capacity_kwh", "start_soc_percent", "target_soc_percent",
    "charger_kw", "temperature_c", "season", "driving_style",
    "payload_kg", "speed_kmh", "current_soc_percent", "tariff_krw_per_kwh",
]
TARGETS = {
    "charge_time": "charge_time_hours",
    "charge_cost": "charge_cost_krw",
    "possible_distance": "possible_distance_km",
}


def main():
    df = pd.read_csv(DATA)
    numeric = [c for c in FEATURES if c not in {"make", "model", "season", "driving_style"}]
    categorical = ["make", "model", "season", "driving_style"]

    preprocessor = ColumnTransformer([
        ("category", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("number", StandardScaler(), numeric),
    ])

    results = {}
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name, target in TARGETS.items():
        X_train, X_test, y_train, y_test = train_test_split(
            df[FEATURES], df[target], test_size=0.20, random_state=2026
        )
        model = Pipeline([
            ("preprocess", preprocessor),
            ("regressor", RandomForestRegressor(
                n_estimators=180, min_samples_leaf=2,
                random_state=2026, n_jobs=-1,
            )),
        ])
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, pred)
        r2 = r2_score(y_test, pred)

        model_path = MODEL_DIR / f"{name}_model.joblib"
        joblib.dump(model, model_path)
        results[name] = {"target": target, "mae": round(mae, 4), "r2": round(r2, 4), "model": str(model_path)}
        print(f"{name}: MAE={mae:.4f}, R2={r2:.4f}")

    with open(MODEL_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
