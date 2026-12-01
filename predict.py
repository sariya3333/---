import argparse
import joblib
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description="전기차 충전 시간·비용·주행 가능 거리 예측")
    parser.add_argument("--make", default="Tesla")
    parser.add_argument("--model", dest="model_name", default="Model 3")
    parser.add_argument("--model-year", type=int, default=2023)
    parser.add_argument("--range", dest="electric_range", type=float, default=260)
    parser.add_argument("--battery", type=float, default=75)
    parser.add_argument("--start-soc", type=float, default=20)
    parser.add_argument("--target-soc", type=float, default=80)
    parser.add_argument("--charger-kw", type=float, default=50)
    parser.add_argument("--temperature", type=float, default=18)
    parser.add_argument("--season", default="winter")
    parser.add_argument("--style", default="normal")
    parser.add_argument("--payload", type=float, default=350)
    parser.add_argument("--speed", type=float, default=70)
    parser.add_argument("--current-soc", type=float, default=50)
    parser.add_argument("--tariff", type=float, default=320)
    return parser.parse_args()


def main():
    args = parse_args()
    row = pd.DataFrame([{
        "make": args.make, "model": args.model_name, "model_year": args.model_year,
        "registered_electric_range_miles": args.electric_range,
        "battery_capacity_kwh": args.battery,
        "start_soc_percent": args.start_soc, "target_soc_percent": args.target_soc,
        "charger_kw": args.charger_kw, "temperature_c": args.temperature,
        "season": args.season, "driving_style": args.style,
        "payload_kg": args.payload, "speed_kmh": args.speed,
        "current_soc_percent": args.current_soc,
        "tariff_krw_per_kwh": args.tariff,
    }])

    time_model = joblib.load("models/charge_time_model.joblib")
    cost_model = joblib.load("models/charge_cost_model.joblib")
    distance_model = joblib.load("models/possible_distance_model.joblib")

    print(f"충전 시간 예측: {time_model.predict(row)[0]:.2f} 시간")
    print(f"충전 비용 예측: {cost_model.predict(row)[0]:,.0f} 원")
    print(f"주행 가능 거리 예측: {distance_model.predict(row)[0]:,.1f} km")


if __name__ == "__main__":
    main()
