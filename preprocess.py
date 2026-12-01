from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw" / "ev_population.csv"
OUT = ROOT / "data" / "processed" / "ev_efficiency_training.csv"

MODEL_BATTERY_KWH = {
    "Tesla Model 3": 75, "Tesla Model Y": 75, "Tesla Model S": 100,
    "Tesla Model X": 100, "Nissan Leaf": 62, "Chevrolet Bolt EV": 65,
    "Chevrolet Volt": 18, "Hyundai Kona Electric": 64,
    "Hyundai Ioniq 5": 77, "Kia Niro": 64, "Kia EV6": 77,
}


def estimate_capacity(make, model, electric_range, rng):
    key = f"{str(make).title()} {str(model).title()}"
    if key in MODEL_BATTERY_KWH:
        return MODEL_BATTERY_KWH[key] * rng.uniform(0.95, 1.05)
    range_miles = max(float(electric_range or 0), 1)
    base = np.clip(range_miles * 0.20, 35, 120)
    return base * rng.uniform(0.90, 1.10)


def main():
    if not RAW.exists():
        raise FileNotFoundError(f"Raw data missing: {RAW}")
    df = pd.read_csv(RAW)
    df = df[df["ev_type"].astype(str).str.contains("Battery Electric", na=False)].copy()
    df = df[pd.to_numeric(df["electric_range"], errors="coerce") > 0].copy()

    rng = np.random.default_rng(2026)
    rows = []
    for _, vehicle in df.iterrows():
        ev_range_miles = float(vehicle["electric_range"])
        battery_kwh = estimate_capacity(vehicle["make"], vehicle["model"], ev_range_miles, rng)

        start_soc = float(rng.uniform(5, 45))
        target_soc = float(rng.uniform(max(start_soc + 15, 55), 95))
        energy_needed = battery_kwh * (target_soc - start_soc) / 100

        charger_kw = float(rng.choice([7.2, 11, 22, 50, 150], p=[0.25, 0.18, 0.17, 0.24, 0.16]))
        temp_c = float(rng.normal(18, 12))
        temp_factor = np.clip(1 - abs(temp_c - 25) * 0.006, 0.75, 1.02)
        taper_factor = 1.0 + max(0, start_soc - 70) * 0.008 + max(0, target_soc - 80) * 0.012
        charge_hours = energy_needed / max(charger_kw * temp_factor / taper_factor, 1)

        season = rng.choice(["spring", "summer", "autumn", "winter"])
        driving_style = rng.choice(["economic", "normal", "sport"])
        payload_kg = float(rng.uniform(150, 650))
        speed_kmh = float(rng.normal(70, 18))
        wind_factor = float(rng.uniform(0.9, 1.1))

        base_efficiency = battery_kwh * 1000 / max(ev_range_miles * 1.609344, 1)
        style_factor = {"economic": 0.88, "normal": 1.0, "sport": 1.18}[driving_style]
        season_factor = {"spring": 1.0, "summer": 1.05, "autumn": 1.03, "winter": 1.18}[season]
        speed_factor = 0.92 + 0.0016 * abs(speed_kmh - 70)
        current_soc = float(rng.uniform(20, 95))
        available_kwh = battery_kwh * current_soc / 100
        energy_per_km = base_efficiency * style_factor * season_factor * speed_factor * wind_factor
        energy_per_km *= 1 + max(payload_kg - 350, 0) / 350 * 0.08
        energy_per_km = max(energy_per_km, 120)
        possible_km = available_kwh * 1000 / energy_per_km

        tariff_per_kwh = float(rng.choice([180, 230, 320, 380, 480], p=[0.15, 0.25, 0.30, 0.20, 0.10]))
        charge_cost = energy_needed * tariff_per_kwh

        rows.append({
            "make": vehicle["make"], "model": vehicle["model"], "model_year": vehicle["model_year"],
            "registered_electric_range_miles": ev_range_miles,
            "battery_capacity_kwh": battery_kwh,
            "start_soc_percent": start_soc, "target_soc_percent": target_soc,
            "charger_kw": charger_kw, "temperature_c": temp_c,
            "season": season, "driving_style": driving_style,
            "payload_kg": payload_kg, "speed_kmh": speed_kmh,
            "current_soc_percent": current_soc,
            "tariff_krw_per_kwh": tariff_per_kwh,
            "charge_time_hours": charge_hours,
            "charge_cost_krw": charge_cost,
            "possible_distance_km": possible_km,
        })

    processed = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    processed.to_csv(OUT, index=False)
    print(f"Saved {len(processed):,} rows -> {OUT}")
    print(processed.describe(include="all").to_string())


if __name__ == "__main__":
    main()
