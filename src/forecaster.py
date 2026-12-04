"""AI Forecasting Module for Multi-Energy System (MES) Heat & Solar PV."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from xgboost import XGBRegressor


def generate_district_dataset(
    n_hours: int = 720, save_path: str = "data/district_weather_load.csv"
) -> pd.DataFrame:
    """Create a realistic 30-day Swiss district weather & multi-energy dataset."""
    rng = np.random.default_rng(42)
    timestamps = pd.date_range("2026-02-01 00:00", periods=n_hours, freq="h")

    hour = timestamps.hour.values
    day_of_week = timestamps.dayofweek.values
    is_weekend = (day_of_week >= 5).astype(int)

    # 1. Simulate Swiss late-winter outdoor temperature (°C) & solar irradiance (W/m2)
    diurnal_temp = -4.0 * np.cos(2 * np.pi * (hour - 4) / 24)
    synoptic_wave = 3.5 * np.sin(2 * np.pi * np.arange(n_hours) / (24 * 6))
    temp_c = 2.0 + diurnal_temp + synoptic_wave + rng.normal(0, 0.8, n_hours)

    solar_elevation = np.maximum(0.0, np.sin(np.pi * (hour - 6) / 12))
    cloud_factor = rng.uniform(0.35, 1.0, n_hours)
    irradiance_wm2 = 750.0 * (solar_elevation**1.3) * cloud_factor

    # 2. Ground-truth Physics + Behavioral Building Heat Demand (kW_th)
    # Heating increases below 16°C base temperature + morning/evening occupancy peaks
    heating_degree = np.maximum(0.0, 16.0 - temp_c)
    occupancy_factor = np.where((hour >= 6) & (hour <= 22), 1.15, 0.85)
    weekend_factor = np.where(is_weekend == 1, 0.92, 1.0)
    heat_demand_kw = (
        120.0
        + 28.0 * heating_degree * occupancy_factor * weekend_factor
        + rng.normal(0, 12.0, n_hours)
    )
    heat_demand_kw = np.maximum(50.0, heat_demand_kw)

    # 3. Ground-truth Rooftop PV Capacity Factor (0.0 to 1.0) with thermal derating
    cell_temp = temp_c + 0.025 * irradiance_wm2
    temp_efficiency = 1.0 - 0.004 * np.maximum(0.0, cell_temp - 25.0)
    pv_pu = np.clip((irradiance_wm2 / 1000.0) * temp_efficiency, 0.0, 1.0)

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "hour": hour,
            "day_of_week": day_of_week,
            "is_weekend": is_weekend,
            "temp_c": np.round(temp_c, 2),
            "irradiance_wm2": np.round(irradiance_wm2, 1),
            "heat_demand_kw": np.round(heat_demand_kw, 2),
            "pv_pu": np.round(pv_pu, 4),
        }
    )

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(save_path, index=False)
    return df


def train_and_forecast(df: pd.DataFrame, forecast_horizon: int = 168) -> dict:
    """Train XGBoost models on historical days and forecast the final 7 days."""
    features = ["hour", "day_of_week",
                "is_weekend", "temp_c", "irradiance_wm2"]

    train_df = df.iloc[:-forecast_horizon]
    test_df = df.iloc[-forecast_horizon:].copy()

    X_train, X_test = train_df[features], test_df[features]

    # Model A: Building Heat Demand Forecaster
    heat_model = XGBRegressor(
        n_estimators=150, max_depth=4, learning_rate=0.08, random_state=42
    )
    heat_model.fit(X_train, train_df["heat_demand_kw"])
    pred_heat = np.maximum(0.0, heat_model.predict(X_test))

    # Model B: Solar PV Capacity Factor Forecaster
    pv_model = XGBRegressor(
        n_estimators=150, max_depth=4, learning_rate=0.08, random_state=42
    )
    pv_model.fit(X_train, train_df["pv_pu"])
    pred_pv = np.clip(pv_model.predict(X_test), 0.0, 1.0)

    # Compute Evaluation Metrics
    heat_mae = mean_absolute_error(test_df["heat_demand_kw"], pred_heat)
    heat_rmse = root_mean_squared_error(test_df["heat_demand_kw"], pred_heat)
    pv_mae = mean_absolute_error(test_df["pv_pu"], pred_pv)

    test_df["pred_heat_kw"] = np.round(pred_heat, 2)
    test_df["pred_pv_pu"] = np.round(pred_pv, 4)

    return {
        "forecast_df": test_df,
        "metrics": {
            "heat_mae_kw": round(float(heat_mae), 2),
            "heat_rmse_kw": round(float(heat_rmse), 2),
            "pv_mae_pu": round(float(pv_mae), 4),
        },
    }


if __name__ == "__main__":
    dataset = generate_district_dataset()
    results = train_and_forecast(dataset, forecast_horizon=168)
    print("\n--- LESSON 1: AI FORECASTER VALIDATION METRICS ---")
    for metric_name, value in results["metrics"].items():
        print(f"{metric_name}: {value}")
    print("\nSample 7-Day Forecast Output (First 5 Hours):")
    print(
        results["forecast_df"][
            ["timestamp", "heat_demand_kw", "pred_heat_kw", "pv_pu", "pred_pv_pu"]
        ].head()
    )
