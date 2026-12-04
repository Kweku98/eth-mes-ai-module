"""AI Surrogate Model to accelerate Multi-Energy System (MES) dispatch."""

import time
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from xgboost import XGBRegressor


def train_and_benchmark_surrogate(
    full_dispatch_df: pd.DataFrame,
    optimizer_callable,
    test_forecast_df: pd.DataFrame,
) -> dict:
    """Train a physics-informed ML surrogate to mimic PyPSA Heat Pump dispatch."""
    df = full_dispatch_df.copy()
    df["hour"] = pd.to_datetime(df["timestamp"]).dt.hour

    # Physical state & 1-hour look-ahead features (mimics LP foresight)
    df["prev_tes_soc_kwh"] = df["tes_soc_kwh"].shift(1).bfill()
    df["next_grid_tariff"] = df["grid_tariff"].shift(-1).ffill()
    df["next_heat_demand_kw"] = df["heat_demand_kw"].shift(-1).ffill()

    features = [
        "hour",
        "temp_c",
        "cop",
        "grid_tariff",
        "next_grid_tariff",
        "pv_gen_kw",
        "heat_demand_kw",
        "next_heat_demand_kw",
        "prev_tes_soc_kwh",
    ]
    target = "hp_elec_in_kw"

    # Hold out the final 48 hours strictly for out-of-sample evaluation
    test_hours = 48
    train_df = df.iloc[:-test_hours]
    test_df = df.iloc[-test_hours:].copy()

    X_train, X_test = train_df[features], test_df[features]
    y_train, y_test = train_df[target], test_df[target]

    surrogate = XGBRegressor(
        n_estimators=250,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.85,
        random_state=42,
    )
    surrogate.fit(X_train, y_train)

    # Measure ML inference speed vs. full LP solver speed
    t0_ml = time.perf_counter()
    y_pred = np.clip(surrogate.predict(X_test), 0.0, 220.0)
    ml_runtime_ms = (time.perf_counter() - t0_ml) * 1000.0

    t0_opt = time.perf_counter()
    _ = optimizer_callable(
        test_forecast_df.iloc[-test_hours:], use_ai_forecast=True)
    opt_runtime_ms = (time.perf_counter() - t0_opt) * 1000.0

    speedup = opt_runtime_ms / ml_runtime_ms if ml_runtime_ms > 0 else 0.0
    mae_kw = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    test_df["surrogate_hp_kw"] = np.round(y_pred, 2)

    return {
        "eval_df": test_df,
        "benchmark": {
            "surrogate_r2": round(float(r2), 3),
            "surrogate_mae_kw": round(float(mae_kw), 2),
            "pypsa_solver_ms": round(float(opt_runtime_ms), 2),
            "ai_surrogate_ms": round(float(ml_runtime_ms), 2),
            "speedup_factor": f"{speedup:.1f}x faster",
        },
    }
