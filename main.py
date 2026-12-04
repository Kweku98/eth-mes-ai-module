"""End-to-End Pipeline: AI Forecasting -> MES Optimization -> AI Surrogate."""

import matplotlib.pyplot as plt
from src.forecaster import generate_district_dataset, train_and_forecast
from src.optimizer import run_mes_optimization
from src.surrogate import train_and_benchmark_surrogate


def run_full_pipeline():
    """Execute the complete 3-stage AI + Multi-Energy System research pipeline."""
    print("==========================================================")
    print("  ETH ZURICH SYDEF PORTFOLIO: AI-ENHANCED MES MODULE")
    print("==========================================================")

    # Stage 1: Data & XGBoost Demand/PV Forecasting
    print("\n[Stage 1/3] Training XGBoost Heat & Solar PV Forecasters...")
    raw_df = generate_district_dataset(n_hours=720)
    forecast_res = train_and_forecast(raw_df, forecast_horizon=168)
    f_df = forecast_res["forecast_df"]
    print("  Forecast Metrics:", forecast_res["metrics"])

    # Stage 2: Sector-Coupled PyPSA Optimization (Assessing Data Center Waste-Heat Coupling)
    print("\n[Stage 2/3] Solving Sector-Coupled MES + Data Center Dispatch...")
    coupled_opt = run_mes_optimization(
        f_df, use_ai_forecast=True, dc_waste_heat_recovery=True)
    uncoupled_opt = run_mes_optimization(
        f_df, use_ai_forecast=True, dc_waste_heat_recovery=False)
    savings_chf = round(
        uncoupled_opt["summary"]["total_opex_chf"] -
        coupled_opt["summary"]["total_opex_chf"], 2
    )
    print("  Coupled Data Center Summary:  ", coupled_opt["summary"])
    print("  Uncoupled Baseline Summary:   ", uncoupled_opt["summary"])
    print(
        f"  --> SyDEF Digital Infrastructure Net Savings: {savings_chf} CHF / week")

    # Stage 3: AI Surrogate Model & Computational Speedup Benchmark
    print("\n[Stage 3/3] Training & Benchmarking Real-Time AI Surrogate...")
    # Generate full 30-day dispatch history for surrogate training
    full_hist_opt = run_mes_optimization(raw_df, use_ai_forecast=False)
    surrogate_res = train_and_benchmark_surrogate(
        full_hist_opt["dispatch_df"], run_mes_optimization, f_df
    )
    print("  Surrogate Benchmark:", surrogate_res["benchmark"])

    # Stage 4: Save Publication-Grade 2-Panel Figure
    eval_df = surrogate_res["eval_df"]
    test_forecast_df = f_df.iloc[-len(eval_df):]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    # Panel 1: Actual vs. XGBoost Predicted Building Heat Demand
    ax1.plot(
        eval_df["timestamp"],
        test_forecast_df["heat_demand_kw"],
        label="Ground-Truth Heat Demand (kW_th)",
        color="#1f77b4",
        linewidth=1.8,
    )
    ax1.plot(
        eval_df["timestamp"],
        test_forecast_df["pred_heat_kw"],
        label="XGBoost Forecast (kW_th)",
        color="#ff7f0e",
        linestyle="--",
        linewidth=1.8,
    )

    ax1.set_ylabel("Thermal Load (kW_th)")
    ax1.set_title(
        "Stage 1: AI Building Heating Demand Forecast (48h Test Window)")
    ax1.legend(loc="upper right")
    ax1.grid(alpha=0.3)

    # Panel 2: Exact PyPSA Solver vs. Fast AI Surrogate Heat Pump Dispatch
    ax2.plot(
        eval_df["timestamp"],
        eval_df["hp_elec_in_kw"],
        label="PyPSA Optimal Heat Pump Dispatch (kW_el)",
        color="#2ca02c",
        linewidth=2.0,
    )
    ax2.plot(
        eval_df["timestamp"],
        eval_df["surrogate_hp_kw"],
        label="AI Surrogate Dispatch (kW_el)",
        color="#d62728",
        linestyle=":",
        linewidth=2.2,
    )
    ax2.set_ylabel("Electric Power (kW_el)")
    ax2.set_title("Stage 3: Exact LP Optimization vs. Real-Time AI Surrogate")
    ax2.legend(loc="upper right")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("data/mes_ai_summary.png", dpi=300)
    print("\nSaved high-resolution figure to: data/mes_ai_summary.png")
    plt.show()


if __name__ == "__main__":
    run_full_pipeline()
