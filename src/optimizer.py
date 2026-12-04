"""Multi-Energy System (MES) Sector-Coupled Optimizer using PyPSA."""

import numpy as np
import pandas as pd
import pypsa


def run_mes_optimization(
    forecast_df: pd.DataFrame,
    use_ai_forecast: bool = True,
    pv_cap_kw: float = 250.0,
    hp_cap_kw_el: float = 220.0,
    bess_cap_kwh: float = 200.0,
    tes_cap_kwh_th: float = 600.0,
) -> dict:
    """Optimize hourly dispatch of a sector-coupled Electricity + Heat hub."""
    n_hours = len(forecast_df)
    snapshots = pd.to_datetime(forecast_df["timestamp"])

    # Select AI-predicted series or ground-truth actuals for benchmarking
    heat_load = (
        forecast_df["pred_heat_kw"].values
        if use_ai_forecast
        else forecast_df["heat_demand_kw"].values
    )
    pv_profile = (
        forecast_df["pred_pv_pu"].values
        if use_ai_forecast
        else forecast_df["pv_pu"].values
    )

    # Temperature-dependent Heat Pump COP (Carnot-inspired linear approximation)
    # Higher outdoor temp -> higher COP (clipped between 2.2 and 4.2)
    temp_c = forecast_df["temp_c"].values
    cop_series = np.clip(3.2 + 0.06 * temp_c, 2.2, 4.2)

    # Time-of-Use (ToU) Grid Electricity Tariff (CHF/kWh)
    # Peak tariff (07:00-20:00): 0.28 CHF/kWh | Off-peak: 0.16 CHF/kWh
    hours = snapshots.dt.hour.values
    grid_tariff = np.where((hours >= 7) & (hours <= 20), 0.28, 0.16)

    # 1. Initialize PyPSA Network
    net = pypsa.Network()
    net.set_snapshots(snapshots)

    # 2. Add Electricity and District Heat Buses
    net.add("Bus", name="District_Elec_Bus", carrier="AC")
    net.add("Bus", name="District_Heat_Bus", carrier="heat")

    # 3. Add Rooftop Solar PV Generator (Zero marginal cost)
    net.add(
        "Generator",
        name="Rooftop_PV",
        bus="District_Elec_Bus",
        carrier="solar",
        p_nom=pv_cap_kw,
        p_max_pu=pv_profile,
        marginal_cost=0.0,
    )

    # 4. Add Grid Import & Export Connections
    net.add(
        "Generator",
        name="Grid_Import",
        bus="District_Elec_Bus",
        carrier="grid",
        p_nom=500.0,
        marginal_cost=grid_tariff,
    )
    net.add(
        "Load",
        name="Base_Elec_Demand",
        bus="District_Elec_Bus",
        p_set=np.where((hours >= 8) & (hours <= 21), 65.0, 30.0),
    )

    # 5. Add Sector-Coupling Heat Pump (Electricity -> Heat with dynamic COP)
    net.add(
        "Link",
        name="Air_Source_Heat_Pump",
        bus0="District_Elec_Bus",
        bus1="District_Heat_Bus",
        carrier="heat_pump",
        p_nom=hp_cap_kw_el,
        efficiency=cop_series,
        marginal_cost=0.01,
    )

    # 6. Add Peak Backup Heater (Ensures feasibility during extreme cold)
    net.add(
        "Generator",
        name="Peak_Backup_Heater",
        bus="District_Heat_Bus",
        carrier="backup_heat",
        p_nom=400.0,
        marginal_cost=0.22,
    )

    # 7. Add Electrical Battery (BESS) & Thermal Hot Water Storage (TES)
    net.add(
        "Store",
        name="District_BESS",
        bus="District_Elec_Bus",
        carrier="battery",
        e_nom=bess_cap_kwh,
        e_cyclic=True,
        standing_loss=0.001,
    )
    net.add(
        "Store",
        name="Thermal_Water_Tank",
        bus="District_Heat_Bus",
        carrier="tes",
        e_nom=tes_cap_kwh_th,
        e_cyclic=True,
        standing_loss=0.005,  # 0.5% hourly thermal heat loss
    )

    # 8. Add Building Space Heating Demand
    net.add(
        "Load",
        name="District_Heat_Demand",
        bus="District_Heat_Bus",
        p_set=heat_load,
    )

    # 9. Solve the Linear Optimal Dispatch Problem
    net.optimize(solver_name="highs")

    # 10. Compile Dispatch & Economic Summary
    total_cost_chf = float(net.objective)
    pv_used_kwh = float(net.generators_t.p["Rooftop_PV"].sum())
    grid_import_kwh = float(net.generators_t.p["Grid_Import"].sum())
    hp_heat_kwh = float(-net.links_t.p1["Air_Source_Heat_Pump"].sum())
    total_heat_kwh = float(net.loads_t.p["District_Heat_Demand"].sum())
    hp_share_pct = (hp_heat_kwh / total_heat_kwh *
                    100.0) if total_heat_kwh > 0 else 0.0

    dispatch_df = pd.DataFrame(
        {
            "timestamp": snapshots,
            "temp_c": temp_c,
            "cop": np.round(cop_series, 2),
            "grid_tariff": grid_tariff,
            "pv_gen_kw": np.round(net.generators_t.p["Rooftop_PV"].values, 2),
            "grid_import_kw": np.round(net.generators_t.p["Grid_Import"].values, 2),
            "hp_elec_in_kw": np.round(net.links_t.p0["Air_Source_Heat_Pump"].values, 2),
            "hp_heat_out_kw": np.round(-net.links_t.p1["Air_Source_Heat_Pump"].values, 2),
            "tes_soc_kwh": np.round(net.stores_t.e["Thermal_Water_Tank"].values, 2),
            "bess_soc_kwh": np.round(net.stores_t.e["District_BESS"].values, 2),
            "heat_demand_kw": np.round(heat_load, 2),
        }
    )

    return {
        "network": net,
        "dispatch_df": dispatch_df,
        "summary": {
            "mode": "AI_Forecast_Dispatch" if use_ai_forecast else "Oracle_Actual_Dispatch",
            "total_opex_chf": round(total_cost_chf, 2),
            "pv_utilized_kwh": round(pv_used_kwh, 1),
            "grid_import_kwh": round(grid_import_kwh, 1),
            "heat_pump_share_pct": round(hp_share_pct, 1),
        },
    }


if __name__ == "__main__":
    from forecaster import generate_district_dataset, train_and_forecast

    raw_df = generate_district_dataset()
    forecast_out = train_and_forecast(raw_df, forecast_horizon=168)
    f_df = forecast_out["forecast_df"]

    # Compare AI-Driven Optimization vs. Perfect-Foresight Benchmark
    ai_res = run_mes_optimization(f_df, use_ai_forecast=True)
    oracle_res = run_mes_optimization(f_df, use_ai_forecast=False)

    print("\n--- LESSON 2: SECTOR-COUPLED MES OPTIMIZATION RESULTS ---")
    print("1. AI-Forecast Driven Dispatch:", ai_res["summary"])
    print("2. Perfect-Foresight Benchmark:", oracle_res["summary"])
