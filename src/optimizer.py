"""Multi-Energy System (MES) & Digital Infrastructure (Data Center) Optimizer."""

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
    dc_it_cap_kw: float = 150.0,
    dc_waste_heat_recovery: bool = True,
) -> dict:
    """Optimize hourly dispatch of a sector-coupled Electricity + Heat + Data Center hub."""
    snapshots = pd.to_datetime(forecast_df["timestamp"])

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

    temp_c = forecast_df["temp_c"].values
    cop_series = np.clip(3.2 + 0.06 * temp_c, 2.2, 4.2)

    hours = snapshots.dt.hour.values
    grid_tariff = np.where((hours >= 7) & (hours <= 20), 0.28, 0.16)

    # Data Center IT compute profile (diurnal AI/cloud workload fluctuation: 70% to 100%)
    dc_load_kw = dc_it_cap_kw * \
        np.where((hours >= 9) & (hours <= 22), 0.95, 0.75)

    # 1. Initialize PyPSA Network
    net = pypsa.Network()
    net.set_snapshots(snapshots)

    # 2. Add Electricity, District Heat, and Data Center Thermal Buses
    net.add("Bus", name="District_Elec_Bus", carrier="AC")
    net.add("Bus", name="District_Heat_Bus", carrier="heat")

    # 3. Add Rooftop Solar PV Generator
    net.add(
        "Generator",
        name="Rooftop_PV",
        bus="District_Elec_Bus",
        carrier="solar",
        p_nom=pv_cap_kw,
        p_max_pu=pv_profile,
        marginal_cost=0.0,
    )

    # 4. Add Grid Import & Base Building Electrical Load
    net.add(
        "Generator",
        name="Grid_Import",
        bus="District_Elec_Bus",
        carrier="grid",
        p_nom=800.0,
        marginal_cost=grid_tariff,
    )
    net.add(
        "Load",
        name="Base_Elec_Demand",
        bus="District_Elec_Bus",
        p_set=np.where((hours >= 8) & (hours <= 21), 65.0, 30.0),
    )

    # 5. Add Digital Infrastructure: Edge Data Center IT Load
    net.add(
        "Load",
        name="Data_Center_IT_Load",
        bus="District_Elec_Bus",
        p_set=dc_load_kw,
    )

    # 6. Data Center Waste-Heat Recovery (75% of IT compute electricity recovered as heat)
    if dc_waste_heat_recovery and dc_it_cap_kw > 0:
        net.add(
            "Generator",
            name="DC_Waste_Heat_Recovery",
            bus="District_Heat_Bus",
            carrier="waste_heat",
            p_nom=dc_it_cap_kw * 0.75,
            p_max_pu=dc_load_kw / dc_it_cap_kw,
            marginal_cost=0.005,  # Low heat-exchanger pumping OPEX
        )

    # 7. Add Sector-Coupling Air-Source Heat Pump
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

    # 8. Add Peak Backup Heater
    net.add(
        "Generator",
        name="Peak_Backup_Heater",
        bus="District_Heat_Bus",
        carrier="backup_heat",
        p_nom=400.0,
        marginal_cost=0.22,
    )

    # 9. Add Electrical Battery (BESS) & Thermal Hot Water Storage (TES)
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
        standing_loss=0.005,
    )

    # 10. Add Building Space Heating Demand
    net.add(
        "Load",
        name="District_Heat_Demand",
        bus="District_Heat_Bus",
        p_set=heat_load,
    )

    net.optimize(solver_name="highs")

    total_cost_chf = float(net.objective)
    pv_used_kwh = float(net.generators_t.p["Rooftop_PV"].sum())
    grid_import_kwh = float(net.generators_t.p["Grid_Import"].sum())
    dc_heat_kwh = (
        float(net.generators_t.p["DC_Waste_Heat_Recovery"].sum())
        if dc_waste_heat_recovery and dc_it_cap_kw > 0
        else 0.0
    )
    total_heat_kwh = float(net.loads_t.p["District_Heat_Demand"].sum())
    dc_heat_share_pct = (dc_heat_kwh / total_heat_kwh *
                         100.0) if total_heat_kwh > 0 else 0.0

    dispatch_df = pd.DataFrame(
        {
            "timestamp": snapshots,
            "temp_c": temp_c,
            "cop": np.round(cop_series, 2),
            "grid_tariff": grid_tariff,
            "pv_gen_kw": np.round(net.generators_t.p["Rooftop_PV"].values, 2),
            "dc_elec_kw": np.round(dc_load_kw, 2),
            "dc_heat_rec_kw": np.round(
                net.generators_t.p["DC_Waste_Heat_Recovery"].values
                if dc_waste_heat_recovery and dc_it_cap_kw > 0
                else np.zeros(len(snapshots)),
                2,
            ),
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
            "mode": "DC_Heat_Coupled" if dc_waste_heat_recovery else "DC_Uncoupled_Baseline",
            "total_opex_chf": round(total_cost_chf, 2),
            "pv_utilized_kwh": round(pv_used_kwh, 1),
            "grid_import_kwh": round(grid_import_kwh, 1),
            "dc_waste_heat_share_pct": round(dc_heat_share_pct, 1),
        },
    }
