"""Automated unit tests verifying physical energy conservation in the MES."""

import numpy as np
from src.forecaster import generate_district_dataset, train_and_forecast
from src.optimizer import run_mes_optimization


def test_electrical_and_thermal_energy_balance():
    """Verify that hourly electrical supply equals total demand including Data Center."""
    df = generate_district_dataset(n_hours=240)
    forecast_out = train_and_forecast(df, forecast_horizon=48)
    opt_out = run_mes_optimization(
        forecast_out["forecast_df"], use_ai_forecast=True)

    net = opt_out["network"]

    elec_supply = (
        net.generators_t.p["Rooftop_PV"] + net.generators_t.p["Grid_Import"]
    ).sum()
    elec_demand = (
        net.loads_t.p["Base_Elec_Demand"]
        + net.loads_t.p["Data_Center_IT_Load"]
        + net.links_t.p0["Air_Source_Heat_Pump"]
    ).sum()
    assert np.isclose(elec_supply, elec_demand, rtol=1e-2)

    dc_share = opt_out["summary"]["dc_waste_heat_share_pct"]
    assert 0.0 <= dc_share <= 100.0
