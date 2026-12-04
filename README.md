# AI-Enhanced Multi-Energy System (MES) & Digital Infrastructure Module

An open-source, modular research prototype demonstrating **AI-driven demand/renewable forecasting**, **sector-coupled Linear Programming (LP) optimization with Data Center waste-heat recovery**, and **real-time Machine Learning surrogate modeling** for decentralized energy hubs.

Developed as an illustrative proof-of-concept for **Systemic Digitalization of Energy Futures (SyDEF)** frameworks, this module is designed with decoupled tabular/time-series interfaces to link seamlessly with established bottom-up energy system models (such as **TIMES**, **MERGEE-ETL**, or **PyPSA**).

---

## 1. Module Architecture & Research Pipeline

```text
[Weather, Calendar & Digital Workload Data]
                     │
                     ▼
┌────────────────────────────────────────────┐
│  Stage 1: AI Forecaster (XGBoost)          │ ──► Predicts Building Heat Load & Solar PV (MAE/RMSE)
└────────────────────┬───────────────────────┘
                     │
                     ▼
┌────────────────────────────────────────────┐
│  Stage 2: Sector-Coupled MES + Data Center │ ──► Co-optimizes Elec + Heat Pump (COP) + BESS/TES + DC Waste Heat
└────────────────────┬───────────────────────┘
                     │
                     ▼
┌────────────────────────────────────────────┐
│  Stage 3: Real-Time AI Surrogate           │ ──► Approximates Optimal Dispatch (129.6x faster, R² = 0.678)
└────────────────────────────────────────────┘
```

### Key Research Contributions

1. **AI Load & Generation Forecasting (`src/forecaster.py`):** Trains chronological Gradient Boosted Decision Trees (`XGBRegressor`) to predict outdoor-temperature-dependent building space heating demand and thermally derated rooftop solar PV output without look-ahead data leakage.
2. **Sector-Coupled Multi-Energy & Digital Infrastructure Optimization (`src/optimizer.py`):** Models an integrated Electricity + District Heating + Edge Data Center hub using **PyPSA** and the **HiGHS** solver. Evaluates the co-optimization of digital infrastructures by comparing **Data Center waste-heat recovery** (capturing 75% of IT compute power to feed the district heating network) against an uncoupled baseline, alongside dynamic outdoor-temperature-dependent Heat Pump **Coefficient of Performance (COP)**, Battery (**BESS**), and Thermal Energy Storage (**TES**).
3. **Solver Acceleration via ML Surrogate (`src/surrogate.py`):** Trains a physics-informed Gradient Boosted surrogate (incorporating thermal storage state feedback and 1-hour tariff/load foresight) on optimal LP dispatch trajectories to emulate real-time Heat Pump control decisions **129.6× faster** than solving the underlying LP ($R^2 = 0.678$, $\text{MAE} = 26.05\text{ kW}$ on unseen out-of-sample test horizons).

---

## 2. Mathematical Formulation (Co-Optimizing Energy & Digital Infrastructures)

At each hourly time step $t \in \mathcal{T}$, the optimizer minimizes total system operational expenditure (OPEX):

$$\min \sum_{t \in \mathcal{T}} \left( c^{\text{grid}}_t \cdot P^{\text{grid}}_t + c^{\text{backup}} \cdot Q^{\text{backup}}_t + c^{\text{HP}} \cdot P^{\text{HP}}_t + c^{\text{DC,rec}} \cdot Q^{\text{DC,rec}}_t \right)$$

Subject to nodal energy conservation across both coupled carriers:

- **Electrical Power Balance (Including IT Compute Demand):**
  $$P^{\text{PV}}_t + P^{\text{grid}}_t + P^{\text{BESS,dis}}_t = P^{\text{load}}_t + P^{\text{DC,IT}}_t + P^{\text{HP}}_t + P^{\text{BESS,ch}}_t$$
- **Thermal Energy Balance (Including Data Center Waste-Heat Recovery):**
  $$\text{COP}(T^{\text{amb}}_t) \cdot P^{\text{HP}}_t + Q^{\text{DC,rec}}_t + Q^{\text{backup}}_t + Q^{\text{TES,dis}}_t = Q^{\text{heat}}_t + Q^{\text{TES,ch}}_t$$

---

## 3. Simulation Results

![MES AI Summary](data/mes_ai_summary.png)

- **Top Panel:** Ground-truth vs. XGBoost-predicted building thermal demand over a 48-hour out-of-sample test horizon.
- **Bottom Panel:** Exact LP optimal Heat Pump electrical dispatch (`PyPSA/HiGHS`) vs. real-time AI Surrogate predictions ($R^2 = 0.678$, $129.6\times$ solver speedup).

---

## 4. Quickstart & Reproducibility

```bash
# 1. Clone the repository
git clone https://github.com
cd eth-mes-ai-module

# 2. Create virtual environment & install dependencies
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt

# 3. Run automated energy conservation unit tests
pytest

# 4. Execute the full 3-stage pipeline & generate figures
python main.py
```

_Note: This prototype serves as an illustrative proof-of-concept; its modular architecture and mathematical formulations are adaptable to specific modeling frameworks, data pipelines, and research objectives._
