# AI-Enhanced Multi-Energy System (MES) Dispatch & Surrogate Module

An open-source, modular research extension demonstrating **AI-driven demand/renewable forecasting**, **sector-coupled Linear Programming (LP) optimization**, and **real-time Machine Learning surrogate modeling** for decentralized energy hubs.

Developed as a reference architecture for multi-energy digitalization frameworks (such as **SyDEF**), this module bridges data-driven forecasting with physical energy system modeling.

---

## 1. Module Architecture & Research Pipeline

```text
[Weather & Calendar Data]
          │
          ▼
┌────────────────────────────────────┐
│  Stage 1: AI Forecaster (XGBoost)  │ ──► Predicts Building Heat Load & Solar PV (MAE/RMSE)
└─────────────────┬──────────────────┘
                  │
                  ▼
┌────────────────────────────────────┐
│  Stage 2: Sector-Coupled MES (LP)  │ ──► Optimizes Electricity + Heat Pump (COP) + BESS + TES
└─────────────────┬──────────────────┘
                  │
                  ▼
┌────────────────────────────────────┐
│  Stage 3: Real-Time AI Surrogate   │ ──► Approximates Optimal Dispatch (123.4x faster, R² = 0.818)
└────────────────────────────────────┘
```

### Key Research Contributions

1. **AI Load & Generation Forecasting (`src/forecaster.py`):** Trains chronological Gradient Boosted Decision Trees (`XGBRegressor`) to predict temperature-dependent building space heating demand and thermally derated rooftop PV output without look-ahead data leakage.
2. **Sector-Coupled Multi-Energy Optimization (`src/optimizer.py`):** Models an integrated Electricity + District Heating hub using **PyPSA** and the **HiGHS** solver. Captures dynamic outdoor-temperature-dependent Heat Pump **Coefficient of Performance (COP)** alongside Electrical Battery (**BESS**) and Thermal Energy Storage (**TES**) flexibility, benchmarking AI-driven dispatch against a perfect-foresight oracle.
3. **Solver Acceleration via ML Surrogate (`src/surrogate.py`):** Trains a physics-informed Gradient Boosted surrogate (with thermal storage state feedback and 1-hour tariff/load foresight) on optimal LP dispatch trajectories to emulate real-time Heat Pump control decisions **123.4× faster** than solving the LP (`R² = 0.818`, `MAE = 12.68 kW`).

---

## 2. Mathematical Formulation (Sector Coupling)

At each hourly time step $t \in \mathcal{T}$, the optimizer minimizes total system operational expenditure (OPEX):

$$\min \sum_{t \in \mathcal{T}} \left( c^{\text{grid}}_t \cdot P^{\text{grid}}_t + c^{\text{backup}} \cdot Q^{\text{backup}}_t + c^{\text{HP}} \cdot P^{\text{HP}}_t \right)$$

Subject to nodal energy conservation across both coupled carriers:

- **Electrical Power Balance:**
  $$P^{\text{PV}}_t + P^{\text{grid}}_t + P^{\text{BESS,dis}}_t = P^{\text{load}}_t + P^{\text{HP}}_t + P^{\text{BESS,ch}}_t$$
- **Thermal Energy Balance:**
  $$\text{COP}(T^{\text{amb}}_t) \cdot P^{\text{HP}}_t + Q^{\text{backup}}_t + Q^{\text{TES,dis}}_t = Q^{\text{heat}}_t + Q^{\text{TES,ch}}_t$$

---

## 3. Simulation Results

![MES AI Summary](data/mes_ai_summary.png)

- **Top Panel:** Ground-truth vs. XGBoost-predicted building thermal demand over a 48-hour out-of-sample test horizon.
- **Bottom Panel:** Exact LP optimal Heat Pump electrical dispatch (`PyPSA/HiGHS`) vs. real-time AI Surrogate predictions (`R² = 0.818`, `123.4×` speedup).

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
