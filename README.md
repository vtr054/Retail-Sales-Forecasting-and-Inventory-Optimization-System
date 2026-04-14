# Retail Sales Forecasting & Inventory Optimization System (Real Data Integration) 🛒📦

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Machine Learning](https://img.shields.io/badge/Machine%20Learning-XGBoost-green.svg)](https://xgboost.readthedocs.io/)
[![Dataset](https://img.shields.io/badge/Dataset-Kaggle%20Favorita-red.svg)](https://www.kaggle.com/c/store-sales-time-series-forecasting)

## 📌 Project Overview
An end-to-end industrial-grade system designed to optimize retail operations using the **Corporación Favorita** dataset (Kaggle). This project demonstrates the ability to handle massive, multi-file datasets and convert complex time-series forecasts into actionable business logic.

### 🚀 Key Features
*   **Real-World Integration**: Processes millions of rows covering 33 product families and multiple stores.
*   **Exogenous Variables**: Incorporates **Oil Prices** (Macroeconomic signal) and **National Holiday** patterns into the forecast.
*   **Advanced ML**: Uses XGBoost with categorical Label Encoding and Promo-signal processing.
*   **Operational Excellence**: Calculates Safety Stock and Reorder Points (ROP) to prevent stock-outs.

---

## 🏗️ Project Architecture
```text
[ Data Ingestion ] -> [ Merging (Oil + Holidays + Sales) ] -> [ Preprocessing ]
                                                                     |
                                                                     v
[ ML Forecasting (XGBoost) ] <- [ Optimization Logic (Safety Stock, ROP) ]
                                          |
                                          v
[ Actionable Dashboard Charts ] <- [ Automated Inventory Recommendations ]
```

---

## 🛠️ Tech Stack
*   **Language**: Python 3.10
*   **Data Analysis**: Pandas, NumPy
*   **Machine Learning**: XGBoost, Scikit-learn
*   **Visualization**: Matplotlib, Seaborn

---

## 🚀 How to Run

1.  **Clone the Repository**:
    ```bash
    git clone https://github.com/yourusername/retail-inventory-optimization.git
    cd retail-inventory-optimization
    ```

2.  **Dataset Setup**:
    Place the following Kaggle files in the `/data` folder:
    - `train.csv`, `stores.csv`, `oil.csv`, `holidays_events.csv`

3.  **Execute the Pipeline**:
    ```bash
    python main.py
    ```

---

## 📊 Sample Results

### 1. Real-World Demand Forecasting
The system captures promotion-driven peaks and seasonal dips across families like `GROCERY` and `BEVERAGES`.
![Forecast vs Actual](outputs/forecast_vs_actual.png)

### 2. Operational Analytics
Detailed inventory metrics per family, allowing for specific stock-buffer strategies based on item volatility.
![Inventory Metrics](outputs/inventory_metrics.png)

---

## 💡 Future Improvements
*   **Recursive Forecasting**: Multi-step ahead forecasting for 90-day supply chain planning.
*   **Deep Learning**: Transitioning to N-BEATS or Transformers for global time-series.
*   **Streamlit UI**: A live dashboard for warehouse managers.

---

## 👤 Author
**Your Name**
*   [LinkedIn](https://www.linkedin.com/in/yourprofile)
