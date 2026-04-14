import os
import sys
from src.engine import preprocess_real_data
from src.model import train_real_forecaster
from src.optimizer import optimize_inventory
from src.visualizer import generate_real_visuals

def main():
    """
    Main orchestrator for the Retail Sales Forecasting & Inventory Optimization System.
    Uses real-world Favorita Store Sales data.
    """
    print("="*60)
    print("RETAIL SALES FORECASTING & INVENTORY OPTIMIZATION SYSTEM (REAL DATA)")
    print("="*60)
    
    # Check if data exists
    required_files = ['train.csv', 'stores.csv', 'oil.csv', 'holidays_events.csv']
    missing_files = [f for f in required_files if not os.path.exists(os.path.join('data', f))]
    
    if missing_files:
        print(f"\n❌ Error: Missing data files in /data folder: {missing_files}")
        print("Please place the Favorita dataset CSVs in the /data directory.")
        return

    # 1. Preprocessing & Feature Engineering
    print("\nStep 1: Running Real-World Data Engineering...")
    preprocess_real_data()
    
    # 2. Model Training & Forecasting
    print("\nStep 2: Training Forecasting Model (XGBoost)...")
    train_real_forecaster()
    
    # 3. Inventory Optimization
    print("\nStep 3: Running Inventory Optimization Logic...")
    optimize_inventory()
    
    # 4. Visualization
    print("\nStep 4: Generating System Visuals...")
    generate_real_visuals()
    
    print("\n" + "="*60)
    print("SYSTEM RUN COMPLETE!")
    print("All results saved in /data and /outputs folders.")
    print("="*60)

if __name__ == "__main__":
    main()
