import pandas as pd
import numpy as np
import os

def preprocess_real_data(data_dir='data/'):
    """
    Ingests and merges multiple files from the Favorita dataset.
    Filters data for efficiency and engineers retail-specific features.
    """
    print("Ingesting real-world Favorita dataset...")
    
    # 1. Load Files
    train = pd.read_csv(os.path.join(data_dir, 'train.csv'), parse_dates=['date'])
    stores = pd.read_csv(os.path.join(data_dir, 'stores.csv'))
    oil = pd.read_csv(os.path.join(data_dir, 'oil.csv'), parse_dates=['date'])
    holidays = pd.read_csv(os.path.join(data_dir, 'holidays_events.csv'), parse_dates=['date'])
    
    # --- Efficiency Boost: Filter to Store 1 and a few years ---
    print("Filtering to Store #1 for optimization...")
    train = train[train['store_nbr'] == 1]
    # Keep last 1.5 years for training to stay relevant and fast
    train = train[train['date'] >= '2016-01-01']
    
    # 2. Merge Data
    print("Merging supplementary datasets (Oil, Holidays, Store info)...")
    
    # Merge Store info
    df = train.merge(stores, on='store_nbr', how='left')
    
    # Merge Oil prices (and handle missing values)
    oil['dcoilwtico'] = oil['dcoilwtico'].interpolate(method='linear').bfill().ffill()
    df = df.merge(oil, on='date', how='left')
    df['dcoilwtico'] = df['dcoilwtico'].ffill()
    
    # Merge Holidays (Binary flag)
    # Filter to national holidays for store 1
    national_holidays = holidays[holidays['locale'] == 'National']['date'].unique()
    df['is_holiday'] = df['date'].isin(national_holidays).astype(int)
    
    # 3. Feature Engineering
    print("Engineering time-series features...")
    df = df.sort_values(['family', 'date'])
    
    # Date Features
    df['Month'] = df['date'].dt.month
    df['DayOfWeek'] = df['date'].dt.dayofweek
    df['IsWeekend'] = df['DayOfWeek'].apply(lambda x: 1 if x in [5, 6] else 0)
    
    # Rename for compatibility with previous logic
    df = df.rename(columns={'family': 'Product_ID', 'sales': 'Sales', 'date': 'Date'})
    
    # Lag Features (Previous sales per family)
    for lag in [1, 7, 14]:
        df[f'Lag_{lag}'] = df.groupby('Product_ID')['Sales'].shift(lag)
        
    # Rolling Statistics
    for window in [7, 30]:
        df[f'Rolling_Mean_{window}'] = df.groupby('Product_ID')['Sales'].transform(
            lambda x: x.shift(1).rolling(window=window).mean()
        )
        
    # 4. Cleanup
    df = df.dropna()
    
    # Save processed data
    output_path = 'data/processed_sales.csv'
    df.to_csv(output_path, index=False)
    print(f"Real data processing complete. Shape: {df.shape}")
    print(f"Saved to {output_path}")
    
    return df

if __name__ == "__main__":
    preprocess_real_data()
