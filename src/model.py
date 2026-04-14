import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import LabelEncoder
import os

def train_real_forecaster(data_path='data/processed_sales.csv'):
    """
    Trains an XGBoost model on the real Favorita dataset features.
    """
    print("Training the forecasting model on real data...")
    df = pd.read_csv(data_path)
    df['Date'] = pd.to_datetime(df['Date'])
    
    # 1. Label Encoding for Product_ID (Family)
    le = LabelEncoder()
    df['Product_ID_Code'] = le.fit_transform(df['Product_ID'])
    
    # Define features (Including real-world variables)
    features = [
        'Product_ID_Code', 'onpromotion', 'dcoilwtico', 'is_holiday',
        'Month', 'DayOfWeek', 'IsWeekend',
        'Lag_1', 'Lag_7', 'Lag_14',
        'Rolling_Mean_7', 'Rolling_Mean_30'
    ]
    target = 'Sales'
    
    # Split: Last 30 days of the training set as Test
    max_date = df['Date'].max()
    split_date = max_date - pd.Timedelta(days=30)
    
    train = df[df['Date'] <= split_date]
    test = df[df['Date'] > split_date]
    
    X_train, y_train = train[features], train[target]
    X_test, y_test = test[features], test[target]
    
    print(f"Training on {len(X_train)} rows. Testing on {len(X_test)} rows.")
    
    # Initialize and train XGBoost
    model = xgb.XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        random_state=42
    )
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=100
    )
    
    # Predict
    test = test.copy()
    test['Forecast'] = model.predict(X_test)
    test['Forecast'] = test['Forecast'].clip(lower=0) 
    
    # Metrics
    mae = mean_absolute_error(y_test, test['Forecast'])
    rmse = np.sqrt(mean_squared_error(y_test, test['Forecast']))
    
    print("\nModel Performance Metrics (Real Data):")
    print(f"MAE: {round(mae, 2)}")
    print(f"RMSE: {round(rmse, 2)}")
    
    # Save results
    test.to_csv('data/forecast_results.csv', index=False)
    print("Forecast results saved to data/forecast_results.csv")
    
    return model, test

if __name__ == "__main__":
    train_real_forecaster()
