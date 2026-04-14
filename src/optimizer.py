import pandas as pd
import numpy as np

def optimize_inventory(forecast_path='data/forecast_results.csv', lead_time=3, service_level=0.95):
    """
    Calculates safety stock and reorder points based on forecast demand and error.
    
    Args:
        forecast_path (str): Path to forecast results.
        lead_time (int): Days it takes for stock to arrive.
        service_level (float): Desired probability of not stocking out (e.g., 0.95 = 95%).
    """
    print(f"Optimizing inventory with Lead Time = {lead_time} days and Service Level = {service_level*100}%...")
    
    df = pd.read_csv(forecast_path)
    
    # Z-score for service level (Common values: 0.90 -> 1.28, 0.95 -> 1.645, 0.99 -> 2.33)
    # For simplicity, we use a mapping for standard service levels
    z_scores = {0.90: 1.28, 0.95: 1.645, 0.99: 2.33}
    z = z_scores.get(service_level, 1.645)
    
    # Calculate demand statistics per product
    # We use the 'Sales' (Actual) to calculate the standard deviation of demand
    recommendations = []
    
    for pid in df['Product_ID'].unique():
        prod_data = df[df['Product_ID'] == pid]
        
        avg_daily_sales = prod_data['Sales'].mean()
        std_dev_sales = prod_data['Sales'].std()
        
        # 1. Safety Stock = Z * StdDev * sqrt(LeadTime)
        safety_stock = z * std_dev_sales * np.sqrt(lead_time)
        
        # 2. Reorder Point (ROP) = (Avg Daily Sales * Lead Time) + Safety Stock
        rop = (avg_daily_sales * lead_time) + safety_stock
        
        recommendations.append({
            "Product_ID": pid,
            "Avg_Daily_Demand": round(avg_daily_sales, 2),
            "Demand_Std_Dev": round(std_dev_sales, 2),
            "Safety_Stock": int(np.ceil(safety_stock)),
            "Reorder_Point": int(np.ceil(rop)),
            "Lead_Time_Days": lead_time
        })
        
    recon_df = pd.DataFrame(recommendations)
    recon_df.to_csv('data/inventory_recommendations.csv', index=False)
    print("Inventory recommendations saved to data/inventory_recommendations.csv")
    print(recon_df)
    
    return recon_df

if __name__ == "__main__":
    optimize_inventory()
