import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def generate_real_visuals():
    """
    Generates charts for the portfolio project using real Favorita data.
    """
    print("Generating visualizations for real data...")
    os.makedirs('outputs', exist_ok=True)
    
    # Load data
    forecast_df = pd.read_csv('data/forecast_results.csv')
    inv_df = pd.read_csv('data/inventory_recommendations.csv')
    
    # 1. Actual vs Forecast Plot (Sample Family: BEVERAGES)
    # We pick "BEVERAGES" as it's a standard high-volume category
    sample_pid = 'BEVERAGES'
    if sample_pid not in forecast_df['Product_ID'].unique():
        sample_pid = forecast_df['Product_ID'].unique()[0]
        
    sample_data = forecast_df[forecast_df['Product_ID'] == sample_pid].tail(30)
    
    plt.figure(figsize=(12, 6))
    plt.plot(sample_data['Date'], sample_data['Sales'], label='Actual Sales', marker='o', alpha=0.7)
    plt.plot(sample_data['Date'], sample_data['Forecast'], label='Forecasted Sales', marker='x', linestyle='--')
    plt.title(f'Actual vs Forecasted Sales - {sample_pid} (Store 1, Last 30 Days)', fontsize=14)
    plt.xlabel('Date')
    plt.ylabel('Sales Units')
    plt.xticks(rotation=45)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('outputs/forecast_vs_actual.png')
    plt.close()
    
    # 2. Reorder Points & Safety Stock Chart (Top 10 Families by Demand)
    inv_df_top = inv_df.sort_values('Avg_Daily_Demand', ascending=False).head(10)
    
    plt.figure(figsize=(14, 7))
    x = inv_df_top['Product_ID']
    plt.bar(x, inv_df_top['Reorder_Point'], label='Reorder Point', color='skyblue', alpha=0.8)
    plt.bar(x, inv_df_top['Safety_Stock'], label='Safety Stock', color='orange', alpha=0.8)
    plt.title('Inventory Metrics for Top 10 Product Families (Store 1)', fontsize=14)
    plt.xlabel('Product Family')
    plt.ylabel('Units')
    plt.xticks(rotation=45, ha='right')
    plt.legend()
    plt.tight_layout()
    plt.savefig('outputs/inventory_metrics.png')
    plt.close()
    
    print("Visualizations saved to outputs/ folder.")

if __name__ == "__main__":
    generate_real_visuals()
