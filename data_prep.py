import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
import os
import datetime

def print_header():
    print(f"Roll Number: 38 | Timestamp: {datetime.datetime.now()}")
    print("-" * 50)

def generate_synthetic_dataset(n_samples=2000):
    np.random.seed(42)
    
    # Base features
    time_hour = np.random.randint(0, 24, n_samples)
    voltage = np.random.normal(230, 5, n_samples)
    current = np.random.normal(10, 2, n_samples)
    power_consumption = (voltage * current) / 1000 + np.random.normal(0, 0.1, n_samples)
    energy_usage = power_consumption * 1 # Assuming 1-hour interval
    
    # Target variable: Anomaly injection (approx 10% anomalies)
    anomaly = np.random.choice([0, 1], size=n_samples, p=[0.9, 0.1])
    
    mask = anomaly == 1
    # Modify current and power consumption for anomalies to simulate spikes
    current[mask] *= np.random.uniform(1.5, 3.0, sum(mask))
    power_consumption[mask] = (voltage[mask] * current[mask]) / 1000 + np.random.normal(0, 0.1, sum(mask))
    energy_usage[mask] = power_consumption[mask] * 1
    
    df = pd.DataFrame({
        'Time_Hour': time_hour,
        'Voltage': voltage,
        'Current': current,
        'Power_Consumption': power_consumption,
        'Energy_Usage': energy_usage,
        'Anomaly': anomaly
    })
    
    return df

def generate_eda_plots(df, output_dir="outputs"):
    os.makedirs(output_dir, exist_ok=True)
    
    # Plot 1: Normal vs Anomaly count plot
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x='Anomaly', palette='viridis')
    plt.title("Normal (0) vs Anomaly (1) Count")
    plt.savefig(os.path.join(output_dir, "anomaly_count.png"))
    plt.close()
    
    # Plot 2: Power Consumption over time (subset to 100 observations to see variations)
    plt.figure(figsize=(10, 4))
    plt.plot(df['Power_Consumption'].values[:100], marker='o', linestyle='-', color='b')
    plt.title("Power Consumption Over Time (Subset)")
    plt.xlabel("Time Index")
    plt.ylabel("Power Consumption (kW)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "power_consumption_time.png"))
    plt.close()
    
    # Plot 3: Correlation heatmap
    plt.figure(figsize=(8, 6))
    correlation_matrix = df.corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "correlation_heatmap.png"))
    plt.close()
    
    print(f"EDA plots generated and saved to '{output_dir}/' directory.")

def main():
    print_header()
    
    # Create directories
    os.makedirs("data", exist_ok=True)
    
    print("Generating synthetic smart meter data...")
    df = generate_synthetic_dataset(n_samples=2500)
    
    print("Running Exploratory Data Analysis (EDA)...")
    generate_eda_plots(df, output_dir="outputs")
    
    print("Splitting data into train and test sets...")
    X = df.drop(columns=['Anomaly'])
    y = df['Anomaly']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Save datasets
    train_df = pd.concat([X_train, y_train], axis=1)
    test_df = pd.concat([X_test, y_test], axis=1)
    
    train_df.to_csv("data/train.csv", index=False)
    test_df.to_csv("data/test.csv", index=False)
    print("Data preparation complete. Saved 'data/train.csv' and 'data/test.csv'.")

if __name__ == "__main__":
    main()
