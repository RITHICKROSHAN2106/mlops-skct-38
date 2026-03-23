import pandas as pd
import mlflow
import time
import os
import joblib
import datetime
import data_prep
from train_pipeline import build_model, train_model
from evaluate import evaluate_model

def print_header():
    print(f"Roll Number: 38 | Timestamp: {datetime.datetime.now()}")
    print("-" * 50)

def main():
    print_header()
    
    # Execute data preparation script to ensure 'data/train.csv' bounds exist
    print("Initiating Pipeline: Data Preparation module run...")
    data_prep.main()
    print("\nStarting Model Training Pipeline...")
    
    # Load processed data
    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")

    X_train = train_df.drop(columns=['Anomaly'])
    y_train = train_df['Anomaly']
    X_test = test_df.drop(columns=['Anomaly'])
    y_test = test_df['Anomaly']

    mlflow.set_experiment("SKCT_38_SmartMeter")

    # Defining the 12+ experimental configurations
    models_to_run = [
        # Isolation Forest Configurations
        {"algo": "IsolationForest", "params": {"n_estimators": 50, "contamination": 0.1, "random_state": 42}},
        {"algo": "IsolationForest", "params": {"n_estimators": 100, "contamination": 0.1, "random_state": 123}},
        {"algo": "IsolationForest", "params": {"n_estimators": 200, "contamination": 0.05, "random_state": 7}},
        {"algo": "IsolationForest", "params": {"n_estimators": 50, "contamination": 0.15, "random_state": 99}},
        {"algo": "IsolationForest", "params": {"n_estimators": 150, "contamination": 0.1, "random_state": 10}},
        {"algo": "IsolationForest", "params": {"n_estimators": 300, "contamination": 0.12, "random_state": 88}},
        # Random Forest Configurations
        {"algo": "RandomForestClassifier", "params": {"n_estimators": 50, "max_depth": 5, "random_state": 42}},
        {"algo": "RandomForestClassifier", "params": {"n_estimators": 100, "max_depth": 10, "random_state": 123}},
        {"algo": "RandomForestClassifier", "params": {"n_estimators": 200, "max_depth": None, "random_state": 7}},
        {"algo": "RandomForestClassifier", "params": {"n_estimators": 50, "max_depth": 3, "random_state": 99}},
        {"algo": "RandomForestClassifier", "params": {"n_estimators": 150, "max_depth": 7, "random_state": 10}},
        {"algo": "RandomForestClassifier", "params": {"n_estimators": 300, "max_depth": 15, "random_state": 88}},
    ]

    os.makedirs("models", exist_ok=True)
    best_f1 = -1
    best_model_path = ""
    
    print("\nStarting 12+ MLflow Experiments:")

    for run_idx, experiment in enumerate(models_to_run):
        run_name = f"Run_{run_idx+1}_{experiment['algo']}"
        with mlflow.start_run(run_name=run_name):
            start_time = time.time()
            
            # --- Meta / Tag Logging ---
            mlflow.set_tag("student_name", "Student") # Placeholder if name varies
            mlflow.set_tag("roll_number", "38")
            mlflow.set_tag("dataset", "Smart Meter")
            
            algo = experiment["algo"]
            params = experiment["params"]
            
            # --- Train Pipeline ---
            model = build_model(algo, params)
            model = train_model(model, X_train, y_train)
            training_time = time.time() - start_time
            
            # --- Evaluate System ---
            metrics = evaluate_model(model, X_test, y_test)
            
            # Calculate Model Size footprint via Temporary Joblib
            temp_model_path = f"models/temp_model_{run_idx}.pkl"
            joblib.dump(model, temp_model_path)
            model_size_mb = os.path.getsize(temp_model_path) / (1024 * 1024)
            
            # Update Best Model based on tracking metric Priority
            if metrics["F1 Score"] > best_f1:
                best_f1 = metrics["F1 Score"]
                best_model_path = "models/best_model_run_38.pkl"
                joblib.dump(model, best_model_path)
                
            os.remove(temp_model_path) # cleanup temp
            
            # --- Log Params via MLflow ---
            mlflow.log_params(params)
            mlflow.log_param("Algorithm", algo)
            
            # --- Log Performance & Metadata Metrics ---
            for metric_k, metric_val in metrics.items():
                mlflow.log_metric(metric_k, metric_val)
                
            mlflow.log_metric("training_time_seconds", training_time)
            mlflow.log_metric("model_size_mb", model_size_mb)
            mlflow.log_metric("n_features", X_train.shape[1])
            mlflow.log_metric("random_seed", params.get("random_state", 0))
            
            print(f"-> Completed {run_name} | F1: {metrics['F1 Score']:.4f}")

    print("-" * 50)
    print(f"Execution Completed! Total runs: {len(models_to_run)}")
    print(f"Best Model successfully saved as '{best_model_path}' with leading F1 Score: {best_f1:.4f}")

if __name__ == "__main__":
    main()
