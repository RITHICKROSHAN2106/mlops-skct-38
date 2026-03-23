SMART METER ANOMALY DETECTION - MLOps PROJECT

PROJECT OVERVIEW
This project focuses on detecting abnormal energy consumption patterns using machine learning and MLOps practices. The system analyzes smart meter data to identify unusual behavior such as power theft or faulty equipment.

DATASET
The dataset contains electrical readings collected from smart meters.

Features include
Voltage
Current
Power Consumption
Time
Energy Usage

Target Variable
Anomaly
1 indicates anomaly
0 indicates normal behavior

EXPLORATORY DATA ANALYSIS
The dataset was analyzed using visualization techniques.

Plots created
Normal vs Anomaly count plot
Power consumption over time
Correlation heatmap

Key Insight
Power consumption and energy usage are the most important factors influencing anomaly detection.

MODEL BUILDING
Two machine learning models were used
Isolation Forest
Random Forest Classifier

Multiple experiments were conducted using different hyperparameters and random seeds.

MLFLOW EXPERIMENT TRACKING
Experiment Name: SKCT_38_SmartMeter

More than 12 experiments were conducted
The following metrics were logged
F1 Score
Precision
Recall
AUC-PR
Training Time
Model Size
Random Seed

The best-performing model was selected and saved using MLflow.

BEST MODEL
The Random Forest Classifier performed best with the highest F1 score and AUC-PR, making it suitable for anomaly detection in labeled datasets.

PROJECT STRUCTURE

mlops-skct-38
code
training.py
data_prep.py
train_pipeline.py
evaluate.py
pipeline_38.yml

notebooks
eda.ipynb

screenshots
mlflow.png

requirements.txt
README.md

HOW TO RUN THE PROJECT

Step 1 Install Dependencies
pip install -r requirements.txt

Step 2 Run Training
cd code
python training.py

Step 3 Start MLflow UI
mlflow ui

Open in browser
http://127.0.0.1:5000

CHALLENGES FACED
Handling imbalanced data was a major challenge, as anomalies are rare compared to normal data. This was addressed using appropriate evaluation metrics such as F1 score and precision-recall.

A NumPy compatibility error occurred due to version mismatch between libraries. This was resolved by installing a compatible NumPy version and reinstalling dependencies.

MLflow initially logged only one run, which was fixed by placing mlflow.start_run inside a loop for multiple experiments.

TECHNOLOGIES USED
Python
Scikit-learn
MLflow
Pandas
NumPy
Matplotlib
Seaborn

CONCLUSION
This project demonstrates how machine learning and MLOps practices can be used to detect anomalies in smart meter data. MLflow helps track experiments and improves reproducibility of results.
