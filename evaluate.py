from sklearn.metrics import f1_score, precision_score, recall_score, precision_recall_curve, auc
import datetime
import numpy as np

def print_header():
    print(f"Roll Number: 38 | Timestamp: {datetime.datetime.now()}")
    print("-" * 50)

def evaluate_model(model, X_test, y_test):
    """
    Evaluates the model and computes the F1 Score, Precision, Recall, and AUC-PR.
    """
    # Prediction phase based on model type
    if type(model).__name__ == "IsolationForest":
        # Isolation forest returns 1 for inliers (normal) and -1 for outliers (anomaly)
        preds = model.predict(X_test)
        y_pred = np.where(preds == -1, 1, 0) # Convert back to binary setup (0: normal, 1: anomaly)
        
        # Pseudo-probabilities derived from decision function, inverted manually
        scores = -model.decision_function(X_test)
    else:
        # Random Forest flow
        y_pred = model.predict(X_test)
        if hasattr(model, "predict_proba"):
            scores = model.predict_proba(X_test)[:, 1]
        else:
            scores = y_pred

    # Calculate individual metrics
    f1 = f1_score(y_test, y_pred, zero_division=0)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    
    # Calculate Precision-Recall AUC
    precision_curve, recall_curve, _ = precision_recall_curve(y_test, scores)
    auc_pr = auc(recall_curve, precision_curve)
    
    metrics = {
        "F1 Score": f1,
        "Precision": precision,
        "Recall": recall,
        "AUC-PR": auc_pr
    }
    
    return metrics
