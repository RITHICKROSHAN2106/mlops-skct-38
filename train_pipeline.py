from sklearn.ensemble import IsolationForest, RandomForestClassifier
import datetime

def print_header():
    print(f"Roll Number: 38 | Timestamp: {datetime.datetime.now()}")
    print("-" * 50)

def build_model(algo_name, params):
    """
    Initializes a model based on the algorithm name and hyperparameters.
    """
    if algo_name == "IsolationForest":
        return IsolationForest(**params)
    elif algo_name == "RandomForestClassifier":
        return RandomForestClassifier(**params)
    else:
        raise ValueError(f"Unknown algorithm '{algo_name}' specified. Supported: IsolationForest, RandomForestClassifier.")

def train_model(model, X_train, y_train=None):
    """
    Fits the provided model to the training data.
    """
    if isinstance(model, IsolationForest):
        # Isolation Forest is an unsupervised method but we fit it on the training data
        model.fit(X_train)
    else:
        # Standard supervised fitting
        model.fit(X_train, y_train)
    return model
