from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
import logging
from .data_preprocessing import preprocess_data
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def train_model(df, algorithm, impute: str = 'raise', feature_selection: dict | None = None):
    """Preprocess data, train the requested algorithm and return predictions and scores.

    Returns (model, X_test, y_test, y_pred, y_score, report)
    where y_score is the probability/score for the positive class (or None if unavailable)
    and report contains basic preprocessing info.
    """
    logger.info("Starting training for algorithm: %s", algorithm)

    # Preprocess and get report
    X, y, report = preprocess_data(df, impute=impute, feature_selection=feature_selection)

    logger.info("Preprocessing report: %s", report)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Select model
    if algorithm == "Random Forest":
        model = RandomForestClassifier(n_estimators=100, random_state=42)
    elif algorithm == "Support Vector Machine":
        model = SVC(kernel="rbf", probability=True)
    elif algorithm == "Logistic Regression":
        model = LogisticRegression(max_iter=500)
    elif algorithm == "K-Nearest Neighbors":
        model = KNeighborsClassifier(n_neighbors=5)
    else:
        raise ValueError("Unknown algorithm")

    # Fit model
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)

    # Try to get probability score for positive class
    y_score = None
    try:
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_test)
            # find column index for positive label (1.0) if present, otherwise choose last
            classes = getattr(model, "classes_", None)
            if classes is not None:
                # prefer class '1' or the value 1.0
                idx = None
                for i, c in enumerate(classes):
                    try:
                        if float(c) == 1.0:
                            idx = i
                            break
                    except Exception:
                        continue
                if idx is None:
                    idx = -1
                y_score = proba[:, idx]
            else:
                y_score = proba[:, -1]
        elif hasattr(model, "decision_function"):
            y_score = model.decision_function(X_test)
    except Exception as e:
        logger.warning("Could not compute probability/score: %s", e)

    return model, X_test, y_test, y_pred, y_score, report


def tune_model(df, algorithm, cv=5, scoring='roc_auc', param_grid=None, impute: str = 'raise', feature_selection: dict | None = None):
    """Run a simple GridSearchCV for the given algorithm on the dataset.

    Returns (best_estimator, best_params, best_score, cv_results)
    """
    X, y, _ = preprocess_data(df, impute=impute, feature_selection=feature_selection)

    if algorithm == "Random Forest":
        estimator = RandomForestClassifier(random_state=42)
        default_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [None, 5, 10],
            'min_samples_split': [2, 5]
        }
    elif algorithm == "Support Vector Machine":
        estimator = SVC(probability=True)
        default_grid = {
            'C': [0.1, 1, 10],
            'kernel': ['rbf', 'linear'],
            'gamma': ['scale', 'auto']
        }
    elif algorithm == "Logistic Regression":
        estimator = LogisticRegression(max_iter=1000)
        default_grid = {
            'C': [0.01, 0.1, 1, 10],
            'penalty': ['l2']
        }
    elif algorithm == "K-Nearest Neighbors":
        estimator = KNeighborsClassifier()
        default_grid = {
            'n_neighbors': [3, 5, 7, 9],
            'weights': ['uniform', 'distance']
        }
    else:
        raise ValueError('Unknown algorithm')

    grid = param_grid if param_grid is not None else default_grid

    gs = GridSearchCV(estimator, grid, cv=cv, scoring=scoring, n_jobs=-1, verbose=0)
    gs.fit(X, y)

    return gs.best_estimator_, gs.best_params_, gs.best_score_, gs.cv_results_
