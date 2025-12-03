import pandas as pd
from ml_models.model_trainer import tune_model


def test_tune_random_forest_quick():
    # quick grid small search to keep test fast
    df = pd.read_csv('assets/dataset.csv')
    param_grid = {'n_estimators': [5, 10], 'max_depth': [None, 3]}
    best_est, best_params, best_score, _ = tune_model(df, 'Random Forest', cv=2, scoring='roc_auc', param_grid=param_grid)

    assert best_est is not None
    assert isinstance(best_params, dict)
    assert isinstance(best_score, float)
