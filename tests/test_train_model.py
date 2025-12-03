import pandas as pd
from ml_models.model_trainer import train_model


def test_train_random_forest_smoke():
    df = pd.read_csv('assets/dataset.csv')
    model, X_test, y_test, y_pred, y_score, report = train_model(df, 'Random Forest')

    assert model is not None
    assert len(y_test) > 0
    assert hasattr(model, 'predict')
    # predictions length should match test labels
    assert len(y_pred) == len(y_test)

    # y_score may be None for some models; if present ensure its length matches
    if y_score is not None:
        assert len(y_score) == len(y_test)
