import pandas as pd
import numpy as np
from ml_models.data_preprocessing import preprocess_data


def make_small_df():
    # create a tiny dataset with 5 rows and 3 numeric features + binary target
    data = {
        'f1': [1.0, 2.0, 3.0, 4.0, 5.0],
        'f2': [0.1, 0.2, 0.3, 0.4, 0.5],
        'f3': [10, 20, 30, 40, 50],
        'target': [0, 1, 0, 1, 1]
    }
    return pd.DataFrame(data)


def test_preprocess_basic():
    df = make_small_df()
    X, y, report = preprocess_data(df)

    # expected shapes
    assert X.shape[0] == df.shape[0]
    assert len(y) == df.shape[0]
    assert isinstance(report, dict)
    assert 'feature_names' in report
    assert report['feature_names'] == ['f1', 'f2', 'f3']
