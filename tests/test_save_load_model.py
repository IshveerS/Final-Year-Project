import pandas as pd
import os
import joblib
from ml_models.model_trainer import train_model


def test_save_and_load_model(tmp_path):
    df = pd.read_csv('assets/dataset.csv')
    model, _, _, _, _, _ = train_model(df, 'Random Forest')
    path = tmp_path / 'rf.joblib'
    joblib.dump(model, str(path))
    assert os.path.exists(str(path))
    loaded = joblib.load(str(path))
    assert hasattr(loaded, 'predict')
