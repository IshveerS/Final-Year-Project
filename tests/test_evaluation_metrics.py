from ml_models.evaluation_metrics import evaluate_model


def test_evaluate_binary():
    y_true = [0, 0, 1, 1, 1]
    y_pred = [0, 1, 1, 0, 1]
    res = evaluate_model(y_true, y_pred)
    assert 'Accuracy' in res
    assert 'Precision' in res
    assert 'Recall' in res
    assert 'F1 Score' in res
    # simple sanity checks
    assert 0.0 <= res['Accuracy'] <= 1.0


def test_evaluate_multiclass():
    y_true = [0, 1, 2, 1, 2]
    y_pred = [0, 2, 1, 1, 2]
    res = evaluate_model(y_true, y_pred)
    assert 'Accuracy' in res
    assert 0.0 <= res['F1 Score'] <= 1.0
