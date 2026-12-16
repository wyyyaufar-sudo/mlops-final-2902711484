import numpy as np
from sklearn.metrics import f1_score
from train import load_data, train_model


def test_i_shape_and_features():
    X_train, X_test, y_train, y_test = load_data()
    assert len(X_train) + len(X_test) == 10000
    assert X_train.shape[1] == 5
    assert X_test.shape[1] == 5


def test_ii_no_missing_values():
    X_train, X_test, y_train, y_test = load_data()
    assert X_train.isna().sum().sum() == 0
    assert X_test.isna().sum().sum() == 0
    assert y_train.isna().sum() == 0
    assert y_test.isna().sum() == 0


def test_iii_predictions_length_and_binary():
    X_train, X_test, y_train, y_test = load_data()
    model = train_model(X_train, y_train)
    preds = model.predict(X_test)

    assert len(preds) == len(X_test)
    assert set(np.unique(preds).tolist()).issubset({0, 1})


def test_iv_f1_at_least_070():
    X_train, X_test, y_train, y_test = load_data()
    model = train_model(X_train, y_train)
    preds = model.predict(X_test)
    score = f1_score(y_test, preds)

    assert score >= 0.70, f"F1 score too low: {score:.4f}"
