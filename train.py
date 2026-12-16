import json
import os
import joblib
import pandas as pd
import wandb
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

FEATURE_RENAME_MAP = {
    "Air temperature [K]": "air_temp_k",
    "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
}
FEATURE_COLS = list(FEATURE_RENAME_MAP.values())
TARGET_COL = "Machine failure"

BEST_PARAMS = {
    "n_estimators": 300,
    "max_depth": None,
    "random_state": 42,
}

PROJECT_NAME = "machine-failure-2902711484"


def load_data(csv_path: str = "data/ai4i2020.csv"):
    df = pd.read_csv(csv_path)
    df = df.rename(columns=FEATURE_RENAME_MAP)
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]
    return train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )


def train_model(X_train, y_train):
    model = RandomForestClassifier(**BEST_PARAMS)
    model.fit(X_train, y_train)
    return model


def main():
    X_train, X_test, y_train, y_test = load_data()
    model = train_model(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1_score": float(f1_score(y_test, y_pred)),
    }

    joblib.dump(model, "model.joblib")
    with open("metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    if os.getenv("WANDB_API_KEY"):
        with wandb.init(
            project=PROJECT_NAME,
            name="ci-train-run",
            config=BEST_PARAMS,
        ) as run:
            wandb.log(metrics)
            artifact = wandb.Artifact(name="machine-failure-rf", type="model")
            artifact.add_file("model.joblib")
            run.log_artifact(artifact)

    print("Saved model.joblib and metrics.json:", metrics)


if __name__ == "__main__":
    main()
