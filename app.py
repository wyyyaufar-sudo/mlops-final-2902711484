from contextlib import asynccontextmanager
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

MODEL_PATH = "model.joblib"
state = {}


class PredictRequest(BaseModel):
    air_temp_k: float
    process_temp_k: float
    rotational_speed_rpm: float
    torque_nm: float
    tool_wear_min: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = joblib.load(MODEL_PATH)
    yield
    state.clear()


app = FastAPI(lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(payload: PredictRequest):
    model = state["model"]
    df_input = pd.DataFrame([payload.model_dump()])

    pred = int(model.predict(df_input)[0])
    prob_failure = float(model.predict_proba(df_input)[0][1])

    return {
        "prediction": pred,
        "failure_probability": prob_failure,
    }
