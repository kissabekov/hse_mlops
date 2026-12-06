import os
import pickle
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field


@asynccontextmanager
async def start(app):
    path = os.getenv("MODEL_PATH", "artifacts/model.pkl")
    with open(path, "rb") as f:
        app.state.model = pickle.load(f)
    yield


app = FastAPI(title="Цена Airbnb", lifespan=start)


class Flat(BaseModel):
    model_config = ConfigDict(extra="forbid")
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    accommodates: int = Field(ge=1)
    bathrooms: float | None = Field(default=None, ge=0)
    bedrooms: float | None = Field(default=None, ge=0)
    beds: float | None = Field(default=None, ge=0)
    minimum_nights: float | None = Field(default=None, ge=1)
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(flat: Flat):
    x = pd.DataFrame([flat.model_dump()])
    pred = app.state.model.predict(x)
    return {"price": round(float(pred[0]), 2), "currency": "GBP"}
