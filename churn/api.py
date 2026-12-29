"""Prediction API: uvicorn churn.api:app"""

from functools import lru_cache
from typing import Literal

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, model_validator

from churn.model import explain
from churn.policy import Assumptions, expected_profit
from churn.train import load_bundle

YesNo = Literal["Yes", "No"]
AddOn = Literal["Yes", "No", "No internet service"]
ADD_ONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
           "StreamingTV", "StreamingMovies"]  # fmt: skip


class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenure: int = Field(ge=0, le=120, description="Months as a customer")
    MonthlyCharges: float = Field(gt=0, le=500)
    gender: Literal["Female", "Male"]
    SeniorCitizen: YesNo
    Partner: YesNo
    Dependents: YesNo
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: AddOn
    OnlineBackup: AddOn
    DeviceProtection: AddOn
    TechSupport: AddOn
    StreamingTV: AddOn
    StreamingMovies: AddOn
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal["Electronic check", "Mailed check", "Bank transfer (automatic)",
                           "Credit card (automatic)"]  # fmt: skip

    @model_validator(mode="after")
    def services_are_consistent(self):
        for name in ADD_ONS:
            if (getattr(self, name) == "No internet service") != (self.InternetService == "No"):
                raise ValueError(f"{name} does not match InternetService")
        if (self.MultipleLines == "No phone service") != (self.PhoneService == "No"):
            raise ValueError("MultipleLines does not match PhoneService")
        return self


class Prediction(BaseModel):
    churn_probability: float
    expected_profit_of_offer: float
    make_offer: bool
    top_drivers: dict[str, float]


@lru_cache
def get_bundle() -> dict:
    return load_bundle()


def score(customer: Customer, assumptions: Assumptions | None = None) -> Prediction:
    bundle = get_bundle()
    row = pd.DataFrame([customer.model_dump()])
    p = float(bundle["model"].predict_proba(row[list(bundle["background"].columns)])[0, 1])
    profit = expected_profit(p, customer.MonthlyCharges, assumptions or Assumptions())
    drivers = explain(bundle["model"], row, bundle["background"]).head(5)
    return Prediction(
        churn_probability=p,
        expected_profit_of_offer=profit,
        make_offer=profit > 0,
        top_drivers={k: float(v) for k, v in drivers.items()},
    )


app = FastAPI(title="Customer churn API")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": get_bundle()["name"]}


@app.post("/predict")
def predict(customer: Customer) -> Prediction:
    return score(customer)
