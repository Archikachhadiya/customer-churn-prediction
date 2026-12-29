import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.metrics import roc_auc_score

from churn import api
from churn.data import FEATURES, TARGET, load_data, split_data
from churn.model import bootstrap_ci, calibration_table, candidates, explain, select_model
from churn.policy import Assumptions, expected_profit, policy_profit
from churn.stats import cramers_v, odds_ratios, univariate_tests


@pytest.fixture(scope="module")
def df():
    return load_data()


@pytest.fixture(scope="module")
def bundle(df):
    train, _ = split_data(df)
    model = candidates()["Logistic regression"].fit(train[FEATURES], train[TARGET])
    return {"name": "test", "model": model, "background": train[FEATURES].head(50)}


@pytest.fixture
def client(bundle, monkeypatch):
    monkeypatch.setattr(api, "get_bundle", lambda: bundle)
    return TestClient(api.app)


@pytest.fixture
def payload(df):
    return df[FEATURES].iloc[0].to_dict()


def test_cleaning(df):
    assert len(df) == 7043
    assert (df.loc[df["tenure"] == 0, "TotalCharges"] == 0).all()
    assert set(df[TARGET]) == {0, 1}


def test_split_is_disjoint_and_stratified(df):
    train, test = split_data(df)
    assert not set(train["customerID"]) & set(test["customerID"])
    assert train[TARGET].mean() == pytest.approx(test[TARGET].mean(), abs=0.001)


def test_cramers_v_limits():
    assert cramers_v(pd.DataFrame([[50, 0], [0, 50]])) == pytest.approx(1)
    assert cramers_v(pd.DataFrame([[25, 25], [25, 25]])) == pytest.approx(0)


def test_inference_directions(df):
    tests = univariate_tests(df).set_index("feature")
    assert tests.loc["tenure", "effect_size"] < 0  # churners have shorter tenure
    assert (tests["p_holm"] >= tests["p"]).all()
    ors = odds_ratios(df)
    assert ((ors["ci_low"] < ors["odds_ratio"]) & (ors["odds_ratio"] < ors["ci_high"])).all()
    assert ors.loc["Two-year contract (vs monthly)", "ci_high"] < 1


def test_one_standard_error_rule():
    cv = pd.DataFrame(
        {"log_loss": [0.60, 0.42, 0.41], "log_loss_se": [0.01, 0.01, 0.02]},
        index=["dummy", "simple", "complex"],
    )
    assert select_model(cv) == "simple"
    cv.loc["complex", "log_loss_se"] = 0.001
    assert select_model(cv) == "complex"


def test_bootstrap_interval_matches_theory():
    x = np.random.default_rng(0).normal(size=1000)
    value, low, high = bootstrap_ci(np.mean, x)
    assert low < value < high
    assert high - low == pytest.approx(2 * 1.96 / np.sqrt(1000), rel=0.1)


def test_calibration_table_counts_everyone():
    p = np.linspace(0.01, 0.99, 200)
    table = calibration_table((p > 0.5).astype(int), p)
    assert table["n"].sum() == 200 and len(table) == 10


def test_model_beats_chance(df, bundle):
    _, test = split_data(df)
    p = bundle["model"].predict_proba(test[FEATURES])[:, 1]
    assert roc_auc_score(test[TARGET], p) > 0.8


def test_explanation_is_zero_for_unchanged_feature(df, bundle):
    customer = df[FEATURES].iloc[[0]]
    background = bundle["background"].assign(Contract=customer["Contract"].iloc[0])
    effects = explain(bundle["model"], customer, background)
    assert set(effects.index) == set(FEATURES)
    assert effects["Contract"] == pytest.approx(0)
    assert effects.abs().max() > 0.01


def test_policy_arithmetic():
    a = Assumptions(offer_cost=50, save_rate=0.2, months_kept=12)
    assert expected_profit(0.5, 100, a) == pytest.approx(70)
    contact, churned = np.array([1, 1, 0]), np.array([1, 0, 1])
    assert policy_profit(contact, churned, np.full(3, 100), a) == pytest.approx((190 - 50) / 3)


def test_api_predicts(client, payload):
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert 0 < body["churn_probability"] < 1
    assert body["make_offer"] == (body["expected_profit_of_offer"] > 0)
    assert len(body["top_drivers"]) == 5


@pytest.mark.parametrize(
    "change", [{"tenure": -1}, {"Contract": "Weekly"}, {"InternetService": "No"}, {"extra": 1}]
)
def test_api_rejects_bad_input(client, payload, change):
    assert client.post("/predict", json=payload | change).status_code == 422
