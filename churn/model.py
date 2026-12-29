"""Model candidates, cross-validated selection, evaluation and explanations."""

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn.data import CATEGORICAL, FEATURES, NUMERIC, SEED, TARGET


def _preprocess() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(drop="if_binary", sparse_output=False), CATEGORICAL),
        ]
    )


def candidates() -> dict[str, Pipeline]:
    """Ordered from simplest to most complex; select_model relies on this order.

    Classes are not re-weighted: that would distort the predicted probabilities,
    and the targeting policy needs them to be real probabilities.
    """
    return {
        "Baseline (churn rate)": make_pipeline(_preprocess(), DummyClassifier(strategy="prior")),
        "Logistic regression": make_pipeline(_preprocess(), LogisticRegression(max_iter=2000)),
        "Random forest": make_pipeline(
            _preprocess(),
            RandomForestClassifier(400, min_samples_leaf=10, random_state=SEED),
        ),
        "Gradient boosting": make_pipeline(
            _preprocess(),
            HistGradientBoostingClassifier(
                learning_rate=0.05, max_iter=150, max_leaf_nodes=8, random_state=SEED
            ),
        ),
    }


def cross_validate_all(train: pd.DataFrame) -> pd.DataFrame:
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    scoring = {"roc_auc": "roc_auc", "pr_auc": "average_precision", "log_loss": "neg_log_loss"}
    rows = {}
    for name, model in candidates().items():
        res = cross_validate(
            model, train[FEATURES], train[TARGET], cv=cv, scoring=scoring, n_jobs=-1
        )
        loss = -res["test_log_loss"]
        rows[name] = {
            "roc_auc": res["test_roc_auc"].mean(),
            "pr_auc": res["test_pr_auc"].mean(),
            "log_loss": loss.mean(),
            "log_loss_se": loss.std(ddof=1) / np.sqrt(len(loss)),
        }
    return pd.DataFrame(rows).T.rename_axis("model")


def select_model(cv: pd.DataFrame) -> str:
    """One-standard-error rule: the simplest model within 1 SE of the best log loss."""
    best = cv["log_loss"].idxmin()
    limit = cv.loc[best, "log_loss"] + cv.loc[best, "log_loss_se"]
    return cv.index[cv["log_loss"] <= limit][0]


def bootstrap_ci(
    metric: Callable[..., float], *arrays: np.ndarray, n_boot: int = 2000
) -> tuple[float, float, float]:
    """Point estimate and 95% percentile interval, resampling customers with replacement."""
    rng = np.random.default_rng(SEED)
    n = len(arrays[0])
    samples = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        samples.append(metric(*(a[idx] for a in arrays)))
    low, high = np.percentile(samples, [2.5, 97.5])
    return float(metric(*arrays)), float(low), float(high)


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Predicted vs observed churn in equal-sized risk groups."""
    groups = pd.qcut(p, bins, labels=False, duplicates="drop")
    d = pd.DataFrame({"group": groups, "predicted": p, "observed": y})
    return d.groupby("group").agg(
        predicted=("predicted", "mean"), observed=("observed", "mean"), n=("observed", "size")
    )


def evaluate(y: np.ndarray, p: np.ndarray) -> dict:
    metrics = {
        "roc_auc": roc_auc_score,
        "pr_auc": average_precision_score,
        "brier": brier_score_loss,
    }
    out = {}
    for name, fn in metrics.items():
        value, low, high = bootstrap_ci(fn, y, p)
        out[name] = {"value": value, "ci_low": low, "ci_high": high}
    cal = calibration_table(y, p)
    gap = (cal["predicted"] - cal["observed"]).abs()
    out["calibration_error"] = float(np.average(gap, weights=cal["n"]))
    return out


def explain(model: Pipeline, customer: pd.DataFrame, background: pd.DataFrame) -> pd.Series:
    """How much does each feature move this customer's predicted probability?

    For each feature, swap in the values of typical customers (the background sample) and
    average the prediction. The effect is the original prediction minus that average.
    This works for any model, but changes one feature at a time, so effects do not add up
    to the prediction, and linked features (such as internet service and add-ons) are
    treated as if they could vary independently.
    """
    base = model.predict_proba(customer[FEATURES])[0, 1]
    n = len(background)
    swapped = []
    for col in FEATURES:
        block = pd.concat([customer[FEATURES]] * n, ignore_index=True)
        block[col] = background[col].to_numpy()
        swapped.append(block)
    p = model.predict_proba(pd.concat(swapped, ignore_index=True))[:, 1]
    effects = pd.Series(base - p.reshape(len(FEATURES), n).mean(axis=1), index=FEATURES)
    return effects.sort_values(key=abs, ascending=False)
