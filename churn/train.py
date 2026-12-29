"""Run the full analysis: python -m churn.train"""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from churn import plots
from churn.data import FEATURES, ROOT, SEED, TARGET, load_data, split_data
from churn.model import (
    bootstrap_ci,
    calibration_table,
    candidates,
    cross_validate_all,
    evaluate,
    select_model,
)
from churn.policy import Assumptions, expected_profit, policy_profit
from churn.stats import charge_r_squared, odds_ratios, univariate_tests

REPORTS = ROOT / "reports"
MODEL_PATH = ROOT / "models" / "churn.joblib"


def fit_and_save(name: str, train: pd.DataFrame):
    """Fit on the training data and save with a background sample for explanations."""
    model = candidates()[name].fit(train[FEATURES], train[TARGET])
    bundle = {
        "name": name,
        "model": model,
        "background": train[FEATURES].sample(100, random_state=SEED),
    }
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    return bundle


def load_bundle() -> dict:
    """Load the saved model, first training the selected one if it is not there yet."""
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    name = json.loads((REPORTS / "metrics.json").read_text())["selected_model"]
    train, _ = split_data(load_data())
    return fit_and_save(name, train)


def compare_policies(y, p, charge) -> pd.DataFrame:
    """Profit per customer of each policy, for a range of offer success rates."""
    rows = []
    for save_rate in (0.1, 0.2, 0.3):
        a = Assumptions(save_rate=save_rate)
        targeted = (expected_profit(p, charge, a) > 0).astype(float)
        everyone = np.ones_like(targeted)

        def gain(t, e, y_, c, a=a):
            return policy_profit(t, y_, c, a) - policy_profit(e, y_, c, a)

        diff, low, high = bootstrap_ci(gain, targeted, everyone, y, charge)
        rows.append(
            {
                "save_rate": save_rate,
                "share_contacted": targeted.mean(),
                "targeted": policy_profit(targeted, y, charge, a),
                "contact_everyone": policy_profit(everyone, y, charge, a),
                "gain_vs_everyone": diff,
                "gain_ci_low": low,
                "gain_ci_high": high,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    train, test = split_data(load_data())

    # 1. Inference, on training data only
    tests, ors = univariate_tests(train), odds_ratios(train)

    # 2. Model selection, by cross-validation on training data only
    cv = cross_validate_all(train)
    name = select_model(cv)

    # 3. Final evaluation: the test set is not used in any choice above
    bundle = fit_and_save(name, train)
    y, charge = test[TARGET].to_numpy(), test["MonthlyCharges"].to_numpy()
    p = bundle["model"].predict_proba(test[FEATURES])[:, 1]
    metrics = {
        "selected_model": name,
        "n_train": len(train),
        "n_test": len(test),
        "churn_rate_test": float(y.mean()),
        "monthly_charge_r2_from_services": charge_r_squared(train),
        "test": evaluate(y, p),
    }
    # Did choosing the simpler model cost anything? Paired bootstrap on the same customers.
    rival = "Gradient boosting" if name != "Gradient boosting" else "Logistic regression"
    q = candidates()[rival].fit(train[FEATURES], train[TARGET]).predict_proba(test[FEATURES])[:, 1]
    diff, low, high = bootstrap_ci(
        lambda t, a, b: roc_auc_score(t, a) - roc_auc_score(t, b), y, p, q
    )
    metrics["roc_auc_difference"] = {
        "versus": rival, "value": diff, "ci_low": low, "ci_high": high
    }  # fmt: skip

    # 4. Decision policy
    policy = compare_policies(y, p, charge)

    tests.to_csv(REPORTS / "univariate_tests.csv", index=False)
    ors.to_csv(REPORTS / "odds_ratios.csv")
    cv.to_csv(REPORTS / "cross_validation.csv")
    policy.to_csv(REPORTS / "policy.csv", index=False)
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    plots.odds_ratio_plot(ors, REPORTS / "odds_ratios.png")
    plots.calibration_plot(calibration_table(y, p), REPORTS / "calibration.png")

    for title, table in [("Univariate tests", tests), ("Odds ratios", ors),
                         ("Cross-validation", cv), ("Policy ($/customer)", policy)]:  # fmt: skip
        print(f"\n== {title}\n{table.round(4).to_string()}")
    print("\n== Test set\n" + json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
