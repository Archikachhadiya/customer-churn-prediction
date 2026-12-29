"""Statistical inference: which factors are associated with churn, and how strongly?"""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.linear_model import LinearRegression
from statsmodels.stats.multitest import multipletests

from churn.data import CATEGORICAL, NUMERIC, TARGET

# MonthlyCharges is excluded: it is a near-deterministic function of the services bought
# (see charge_r_squared), so its coefficient could not be separated from theirs.
LOGIT_FORMULA = (
    "Churn ~ tenure_years + C(Contract) + C(InternetService) + C(OnlineSecurity_yes)"
    " + C(TechSupport_yes) + C(StreamingTV_yes) + C(StreamingMovies_yes)"
    " + C(PaperlessBilling) + C(electronic_check) + C(SeniorCitizen) + C(Dependents)"
)


def cramers_v(table: pd.DataFrame) -> float:
    """Effect size for a contingency table: 0 = no association, 1 = perfect."""
    chi2 = stats.chi2_contingency(table, correction=False).statistic
    return float(np.sqrt(chi2 / (table.to_numpy().sum() * (min(table.shape) - 1))))


def univariate_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Test every feature against churn, with Holm correction for multiple testing."""
    rows = []
    for col in CATEGORICAL:
        table = pd.crosstab(df[col], df[TARGET])
        p = stats.chi2_contingency(table, correction=False).pvalue
        rows.append((col, "chi-squared", "Cramer's V", cramers_v(table), p))
    for col in NUMERIC:
        churned, stayed = df.loc[df[TARGET] == 1, col], df.loc[df[TARGET] == 0, col]
        u, p = stats.mannwhitneyu(churned, stayed)
        # Rank-biserial correlation: positive means churners tend to have higher values.
        effect = 2 * u / (len(churned) * len(stayed)) - 1
        rows.append((col, "Mann-Whitney U", "rank-biserial r", effect, p))
    out = pd.DataFrame(rows, columns=["feature", "test", "effect_measure", "effect_size", "p"])
    out["p_holm"] = multipletests(out["p"], method="holm")[1]
    out["significant"] = out["p_holm"] < 0.05
    return out.sort_values("effect_size", key=abs, ascending=False, ignore_index=True)


def odds_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Adjusted odds ratios with 95% confidence intervals from a logistic regression."""
    d = df.copy()
    d["tenure_years"] = d["tenure"] / 12
    for col in ["OnlineSecurity", "TechSupport", "StreamingTV", "StreamingMovies"]:
        d[f"{col}_yes"] = (d[col] == "Yes").astype(int)
    d["electronic_check"] = (d["PaymentMethod"] == "Electronic check").astype(int)
    fit = smf.logit(LOGIT_FORMULA, data=d).fit(disp=False)
    ci = np.exp(fit.conf_int())
    out = pd.DataFrame(
        {"odds_ratio": np.exp(fit.params), "ci_low": ci[0], "ci_high": ci[1], "p": fit.pvalues}
    ).drop("Intercept")
    labels = {
        "tenure_years": "Tenure (per extra year)",
        "C(Contract)[T.One year]": "One-year contract (vs monthly)",
        "C(Contract)[T.Two year]": "Two-year contract (vs monthly)",
        "C(InternetService)[T.Fiber optic]": "Fiber internet (vs DSL)",
        "C(InternetService)[T.No]": "No internet (vs DSL)",
        "C(OnlineSecurity_yes)[T.1]": "Has online security",
        "C(TechSupport_yes)[T.1]": "Has tech support",
        "C(StreamingTV_yes)[T.1]": "Has streaming TV",
        "C(StreamingMovies_yes)[T.1]": "Has streaming movies",
        "C(PaperlessBilling)[T.Yes]": "Paperless billing",
        "C(electronic_check)[T.1]": "Pays by electronic check",
        "C(SeniorCitizen)[T.Yes]": "Senior citizen",
        "C(Dependents)[T.Yes]": "Has dependents",
    }
    out.index = [labels[name] for name in out.index]
    return out.rename_axis("factor").sort_values("odds_ratio", ascending=False)


def charge_r_squared(df: pd.DataFrame) -> float:
    """How much of MonthlyCharges is explained by the services a customer buys?"""
    services = ["MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
                "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]  # fmt: skip
    x, y = pd.get_dummies(df[services]), df["MonthlyCharges"]
    return float(LinearRegression().fit(x, y).score(x, y))
