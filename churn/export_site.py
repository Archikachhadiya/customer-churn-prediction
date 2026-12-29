"""Export the trained forest and results for the static site: python -m churn.export_site"""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from churn.data import CATEGORICAL, FEATURES, NUMERIC, ROOT, TARGET, load_data, split_data
from churn.model import calibration_table
from churn.policy import Assumptions
from churn.stats import SERVICES
from churn.train import REPORTS, load_bundle

SITE_DATA = ROOT / "docs" / "data"
LEAF = 255


def export_forest(pipeline, path: Path) -> dict:
    """Write tree nodes as flat binary arrays and return what is needed to read them.

    Nodes are stored depth-first, so a node's left child always directly follows it and
    only the right child needs storing. Layout: value (float64), right (uint16), feature (uint8).
    """
    values, rights, features, sizes = [], [], [], []
    for estimator in pipeline[-1].estimators_:
        t = estimator.tree_
        leaf = t.children_left == -1
        if not (t.children_left[~leaf] == np.flatnonzero(~leaf) + 1).all():
            raise ValueError("Tree is not stored depth-first")
        if t.node_count > 65535 or t.n_features >= LEAF:
            raise ValueError("Tree is too large for the export format")
        share = t.value[:, 0, 1] / t.value[:, 0].sum(axis=1)
        values.append(np.where(leaf, share, t.threshold))
        rights.append(np.where(leaf, 0, t.children_right))
        features.append(np.where(leaf, LEAF, t.feature))
        sizes.append(int(t.node_count))
    path.write_bytes(
        np.concatenate(values).astype("<f8").tobytes()
        + np.concatenate(rights).astype("<u2").tobytes()
        + np.concatenate(features).astype("u1").tobytes()
    )

    prep = pipeline[0]
    encoder = prep.named_transformers_["cat"]
    # One entry per model input column: [feature, category it flags]
    columns = []
    for col, cats, drop in zip(CATEGORICAL, encoder.categories_, encoder.drop_idx_, strict=True):
        columns += [[col, str(c)] for i, c in enumerate(cats) if i != drop]
    scaler = prep.named_transformers_["num"]
    return {
        "sizes": sizes,
        "numeric": [
            [c, float(m), float(s)]
            for c, m, s in zip(NUMERIC, scaler.mean_, scaler.scale_, strict=True)
        ],
        "columns": columns,
    }


def bill_model(df: pd.DataFrame) -> dict:
    """The monthly charge is set by the services bought, so the site can work it out."""
    x = pd.get_dummies(df[SERVICES], prefix_sep="=")
    fit = LinearRegression().fit(x, df["MonthlyCharges"])
    return {
        "intercept": float(fit.intercept_),
        "terms": {c: float(b) for c, b in zip(x.columns, fit.coef_, strict=True)},
    }


def main() -> None:
    SITE_DATA.mkdir(parents=True, exist_ok=True)
    train, test = split_data(load_data())
    bundle = load_bundle()
    y = test[TARGET].to_numpy()
    p = bundle["model"].predict_proba(test[FEATURES])[:, 1]
    order = np.argsort(p, kind="stable")
    cv = pd.read_csv(REPORTS / "cross_validation.csv")
    site = {
        "forest": export_forest(bundle["model"], SITE_DATA / "forest.bin"),
        "features": FEATURES,
        "background": bundle["background"].to_dict("records"),
        "bill": bill_model(train),
        "assumptions": asdict(Assumptions()),
        "customers": [[round(float(p[i]), 4), int(y[i])] for i in order],
        "calibration": calibration_table(y, p).round(4).to_dict("records"),
        "odds_ratios": pd.read_csv(REPORTS / "odds_ratios.csv").round(4).to_dict("records"),
        "models": cv.round(4).to_dict("records"),
        "metrics": json.loads((REPORTS / "metrics.json").read_text()),
    }
    (SITE_DATA / "site.json").write_text(json.dumps(site, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
