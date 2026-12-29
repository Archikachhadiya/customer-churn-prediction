"""The browser version of the model must agree with the Python one."""

import json
import shutil
import subprocess

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline

from churn.data import FEATURES, ROOT, TARGET, load_data, split_data
from churn.export_site import bill_model, export_forest
from churn.model import _preprocess, explain

SCRIPT = """
import { readFileSync } from "node:fs";
import { Forest, monthlyBill } from "%s";
const d = JSON.parse(readFileSync(0));
const f = new Forest(d.spec, new Uint8Array(readFileSync(d.bin)).buffer);
console.log(JSON.stringify({
  p: d.rows.map((r) => f.predict(r)),
  bill: d.rows.map((r) => monthlyBill(r, d.bill)),
  effects: Object.fromEntries(f.explain(d.rows[0], d.background, d.features)),
}));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_browser_model_matches_python(tmp_path):
    train, test = split_data(load_data())
    forest = RandomForestClassifier(30, min_samples_leaf=10, random_state=0)
    model = make_pipeline(_preprocess(), forest).fit(train[FEATURES], train[TARGET])
    background, rows = train[FEATURES].head(40), test[FEATURES].head(300)
    data = {
        "spec": export_forest(model, tmp_path / "forest.bin"),
        "bin": str(tmp_path / "forest.bin"),
        "bill": bill_model(train),
        "features": FEATURES,
        "rows": rows.to_dict("records"),
        "background": background.to_dict("records"),
    }
    script = SCRIPT % (ROOT / "docs" / "forest.js").as_uri()
    done = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        input=json.dumps(data), capture_output=True, text=True, check=True,
    )  # fmt: skip
    out = json.loads(done.stdout)
    np.testing.assert_allclose(out["p"], model.predict_proba(rows)[:, 1], atol=1e-6)
    effects = explain(model, rows.head(1), background)
    np.testing.assert_allclose([out["effects"][f] for f in effects.index], effects, atol=1e-6)
    assert np.abs(np.array(out["bill"]) - rows["MonthlyCharges"]).max() < 5
