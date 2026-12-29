# Customer churn: prediction, inference and targeting

[![CI](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

Which telecom customers will leave, why, and who is worth a retention offer? This project answers
all three with statistical inference, a calibrated machine learning model, and a cost-based
decision rule, served through a REST API, an interactive website and a Streamlit app.

**[Try the live demo](https://archikachhadiya.github.io/customer-churn-prediction/)**

[![Live demo](reports/site.png)](https://archikachhadiya.github.io/customer-churn-prediction/)

## Results

Data: 7,043 customers, 26.5% of whom churned. All results below come from `python -m churn.train`.

**Prediction.** On 1,409 held-out customers (95% bootstrap intervals):

| Metric | Value | 95% CI | No-skill baseline |
|---|---|---|---|
| ROC AUC | 0.841 | 0.818 to 0.862 | 0.500 |
| PR AUC | 0.645 | 0.591 to 0.696 | 0.265 |
| Brier score (lower is better) | 0.137 | 0.127 to 0.147 | 0.195 |

**Inference.** Holding the other factors fixed, a two-year contract is associated with 75% lower
odds of churn than a monthly one (odds ratio 0.25, CI 0.17 to 0.36), and fiber internet with 2.3
times the odds of DSL (CI 1.95 to 2.75). Gender and phone service show no significant association.

![Odds ratios](reports/odds_ratios.png)

**Decision.** Contacting only customers with a positive expected profit reaches 36% of them and
earns about $19 per customer in the base, against a loss of about $4 when contacting everyone.
This rests on *assumed* offer economics ($50 cost, 20% success, 12 extra months), not measured
ones. Targeting also beats contacting everyone at 10% and 30% success
([table](reports/policy.csv)).

## Method

1. **Clean and split.** 80/20 stratified split. Tests, odds ratios and model selection use only
   the training part. `TotalCharges` is dropped because it is nearly tenure × monthly charge.
2. **Test each factor.** Chi-squared and Mann-Whitney tests with effect sizes, and Holm correction
   for running 18 tests.
3. **Estimate adjusted effects.** Logistic regression with 95% intervals. Monthly charge is left
   out because the services bought explain 99.9% of its variance.
4. **Select a model.** 10-fold cross-validation, then the *one-standard-error rule*: take the
   simplest model whose log loss is within one standard error of the best.
5. **Evaluate once** on the test set, with bootstrap intervals and a calibration check.
6. **Decide.** Make an offer when `P(churn) × success rate × revenue kept > cost`.

| Model (10-fold CV) | ROC AUC | PR AUC | Log loss |
|---|---|---|---|
| Baseline (churn rate) | 0.500 | 0.265 | 0.579 |
| Logistic regression | 0.845 | 0.662 | 0.417 |
| **Random forest** (selected) | 0.846 | 0.661 | 0.417 |
| Gradient boosting | 0.849 | 0.671 | 0.412 |

The three models are nearly tied, and logistic regression missed the selection cut-off only
narrowly. In production its simplicity could reasonably win.

Classes are not re-weighted, since that would distort the probabilities the decision rule relies
on. Predicted and observed churn differ by 2.5 percentage points on average across risk deciles:

<img src="reports/calibration.png" width="420" alt="Calibration plot">

## Run it

Needs Python 3.13.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m churn.train          # full analysis, writes reports/ and models/
python -m churn.export_site    # rebuild the website data in docs/
streamlit run app.py           # interactive demo
uvicorn churn.api:app          # REST API, docs at http://localhost:8000/docs
pytest                         # tests
```

## Layout

| Path | Contents |
|---|---|
| `churn/data.py` | Loading, cleaning, splitting |
| `churn/stats.py` | Hypothesis tests, effect sizes, odds ratios |
| `churn/model.py` | Candidates, selection, evaluation, explanations |
| `churn/policy.py` | Who to contact, and what it earns |
| `churn/api.py`, `app.py` | FastAPI service and Streamlit demo |
| `docs/` | The website; `forest.js` runs the same model in the browser |
| `churn/export_site.py` | Exports the model and results for the website |
| `churn/train.py` | Runs everything and writes `reports/` |

## Limitations

- **Association, not causation.** People who choose long contracts may already be more loyal, so
  moving someone to one might not have the effect the odds ratio suggests.
- **High risk is not the same as persuadable.** The policy assumes the offer works equally well on
  everyone. A randomised trial of the offer would be needed to measure that (uplift modelling).
- **One snapshot.** The data has no dates, so this can't test whether performance holds over time.
- **A sample dataset** published by IBM, so the results may not carry over to a real company.

## Data

[IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d), Apache 2.0
([license](data/LICENSE)). Website fonts: Bricolage Grotesque and Figtree, SIL Open Font License.
