"""Interactive demo: streamlit run app.py"""

import pandas as pd
import streamlit as st

from churn.api import ADD_ONS, Customer, score
from churn.policy import Assumptions

st.set_page_config(page_title="Customer churn", layout="wide")
st.title("Will this customer leave, and is an offer worth it?")


def yes_no(box, label: str, default: bool = False) -> str:
    return "Yes" if box.checkbox(label, value=default) else "No"


with st.sidebar:
    st.header("Customer")
    tenure = st.slider("Months as a customer", 0, 72, 3)
    charge = st.slider("Monthly charge ($)", 18.0, 120.0, 85.0)
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
    payment = st.selectbox("Payment method", ["Electronic check", "Mailed check",
                           "Bank transfer (automatic)", "Credit card (automatic)"])  # fmt: skip
    names = ["Online security", "Online backup", "Device protection", "Tech support",
             "Streaming TV", "Streaming movies"]  # fmt: skip
    if internet == "No":
        add_ons = dict.fromkeys(ADD_ONS, "No internet service")
    else:
        add_ons = {key: yes_no(st, name) for key, name in zip(ADD_ONS, names, strict=True)}
    phone = yes_no(st, "Phone service", True)
    lines = yes_no(st, "Multiple phone lines") if phone == "Yes" else "No phone service"
    paperless = yes_no(st, "Paperless billing", True)
    senior = yes_no(st, "Senior citizen")
    partner = yes_no(st, "Has a partner")
    dependents = yes_no(st, "Has dependents")
    gender = st.selectbox("Gender", ["Female", "Male"])

    st.header("Offer assumptions")
    cost = st.slider("Cost of an offer ($)", 5, 200, 50)
    save_rate = st.slider("Would-be churners it keeps (%)", 5, 50, 20) / 100
    months = st.slider("Extra months a saved customer stays", 3, 36, 12)

customer = Customer(
    tenure=tenure, MonthlyCharges=charge, gender=gender, SeniorCitizen=senior, Partner=partner,
    Dependents=dependents, PhoneService=phone, MultipleLines=lines, InternetService=internet,
    Contract=contract, PaperlessBilling=paperless, PaymentMethod=payment, **add_ons,
)  # fmt: skip
result = score(customer, Assumptions(cost, save_rate, months))

left, middle, right = st.columns(3)
left.metric("Churn probability", f"{result.churn_probability:.0%}")
profit = result.expected_profit_of_offer
middle.metric("Expected profit of an offer", f"{'-' if profit < 0 else ''}${abs(profit):.0f}")
right.metric("Recommendation", "Make the offer" if result.make_offer else "Don't contact")

st.subheader("What moves this prediction most")
st.markdown("Change in churn probability vs typical customers, in percentage points")
drivers = pd.Series(result.top_drivers).mul(100).rename("Effect (percentage points)")
st.bar_chart(
    drivers,
    horizontal=True,
    sort=False,
    color="#257de0",
    height=260,
)
st.caption(
    "Effects describe the model, not cause and effect: changing a customer's contract would not "
    "necessarily change their behaviour by this much. The offer assumptions are illustrative."
)
