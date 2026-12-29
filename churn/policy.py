"""Turn churn probabilities into a decision: who is worth a retention offer?"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Assumptions:
    """Business inputs. These are illustrative assumptions, NOT estimated from the data."""

    offer_cost: float = 50.0  # cost of contacting one customer with an offer
    save_rate: float = 0.20  # share of would-be churners the offer keeps
    months_kept: float = 12.0  # extra months a saved customer stays


def expected_profit(p_churn, monthly_charge, a: Assumptions):
    """Expected profit of making the offer: P(churn) * save rate * revenue kept - cost."""
    return p_churn * a.save_rate * a.months_kept * monthly_charge - a.offer_cost


def policy_profit(contact, churned, monthly_charge, a: Assumptions) -> float:
    """Average profit per customer in the base, using who actually churned."""
    return float(np.mean(contact * expected_profit(churned, monthly_charge, a)))
