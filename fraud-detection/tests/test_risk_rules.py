import pytest

from risk_rules import label_risk, score_transaction


def test_label_risk_thresholds():
    assert label_risk(10) == "low"
    assert label_risk(35) == "medium"
    assert label_risk(75) == "high"


def test_large_amount_adds_risk():
    tx = {
        "device_risk_score": 10,
        "is_international": 0,
        "amount_usd": 1200,
        "velocity_24h": 1,
        "failed_logins_24h": 0,
        "prior_chargebacks": 0,
    }
    assert score_transaction(tx) >= 25


# A quiet, low-risk transaction. Each test below changes one signal at a time,
# so it checks that single rule in isolation.
BASELINE_TX = {
    "device_risk_score": 10,
    "is_international": 0,
    "amount_usd": 50,
    "velocity_24h": 1,
    "failed_logins_24h": 0,
    "prior_chargebacks": 0,
}


def score_with(**changes):
    return score_transaction({**BASELINE_TX, **changes})


def test_baseline_transaction_scores_zero():
    assert score_with() == 0


def test_high_risk_device_adds_risk():
    assert score_with(device_risk_score=40) == 10
    assert score_with(device_risk_score=70) == 25
    assert score_with(device_risk_score=95) > score_with(device_risk_score=50)


def test_international_adds_risk():
    assert score_with(is_international=1) == 15


def test_high_velocity_adds_risk():
    assert score_with(velocity_24h=3) == 5
    assert score_with(velocity_24h=6) == 20
    assert score_with(velocity_24h=10) > score_with(velocity_24h=4)


def test_prior_chargebacks_add_risk():
    assert score_with(prior_chargebacks=1) == 5
    assert score_with(prior_chargebacks=2) == 20
    assert score_with(prior_chargebacks=3) > score_with(prior_chargebacks=1)


def test_realistic_fraud_is_labelled_high_risk():
    # Transaction 50011 from data/transactions.csv: a confirmed chargeback.
    # $1,400 crypto purchase, risky device, foreign IP, 8 transactions and
    # 7 failed logins in 24 hours, on an account with a prior chargeback.
    tx = {
        "device_risk_score": 85,
        "is_international": 1,
        "amount_usd": 1400,
        "velocity_24h": 8,
        "failed_logins_24h": 7,
        "prior_chargebacks": 1,
    }
    assert label_risk(score_transaction(tx)) == "high"


def test_routine_purchase_is_labelled_low_risk():
    # Transaction 50001: a $45 domestic grocery purchase from a trusted device.
    tx = {
        "device_risk_score": 8,
        "is_international": 0,
        "amount_usd": 45.2,
        "velocity_24h": 1,
        "failed_logins_24h": 0,
        "prior_chargebacks": 0,
    }
    assert label_risk(score_transaction(tx)) == "low"


# --- Exact cut-offs: one point either side of every threshold ---

@pytest.mark.parametrize(
    "score, expected",
    [(0, "low"), (29, "low"), (30, "medium"), (59, "medium"), (60, "high"), (100, "high")],
)
def test_label_risk_exact_cutoffs(score, expected):
    assert label_risk(score) == expected


@pytest.mark.parametrize(
    "signal, value, expected_score",
    [
        ("amount_usd", 499.99, 0),
        ("amount_usd", 500, 10),
        ("amount_usd", 999.99, 10),
        ("amount_usd", 1000, 25),
        ("device_risk_score", 39, 0),
        ("device_risk_score", 40, 10),
        ("device_risk_score", 69, 10),
        ("device_risk_score", 70, 25),
        ("velocity_24h", 2, 0),
        ("velocity_24h", 3, 5),
        ("velocity_24h", 5, 5),
        ("velocity_24h", 6, 20),
        ("failed_logins_24h", 1, 0),
        ("failed_logins_24h", 2, 10),
        ("failed_logins_24h", 4, 10),
        ("failed_logins_24h", 5, 20),
        ("prior_chargebacks", 0, 0),
        ("prior_chargebacks", 1, 5),
        ("prior_chargebacks", 2, 20),
    ],
)
def test_score_exact_cutoffs(signal, value, expected_score):
    assert score_with(**{signal: value}) == expected_score


def test_failed_logins_add_risk():
    # Repeated failed logins can signal an account takeover.
    assert score_with(failed_logins_24h=2) == 10
    assert score_with(failed_logins_24h=5) == 20
    assert score_with(failed_logins_24h=8) > score_with(failed_logins_24h=3)


def test_score_is_capped_at_100():
    # Every warning sign at its worst adds up to 125 points before the cap.
    worst_case = {
        "device_risk_score": 99,
        "is_international": 1,
        "amount_usd": 10_000,
        "velocity_24h": 20,
        "failed_logins_24h": 20,
        "prior_chargebacks": 5,
    }
    assert score_transaction(worst_case) == 100


def test_score_never_negative():
    assert score_with(amount_usd=0, device_risk_score=0, velocity_24h=0) == 0
