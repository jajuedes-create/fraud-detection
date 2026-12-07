"""Consistency checks on the input data files.

The report's metrics are only as good as these files. Each check holds on the
current data; these tests make sure it stays that way as new data arrives.
"""
import pytest

from analyze_fraud import load_inputs


@pytest.fixture(scope="module")
def inputs():
    accounts, transactions, chargebacks = load_inputs()
    return {"accounts": accounts, "transactions": transactions, "chargebacks": chargebacks}


def test_ids_are_unique(inputs):
    assert inputs["accounts"]["account_id"].is_unique
    assert inputs["transactions"]["transaction_id"].is_unique
    assert inputs["chargebacks"]["transaction_id"].is_unique


def test_every_transaction_belongs_to_a_known_account(inputs):
    assert inputs["transactions"]["account_id"].isin(inputs["accounts"]["account_id"]).all()


def test_every_chargeback_matches_a_real_transaction(inputs):
    assert inputs["chargebacks"]["transaction_id"].isin(inputs["transactions"]["transaction_id"]).all()


def test_chargeback_flag_agrees_with_chargeback_file(inputs):
    transactions = inputs["transactions"]
    flagged = set(transactions.loc[transactions["chargeback_within_60d"] == 1, "transaction_id"])
    assert flagged == set(inputs["chargebacks"]["transaction_id"])


def test_scoring_inputs_have_no_missing_values(inputs):
    scoring_columns = [
        "amount_usd", "device_risk_score", "is_international",
        "velocity_24h", "failed_logins_24h",
    ]
    assert inputs["transactions"][scoring_columns].notna().all().all()
    assert inputs["accounts"]["prior_chargebacks"].notna().all()
