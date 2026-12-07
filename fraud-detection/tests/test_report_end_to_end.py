"""Run the whole scoring and reporting pipeline on the real data files.

These tests pin the agreed report numbers and check that the report's totals
reconcile with the input files, so a change that moves any business metric
fails loudly and has to be reviewed.
"""
import pandas as pd
import pytest

from analyze_fraud import (
    RISK_LABELS,
    load_inputs,
    score_transactions,
    summarize_alerts,
    summarize_results,
)


@pytest.fixture(scope="module")
def report():
    accounts, transactions, chargebacks = load_inputs()
    scored = score_transactions(transactions, accounts)
    return {
        "transactions": transactions,
        "chargebacks": chargebacks,
        "scored": scored,
        "summary": summarize_results(scored, chargebacks).set_index("risk_label"),
        "alerts": summarize_alerts(scored, chargebacks),
    }


# --- Agreed results on the current data (change only on purpose) ---

def test_alert_performance_on_real_data(report):
    assert report["alerts"] == {
        "flagged_transactions": 11,
        "fraud_caught": 8,
        "fraud_caught_usd": 4854.98,
        "fraud_missed": 0,
        "fraud_missed_usd": 0.0,
        "false_alarms": 3,
    }


def test_risk_label_counts_on_real_data(report):
    summary = report["summary"]
    assert summary["transactions"].to_dict() == {"high": 7, "medium": 4, "low": 9}
    assert summary["chargebacks"].to_dict() == {"high": 7, "medium": 1, "low": 0}
    assert summary["fraud_loss_usd"].to_dict() == {"high": 4234.98, "medium": 620.0, "low": 0.0}


def test_every_high_risk_transaction_is_confirmed_fraud(report):
    high = report["scored"][report["scored"]["risk_label"] == "high"]
    assert set(high["transaction_id"]) <= set(report["chargebacks"]["transaction_id"])


# --- Totals must reconcile with the input files ---

def test_every_transaction_gets_exactly_one_known_label(report):
    scored = report["scored"]
    assert len(scored) == len(report["transactions"])
    assert scored["risk_label"].isin(RISK_LABELS).all()


def test_summary_transactions_and_amounts_match_input(report):
    summary, transactions = report["summary"], report["transactions"]
    assert summary["transactions"].sum() == len(transactions)
    assert summary["total_amount_usd"].sum() == pytest.approx(transactions["amount_usd"].sum())
    assert (summary["chargebacks"] + summary["legitimate"] == summary["transactions"]).all()


def test_fraud_losses_match_chargeback_file(report):
    summary, alerts, chargebacks = report["summary"], report["alerts"], report["chargebacks"]
    total_loss = chargebacks["loss_amount_usd"].sum()
    assert summary["fraud_loss_usd"].sum() == pytest.approx(total_loss)
    assert alerts["fraud_caught_usd"] + alerts["fraud_missed_usd"] == pytest.approx(total_loss)


def test_caught_plus_missed_equals_all_chargebacks(report):
    alerts, chargebacks = report["alerts"], report["chargebacks"]
    assert alerts["fraud_caught"] + alerts["fraud_missed"] == chargebacks["transaction_id"].nunique()
    assert alerts["fraud_caught"] + alerts["false_alarms"] == alerts["flagged_transactions"]
    assert report["summary"].loc[["high", "medium"], "transactions"].sum() == alerts["flagged_transactions"]
