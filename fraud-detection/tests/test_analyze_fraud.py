import pandas as pd

from analyze_fraud import summarize_alerts, summarize_results


# Four scored transactions: no "medium" label at all, one caught fraud (1),
# one missed fraud (4) and one false alarm (2).
SCORED = pd.DataFrame(
    {
        "transaction_id": [1, 2, 3, 4],
        "amount_usd": [1000.0, 500.0, 20.0, 80.0],
        "risk_label": ["high", "high", "low", "low"],
    }
)
CHARGEBACKS = pd.DataFrame(
    {"transaction_id": [1, 4], "loss_amount_usd": [1000.0, 80.0]}
)


def test_summary_lists_all_labels_in_severity_order():
    summary = summarize_results(SCORED, CHARGEBACKS)
    assert summary["risk_label"].tolist() == ["high", "medium", "low"]


def test_summary_shows_empty_label_as_zeros():
    medium = summarize_results(SCORED, CHARGEBACKS).set_index("risk_label").loc["medium"]
    assert medium["transactions"] == 0
    assert medium["fraud_loss_usd"] == 0
    assert medium["chargeback_rate"] == 0


def test_summary_reports_fraud_loss_dollars_and_legitimate_counts():
    summary = summarize_results(SCORED, CHARGEBACKS).set_index("risk_label")
    assert summary.loc["high", "chargebacks"] == 1
    assert summary.loc["high", "fraud_loss_usd"] == 1000.0
    assert summary.loc["high", "legitimate"] == 1
    assert summary.loc["low", "fraud_loss_usd"] == 80.0


def test_alerts_count_caught_missed_and_false_alarms():
    assert summarize_alerts(SCORED, CHARGEBACKS) == {
        "flagged_transactions": 2,
        "fraud_caught": 1,
        "fraud_caught_usd": 1000.0,
        "fraud_missed": 1,
        "fraud_missed_usd": 80.0,
        "false_alarms": 1,
    }


def test_duplicate_chargeback_records_count_once():
    # Transaction 1 has two chargeback records (e.g. a dispute and a re-dispute).
    duplicated = pd.DataFrame(
        {"transaction_id": [1, 1, 4], "loss_amount_usd": [1000.0, 1000.0, 80.0]}
    )
    summary = summarize_results(SCORED, duplicated).set_index("risk_label")
    assert summary["transactions"].sum() == len(SCORED)
    assert summary.loc["high", "transactions"] == 2
    assert summary.loc["high", "total_amount_usd"] == 1500.0
    assert summary.loc["high", "chargebacks"] == 1
    assert summary.loc["high", "fraud_loss_usd"] == 1000.0
    assert summarize_alerts(SCORED, duplicated)["fraud_caught_usd"] == 1000.0


def test_chargeback_with_blank_loss_still_counts_as_fraud():
    # The loss amount for transaction 1 is not known yet.
    blank_loss = pd.DataFrame(
        {"transaction_id": [1, 4], "loss_amount_usd": [None, 80.0]}
    )
    alerts = summarize_alerts(SCORED, blank_loss)
    assert alerts["fraud_caught"] == 1
    assert alerts["false_alarms"] == 1
    assert alerts["fraud_caught_usd"] == 0.0
    summary = summarize_results(SCORED, blank_loss).set_index("risk_label")
    assert summary.loc["high", "chargebacks"] == 1
