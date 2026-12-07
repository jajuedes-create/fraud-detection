from __future__ import annotations

from pathlib import Path

import pandas as pd

from features import build_model_frame
from risk_rules import label_risk, score_transaction


DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    accounts = pd.read_csv(DATA_DIR / "accounts.csv")
    transactions = pd.read_csv(DATA_DIR / "transactions.csv")
    chargebacks = pd.read_csv(DATA_DIR / "chargebacks.csv")
    return accounts, transactions, chargebacks


def score_transactions(transactions: pd.DataFrame, accounts: pd.DataFrame) -> pd.DataFrame:
    model_frame = build_model_frame(transactions, accounts)
    model_frame["risk_score"] = model_frame.apply(
        lambda row: score_transaction(row.to_dict()), axis=1
    )
    model_frame["risk_label"] = model_frame["risk_score"].apply(label_risk)
    return model_frame


RISK_LABELS = ["high", "medium", "low"]  # most to least severe
FLAGGED_LABELS = ["high", "medium"]  # labels that send a transaction for review


def add_chargeback_outcomes(scored: pd.DataFrame, chargebacks: pd.DataFrame) -> pd.DataFrame:
    """Mark which scored transactions became chargebacks, and the dollars lost.

    A transaction is fraud if it appears in the chargeback file at all, even
    when its loss amount is still blank (counted as $0 until known). A
    transaction with several chargeback records (e.g. a re-dispute) is counted
    once, using its largest recorded loss, so nothing is double counted.
    """
    per_transaction = (
        chargebacks.groupby("transaction_id", as_index=False)
        .agg(loss_amount_usd=("loss_amount_usd", "max"))
    )
    per_transaction["is_chargeback"] = 1

    outcomes = scored.merge(per_transaction, on="transaction_id", how="left")
    outcomes["is_chargeback"] = outcomes["is_chargeback"].fillna(0).astype(int)
    outcomes["loss_amount_usd"] = outcomes["loss_amount_usd"].fillna(0)
    return outcomes


def summarize_results(scored: pd.DataFrame, chargebacks: pd.DataFrame) -> pd.DataFrame:
    """One row per risk label, always in the order high, medium, low."""
    outcomes = add_chargeback_outcomes(scored, chargebacks)
    summary = outcomes.groupby("risk_label").agg(
        transactions=("transaction_id", "count"),
        total_amount_usd=("amount_usd", "sum"),
        avg_amount_usd=("amount_usd", "mean"),
        chargebacks=("is_chargeback", "sum"),
        fraud_loss_usd=("loss_amount_usd", "sum"),
    )

    # Show every label, even one with no transactions, in order of severity.
    summary = summary.reindex(RISK_LABELS).fillna(0)
    summary.index.name = "risk_label"
    summary = summary.reset_index()

    int_columns = ["transactions", "chargebacks"]
    summary[int_columns] = summary[int_columns].astype(int)
    summary["legitimate"] = summary["transactions"] - summary["chargebacks"]
    summary["chargeback_rate"] = (
        summary["chargebacks"] / summary["transactions"].where(summary["transactions"] > 0)
    ).fillna(0)
    return summary.round(2)


def summarize_alerts(scored: pd.DataFrame, chargebacks: pd.DataFrame) -> dict:
    """Headline numbers for business users: fraud caught, fraud missed, false alarms."""
    outcomes = add_chargeback_outcomes(scored, chargebacks)
    flagged = outcomes["risk_label"].isin(FLAGGED_LABELS)
    fraud = outcomes["is_chargeback"] == 1
    return {
        "flagged_transactions": int(flagged.sum()),
        "fraud_caught": int((flagged & fraud).sum()),
        "fraud_caught_usd": round(float(outcomes.loc[flagged & fraud, "loss_amount_usd"].sum()), 2),
        "fraud_missed": int((~flagged & fraud).sum()),
        "fraud_missed_usd": round(float(outcomes.loc[~flagged & fraud, "loss_amount_usd"].sum()), 2),
        "false_alarms": int((flagged & ~fraud).sum()),
    }


def main() -> None:
    accounts, transactions, chargebacks = load_inputs()
    scored = score_transactions(transactions, accounts)

    print("\nTop 10 scored transactions\n")
    print(
        scored[
            [
                "transaction_id",
                "account_id",
                "amount_usd",
                "device_risk_score",
                "is_international",
                "velocity_24h",
                "prior_chargebacks",
                "risk_score",
                "risk_label",
            ]
        ]
        .sort_values(["risk_score", "amount_usd"], ascending=[False, False])
        .head(10)
        .to_string(index=False)
    )

    print("\nRisk summary (high and medium are flagged for review)\n")
    print(summarize_results(scored, chargebacks).to_string(index=False))

    alerts = summarize_alerts(scored, chargebacks)
    print("\nFraud alert performance\n")
    print(f"Transactions flagged for review: {alerts['flagged_transactions']}")
    print(f"Fraud caught (flagged and later charged back): "
          f"{alerts['fraud_caught']} (${alerts['fraud_caught_usd']:,.2f})")
    print(f"Fraud missed (labelled low, later charged back): "
          f"{alerts['fraud_missed']} (${alerts['fraud_missed_usd']:,.2f})")
    print(f"False alarms (flagged but legitimate): {alerts['false_alarms']}")


if __name__ == "__main__":
    main()
