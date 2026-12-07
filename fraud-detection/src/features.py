from __future__ import annotations

import pandas as pd


def build_model_frame(transactions: pd.DataFrame, accounts: pd.DataFrame) -> pd.DataFrame:
    # Every transaction needs its account record: without it the account's
    # chargeback history is missing and the transaction would be under-scored.
    unknown = sorted(set(transactions["account_id"]) - set(accounts["account_id"]))
    if unknown:
        raise ValueError(f"Transactions reference unknown account IDs: {unknown}")

    df = transactions.merge(accounts, on="account_id", how="left")

    df["is_large_amount"] = (df["amount_usd"] >= 1000).astype(int)
    df["login_pressure"] = pd.cut(
        df["failed_logins_24h"],
        bins=[-1, 0, 2, 100],
        labels=["none", "low", "high"]
    )

    return df
