import pandas as pd
import pytest

from features import build_model_frame


ACCOUNTS = pd.DataFrame({"account_id": [1001], "prior_chargebacks": [2]})


def transactions_for(*account_ids):
    return pd.DataFrame(
        {
            "transaction_id": range(1, len(account_ids) + 1),
            "account_id": list(account_ids),
            "amount_usd": [100.0] * len(account_ids),
            "failed_logins_24h": [0] * len(account_ids),
        }
    )


def test_known_account_brings_in_account_history():
    frame = build_model_frame(transactions_for(1001), ACCOUNTS)
    assert frame.loc[0, "prior_chargebacks"] == 2


def test_unknown_account_is_rejected_not_silently_scored():
    # Without account data the transaction would lose its chargeback-history
    # points and be under-scored with no warning.
    with pytest.raises(ValueError, match="9999"):
        build_model_frame(transactions_for(1001, 9999), ACCOUNTS)
