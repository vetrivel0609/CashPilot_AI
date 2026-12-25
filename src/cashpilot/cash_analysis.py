import pandas as pd


def calculate_payables_as_of(
    tables: dict[str, pd.DataFrame],
    as_of_date: str,
) -> pd.DataFrame:
    """Calculate supplier bill balances and aging as of a reporting date."""
    report_date = pd.Timestamp(as_of_date)

    bills = tables["bills"].loc[
        tables["bills"]["bill_date"] <= report_date
    ].copy()

    payments = tables["bill_payments"].loc[
        tables["bill_payments"]["payment_date"] <= report_date
    ]

    paid_by_bill = payments.groupby("bill_id")["amount_inr"].sum()

    bills["paid_as_of_inr"] = (
        bills["bill_id"].map(paid_by_bill).fillna(0.0).round(2)
    )
    bills["outstanding_inr"] = (
        bills["amount_inr"] - bills["paid_as_of_inr"]
    ).clip(lower=0.0).round(2)
    bills["vendor_credit_inr"] = (
        bills["paid_as_of_inr"] - bills["amount_inr"]
    ).clip(lower=0.0).round(2)

    days_past_due = (
        report_date - bills["due_date"]
    ).dt.days.clip(lower=0)

    bills["days_past_due"] = (
        days_past_due.where(bills["outstanding_inr"] > 0, 0).astype(int)
    )
    bills["is_overdue"] = (
        (bills["outstanding_inr"] > 0)
        & (bills["due_date"] < report_date)
    )

    bills["aging_bucket"] = "90+ days"
    bills.loc[bills["days_past_due"] <= 90, "aging_bucket"] = "61-90 days"
    bills.loc[bills["days_past_due"] <= 60, "aging_bucket"] = "31-60 days"
    bills.loc[bills["days_past_due"] <= 30, "aging_bucket"] = "1-30 days"
    bills.loc[
        (bills["outstanding_inr"] > 0)
        & (bills["due_date"] >= report_date),
        "aging_bucket",
    ] = "Current"
    bills.loc[bills["outstanding_inr"] == 0, "aging_bucket"] = "Paid"

    vendor_details = tables["vendors"][["vendor_id", "vendor_name"]]
    bills = bills.merge(vendor_details, on="vendor_id", how="left")

    return bills[
        [
            "bill_id",
            "vendor_id",
            "vendor_name",
            "bill_date",
            "due_date",
            "cost_category",
            "cost_type",
            "amount_inr",
            "paid_as_of_inr",
            "outstanding_inr",
            "vendor_credit_inr",
            "days_past_due",
            "aging_bucket",
            "is_overdue",
        ]
    ]


def calculate_cash_as_of(
    tables: dict[str, pd.DataFrame],
    as_of_date: str,
) -> dict[str, float]:
    """Reconstruct cash from the opening balance and dated cash transactions."""
    report_date = pd.Timestamp(as_of_date)
    opening = tables["opening_balance"].iloc[0]

    if report_date < opening["as_of_date"]:
        raise ValueError("Reporting date is before the opening cash balance.")

    receipts = tables["invoice_receipts"]
    receipts = receipts.loc[receipts["receipt_date"] <= report_date]
    collections = receipts["amount_inr"].sum()

    payments = tables["bill_payments"]
    payments = payments.loc[payments["payment_date"] <= report_date]
    supplier_payments = payments["amount_inr"].sum()

    movements = tables["cash_movements"]
    movements = movements.loc[movements["movement_date"] <= report_date]

    if not movements["direction"].isin(["IN", "OUT"]).all():
        raise ValueError("Cash movements contain an unknown direction.")

    signed_movements = movements["amount_inr"].where(
        movements["direction"].eq("IN"),
        -movements["amount_inr"],
    )
    other_cash_net = signed_movements.sum()

    opening_cash = float(opening["opening_cash_inr"])
    closing_cash = (
        opening_cash + collections - supplier_payments + other_cash_net
    )

    return {
        "opening_cash_inr": round(opening_cash, 2),
        "customer_collections_inr": round(float(collections), 2),
        "supplier_payments_inr": round(float(supplier_payments), 2),
        "other_cash_net_inr": round(float(other_cash_net), 2),
        "closing_cash_inr": round(float(closing_cash), 2),
    }