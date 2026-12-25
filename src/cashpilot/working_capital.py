import pandas as pd


def calculate_receivables_as_of(
    tables: dict[str, pd.DataFrame],
    as_of_date: str,
) -> pd.DataFrame:
    """Calculate invoice balances and aging as of a reporting date."""
    report_date = pd.Timestamp(as_of_date)

    # Include only invoices issued on or before the reporting date.
    invoices = tables["invoices"].loc[
        tables["invoices"]["invoice_date"] <= report_date
    ].copy()

    # Count only receipts received on or before the reporting date.
    receipts = tables["invoice_receipts"].loc[
        tables["invoice_receipts"]["receipt_date"] <= report_date
    ]

    received_by_invoice = receipts.groupby("invoice_id")["amount_inr"].sum()

    invoices["received_as_of_inr"] = (
        invoices["invoice_id"]
        .map(received_by_invoice)
        .fillna(0.0)
        .round(2)
    )

    invoices["outstanding_inr"] = (
        invoices["amount_inr"] - invoices["received_as_of_inr"]
    ).clip(lower=0.0).round(2)

    invoices["customer_credit_inr"] = (
        invoices["received_as_of_inr"] - invoices["amount_inr"]
    ).clip(lower=0.0).round(2)

    # Days past due only apply to invoices with an outstanding balance.
    days_past_due = (
        report_date - invoices["due_date"]
    ).dt.days.clip(lower=0)

    invoices["days_past_due"] = (
        days_past_due
        .where(invoices["outstanding_inr"] > 0, 0)
        .astype(int)
    )

    invoices["is_overdue"] = (
        (invoices["outstanding_inr"] > 0)
        & (invoices["due_date"] < report_date)
    )

    # Assign an aging category to each invoice.
    invoices["aging_bucket"] = "90+ days"
    invoices.loc[
        invoices["days_past_due"] <= 90, "aging_bucket"
    ] = "61-90 days"
    invoices.loc[
        invoices["days_past_due"] <= 60, "aging_bucket"
    ] = "31-60 days"
    invoices.loc[
        invoices["days_past_due"] <= 30, "aging_bucket"
    ] = "1-30 days"
    invoices.loc[
        (invoices["outstanding_inr"] > 0)
        & (invoices["due_date"] >= report_date),
        "aging_bucket",
    ] = "Current"
    invoices.loc[
        invoices["outstanding_inr"] == 0, "aging_bucket"
    ] = "Paid"

    # Add customer names and regions for dashboard grouping.
    customer_details = tables["customers"][
        ["customer_id", "customer_name", "region"]
    ]
    invoices = invoices.merge(
        customer_details,
        on="customer_id",
        how="left",
    )

    return invoices[
        [
            "invoice_id",
            "customer_id",
            "customer_name",
            "region",
            "invoice_date",
            "due_date",
            "amount_inr",
            "received_as_of_inr",
            "outstanding_inr",
            "customer_credit_inr",
            "days_past_due",
            "aging_bucket",
            "is_overdue",
        ]
    ]