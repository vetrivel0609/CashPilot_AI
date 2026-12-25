import pandas as pd


def _monthly_sum(
    frame: pd.DataFrame,
    date_column: str,
    amount_column: str,
    result_column: str,
) -> pd.DataFrame:
    """Sum an amount column by calendar month."""
    monthly = frame.assign(
        month=frame[date_column].dt.to_period("M").astype(str)
    )
    return (
        monthly.groupby("month", as_index=False)[amount_column]
        .sum()
        .rename(columns={amount_column: result_column})
    )


def calculate_monthly_metrics(
    tables: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Calculate monthly revenue, payments, expenses, and cash movement."""
    result = tables["monthly_summary"][["month"]].copy()
    result["month"] = result["month"].dt.to_period("M").astype(str)

    def add_monthly(frame, date_col, amount_col, result_col):
        nonlocal result
        totals = _monthly_sum(frame, date_col, amount_col, result_col)
        result = result.merge(totals, on="month", how="left")

    add_monthly(
        tables["invoices"], "invoice_date", "amount_inr",
        "invoiced_revenue_inr",
    )
    add_monthly(
        tables["invoice_receipts"], "receipt_date", "amount_inr",
        "customer_collections_inr",
    )

    bills = tables["bills"]
    for cost_type, result_column in [
        ("direct", "supplier_bills_direct_inr"),
        ("overhead", "supplier_bills_overhead_inr"),
    ]:
        add_monthly(
            bills[bills["cost_type"].eq(cost_type)],
            "bill_date",
            "amount_inr",
            result_column,
        )

    add_monthly(
        tables["bill_payments"], "payment_date", "amount_inr",
        "supplier_payments_inr",
    )

    movements = tables["cash_movements"].copy()
    movements["signed_amount_inr"] = movements["amount_inr"].where(
        movements["direction"].eq("IN"),
        -movements["amount_inr"],
    )

    add_monthly(
        movements, "movement_date", "signed_amount_inr",
        "other_cash_net_inr",
    )

    operating_expenses = movements[
        movements["profit_treatment"].eq("operating_expense")
        & movements["direction"].eq("OUT")
    ]
    add_monthly(
        operating_expenses, "movement_date", "amount_inr",
        "operating_expenses_paid_inr",
    )

    value_columns = [
        column for column in result.columns if column != "month"
    ]
    result[value_columns] = result[value_columns].fillna(0)

    result["operating_profit_proxy_inr"] = (
        result["invoiced_revenue_inr"]
        - result["supplier_bills_direct_inr"]
        - result["supplier_bills_overhead_inr"]
        - result["operating_expenses_paid_inr"]
    )

    result["net_cash_change_inr"] = (
        result["customer_collections_inr"]
        - result["supplier_payments_inr"]
        + result["other_cash_net_inr"]
    )

    opening_cash = tables["opening_balance"].iloc[0]["opening_cash_inr"]
    result["closing_cash_inr"] = (
        opening_cash + result["net_cash_change_inr"].cumsum()
    )

    return result.sort_values("month").reset_index(drop=True)