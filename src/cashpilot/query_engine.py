import pandas as pd

from .metrics import calculate_monthly_metrics
from .working_capital import calculate_receivables_as_of


def _select_months(
    tables: dict[str, pd.DataFrame],
    start_month: str,
    end_month: str,
) -> pd.DataFrame:
    """Return calculated monthly metrics for an inclusive month range."""
    start = pd.Period(start_month, freq="M")
    end = pd.Period(end_month, freq="M")

    if end < start:
        raise ValueError("End month must be the same as or after start month.")

    monthly = calculate_monthly_metrics(tables)
    periods = pd.PeriodIndex(monthly["month"], freq="M")
    selected = monthly.loc[(periods >= start) & (periods <= end)].copy()

    if selected.empty:
        raise ValueError("No data found for the requested month range.")

    return selected


def top_overdue_customers(
    tables: dict[str, pd.DataFrame],
    as_of_date: str,
    limit: int = 10,
) -> pd.DataFrame:
    """Rank customers by their overdue invoice balance."""
    if limit < 1:
        raise ValueError("Limit must be at least 1.")

    receivables = calculate_receivables_as_of(tables, as_of_date)
    overdue = receivables.loc[
        receivables["is_overdue"] & (receivables["outstanding_inr"] > 0)
    ]

    return (
        overdue.groupby(
            ["customer_id", "customer_name", "region"],
            as_index=False,
        )
        .agg(
            overdue_invoice_count=("invoice_id", "nunique"),
            overdue_balance_inr=("outstanding_inr", "sum"),
            oldest_days_past_due=("days_past_due", "max"),
        )
        .sort_values("overdue_balance_inr", ascending=False)
        .head(limit)
        .reset_index(drop=True)
    )


def collections_trend(
    tables: dict[str, pd.DataFrame],
    start_month: str,
    end_month: str,
) -> pd.DataFrame:
    """Show customer collections for an inclusive month range."""
    selected = _select_months(tables, start_month, end_month)
    return selected[["month", "customer_collections_inr"]]


def cash_and_revenue_trend(
    tables: dict[str, pd.DataFrame],
    start_month: str,
    end_month: str,
) -> pd.DataFrame:
    """Return figures for investigating cash and revenue changes."""
    selected = _select_months(tables, start_month, end_month)
    columns = [
        "month",
        "invoiced_revenue_inr",
        "customer_collections_inr",
        "supplier_payments_inr",
        "other_cash_net_inr",
        "net_cash_change_inr",
        "closing_cash_inr",
    ]
    return selected[columns]