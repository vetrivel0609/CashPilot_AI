from src.cashpilot.data_loader import load_data
from src.cashpilot.financial_queries import run_metric_query


tables = load_data()
report_date = "2026-10-31"


def show(title, **query):
    print(f"\n{title}")
    print(run_metric_query(tables, **query).to_string(index=False))


show(
    "October invoiced revenue by region",
    metric="invoiced_revenue",
    start_month="2026-10",
    end_month="2026-10",
    group_by=["region"],
)

show(
    "October customer collections by region",
    metric="customer_collections",
    start_month="2026-10",
    end_month="2026-10",
    group_by=["region"],
)

show(
    "Overdue receivables by region",
    metric="overdue_receivables",
    as_of_date=report_date,
    group_by=["region"],
)

show(
    "October supplier payments by vendor",
    metric="supplier_payments",
    start_month="2026-10",
    end_month="2026-10",
    group_by=["vendor"],
)

show(
    "Overdue payables by aging bucket",
    metric="overdue_payables",
    as_of_date=report_date,
    group_by=["aging_bucket"],
)

show(
    "October supplier cash outflows by category",
    metric="cash_outflows",
    start_month="2026-10",
    end_month="2026-10",
    group_by=["cash_category"],
)

show(
    "October operating-profit proxy",
    metric="operating_profit_proxy",
    start_month="2026-10",
    end_month="2026-10",
    group_by=["month"],
)