from src.cashpilot.data_loader import load_data
from src.cashpilot.financial_queries import compare_metric_periods


tables = load_data()


def show(title, **comparison):
    print(f"\n{title}")
    result = compare_metric_periods(tables, **comparison)
    print(result.to_string(index=False))


show(
    "Invoiced revenue: Q3 vs Q2 2026 by region",
    metric="invoiced_revenue",
    current_start_month="2026-07",
    current_end_month="2026-09",
    comparison_start_month="2026-04",
    comparison_end_month="2026-06",
    group_by=["region"],
)

show(
    "Customer collections: August-October vs May-July 2026 by region",
    metric="customer_collections",
    current_start_month="2026-08",
    current_end_month="2026-10",
    comparison_start_month="2026-05",
    comparison_end_month="2026-07",
    group_by=["region"],
)

show(
    "Receivables: October vs September 2026 by region",
    metric="receivables_outstanding",
    current_start_month="2026-10",
    current_end_month="2026-10",
    comparison_start_month="2026-09",
    comparison_end_month="2026-09",
    group_by=["region"],
)

show(
    "South-region invoiced revenue: October vs September 2026 by service line",
    metric="invoiced_revenue",
    current_start_month="2026-10",
    current_end_month="2026-10",
    comparison_start_month="2026-09",
    comparison_end_month="2026-09",
    filters={"region": "South"},
    group_by=["service_line"],
)