from src.cashpilot.data_loader import load_data
from src.cashpilot.query_engine import (
    cash_and_revenue_trend,
    collections_trend,
    top_overdue_customers,
)


tables = load_data()

print("Top overdue customers as of 2026-10-31:")
print(
    top_overdue_customers(tables, "2026-10-31")
    .to_string(index=False)
)

print("\nCollections for August-October 2026:")
print(
    collections_trend(tables, "2026-08", "2026-10")
    .to_string(index=False)
)

print("\nCash and revenue for August-October 2026:")
print(
    cash_and_revenue_trend(tables, "2026-08", "2026-10")
    .to_string(index=False)
)