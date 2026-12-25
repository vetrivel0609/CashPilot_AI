from src.cashpilot.data_loader import load_data
from src.cashpilot.metrics import calculate_monthly_metrics


tables = load_data()
calculated = calculate_monthly_metrics(tables)

reference = tables["monthly_summary"].copy()
reference["month"] = reference["month"].dt.to_period("M").astype(str)

comparison = calculated.merge(
    reference,
    on="month",
    suffixes=("_calculated", "_source"),
)

metrics = [
    "invoiced_revenue_inr",
    "customer_collections_inr",
    "supplier_bills_direct_inr",
    "supplier_bills_overhead_inr",
    "operating_expenses_paid_inr",
    "operating_profit_proxy_inr",
    "supplier_payments_inr",
    "other_cash_net_inr",
    "net_cash_change_inr",
    "closing_cash_inr",
]

for metric in metrics:
    difference = (
        comparison[f"{metric}_calculated"]
        - comparison[f"{metric}_source"]
    ).abs()

    largest_difference = difference.max()
    status = "PASS" if largest_difference <= 0.02 else "CHECK"
    print(f"{status}: {metric}, largest difference ₹{largest_difference:.2f}")

print("\nFirst three calculated months:")
print(
    calculated[
        [
            "month",
            "invoiced_revenue_inr",
            "customer_collections_inr",
            "net_cash_change_inr",
            "closing_cash_inr",
        ]
    ].head(3).to_string(index=False)
)