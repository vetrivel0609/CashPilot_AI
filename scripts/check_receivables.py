from src.cashpilot.data_loader import load_data
from src.cashpilot.working_capital import calculate_receivables_as_of


tables = load_data()
as_of_date = "2026-10-31"

calculated = calculate_receivables_as_of(tables, as_of_date)
snapshot = tables["receivables_aging"]

comparison = calculated.merge(
    snapshot[["invoice_id", "received_as_of_inr", "outstanding_inr"]],
    on="invoice_id",
    suffixes=("_calculated", "_snapshot"),
)

for column in ["received_as_of_inr", "outstanding_inr"]:
    difference = (
        comparison[f"{column}_calculated"]
        - comparison[f"{column}_snapshot"]
    ).abs()
    largest = difference.max()
    status = "PASS" if largest <= 0.02 else "CHECK"
    print(f"{status}: {column}, largest difference ₹{largest:.2f}")

print(f"\nReceivables as of {as_of_date}")
print(f"Outstanding: ₹{calculated['outstanding_inr'].sum():,.2f}")
print(f"Overdue invoices: {int(calculated['is_overdue'].sum())}")
print(f"Customer credits: ₹{calculated['customer_credit_inr'].sum():,.2f}")

print("\nOutstanding by aging bucket:")
print(
    calculated.groupby("aging_bucket")["outstanding_inr"]
    .sum()
    .to_string()
)