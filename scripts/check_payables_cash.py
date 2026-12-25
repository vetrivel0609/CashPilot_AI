from src.cashpilot.data_loader import load_data
from src.cashpilot.cash_analysis import (
    calculate_cash_as_of,
    calculate_payables_as_of,
)


tables = load_data()
as_of_date = "2026-10-31"

payables = calculate_payables_as_of(tables, as_of_date)
print(f"Payables as of {as_of_date}")
print(f"Outstanding: ₹{payables['outstanding_inr'].sum():,.2f}")
print(f"Overdue bills: {int(payables['is_overdue'].sum())}")
print(f"Vendor credits: ₹{payables['vendor_credit_inr'].sum():,.2f}")

print("\nOutstanding by aging bucket:")
print(
    payables.groupby("aging_bucket")["outstanding_inr"]
    .sum()
    .to_string()
)

cash = calculate_cash_as_of(tables, as_of_date)
reference = tables["monthly_summary"]
reference = reference.loc[
    reference["month"].dt.to_period("M") == "2026-10"
].iloc[0]

difference = abs(
    cash["closing_cash_inr"] - reference["closing_cash_inr"]
)
status = "PASS" if difference <= 0.02 else "CHECK"

print(f"\nCash position as of {as_of_date}")
for name, amount in cash.items():
    print(f"{name}: ₹{amount:,.2f}")
print(
    f"{status}: closing cash vs. monthly summary, "
    f"difference ₹{difference:.2f}"
)