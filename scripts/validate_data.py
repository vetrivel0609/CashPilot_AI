from src.cashpilot.data_loader import load_data


tables = load_data()


def report(label, issue_count):
    status = "PASS" if issue_count == 0 else "CHECK"
    print(f"{status}: {label} ({issue_count} issues)")


# Check missing values in every dataset.
for table_name, frame in tables.items():
    missing_count = int(frame.isna().sum().sum())
    report(f"{table_name} has no missing values", missing_count)


# Check that each dataset's identifying key is unique.
unique_keys = {
    "customers": "customer_id",
    "invoices": "invoice_id",
    "invoice_receipts": "receipt_id",
    "vendors": "vendor_id",
    "bills": "bill_id",
    "bill_payments": "payment_id",
    "cash_movements": "movement_id",
    "opening_balance": "as_of_date",
    "receivables_aging": "invoice_id",
    "monthly_summary": "month",
}

for table_name, column in unique_keys.items():
    duplicate_count = int(tables[table_name][column].duplicated().sum())
    report(f"{table_name}.{column} is unique", duplicate_count)


# Check that child records link to an existing parent record.
foreign_keys = [
    ("invoices", "customer_id", "customers", "customer_id"),
    ("invoice_receipts", "invoice_id", "invoices", "invoice_id"),
    ("bills", "vendor_id", "vendors", "vendor_id"),
    ("bill_payments", "bill_id", "bills", "bill_id"),
]

for child, child_column, parent, parent_column in foreign_keys:
    parent_ids = set(
        tables[parent][parent_column].astype("string").str.strip()
    )
    child_ids = tables[child][child_column].astype("string").str.strip()
    orphan_count = int((~child_ids.isin(parent_ids)).sum())

    report(
        f"{child}.{child_column} links to "
        f"{parent}.{parent_column}",
        orphan_count,
    )