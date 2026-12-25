from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

CSV_FILES = {
    "customers": "customers.csv",
    "invoices": "invoices.csv",
    "invoice_receipts": "invoice_receipts.csv",
    "vendors": "vendors.csv",
    "bills": "bills.csv",
    "bill_payments": "bill_payments.csv",
    "cash_movements": "cash_movements.csv",
    "opening_balance": "opening_balance.csv",
    "receivables_aging": "receivables_aging_asof_2026-10-31.csv",
    "monthly_summary": "monthly_financial_summary.csv",
}

DATE_COLUMNS = {
    "invoices": ["invoice_date", "due_date"],
    "invoice_receipts": ["receipt_date"],
    "bills": ["bill_date", "due_date"],
    "bill_payments": ["payment_date"],
    "cash_movements": ["movement_date"],
    "opening_balance": ["as_of_date"],
    "receivables_aging": ["invoice_date", "due_date"],
    "monthly_summary": ["month"],
}

NUMERIC_COLUMNS = {
    "customers": ["payment_terms_days"],
    "invoices": ["amount_inr"],
    "invoice_receipts": ["amount_inr"],
    "vendors": ["payment_terms_days"],
    "bills": ["amount_inr"],
    "bill_payments": ["amount_inr"],
    "cash_movements": ["amount_inr"],
    "opening_balance": ["opening_cash_inr"],
    "receivables_aging": [
        "amount_inr",
        "received_as_of_inr",
        "outstanding_inr",
        "days_past_due",
    ],
    "monthly_summary": [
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
    ],
}


def load_data() -> dict[str, pd.DataFrame]:
    """Load CSV files and validate their date and numeric columns."""
    tables = {}

    for table_name, filename in CSV_FILES.items():
        file_path = DATA_DIR / filename
        if not file_path.exists():
            raise FileNotFoundError(f"Dataset file not found: {file_path}")

        frame = pd.read_csv(file_path)

        for column in DATE_COLUMNS.get(table_name, []):
            original_values = frame[column]
            parsed_values = pd.to_datetime(original_values, errors="coerce")

            invalid = original_values.notna() & parsed_values.isna()
            if invalid.any():
                raise ValueError(
                    f"{filename} has {int(invalid.sum())} invalid values "
                    f"in date column '{column}'"
                )

            frame[column] = parsed_values

        for column in NUMERIC_COLUMNS.get(table_name, []):
            original_values = frame[column]
            parsed_values = pd.to_numeric(original_values, errors="coerce")

            invalid = original_values.notna() & parsed_values.isna()
            if invalid.any():
                raise ValueError(
                    f"{filename} has {int(invalid.sum())} invalid values "
                    f"in numeric column '{column}'"
                )

            frame[column] = parsed_values

        tables[table_name] = frame

    return tables


if __name__ == "__main__":
    loaded_tables = load_data()
    for name, frame in loaded_tables.items():
        print(f"{name}: {len(frame)} rows loaded")
    print("Date and numeric column conversion passed.")