"""Offline Stage 3 financial checks. No Groq requests are made."""
from unittest.mock import patch

import pandas as pd

from src.cashpilot.assistant import _cash_support, answer_question
from src.cashpilot.data_loader import load_data
from src.cashpilot.financial_queries import run_metric_query

METRICS = (
    "invoiced_revenue", "customer_collections", "supplier_bills",
    "supplier_payments", "receivables_outstanding", "overdue_receivables",
    "payables_outstanding", "overdue_payables", "cash_movements_net",
    "cash_inflows", "cash_outflows", "net_cash_change", "closing_cash",
    "operating_profit_proxy",
)
SNAPSHOTS = {
    "receivables_outstanding", "overdue_receivables",
    "payables_outstanding", "overdue_payables",
}
MONTHS = ("2025-01", "2026-08", "2026-10")


def expected_value(tables, metric, month):
    end = pd.Period(month, freq="M").end_time.normalize()

    def amount(table, date_column, cumulative=False, condition=None, signed=False):
        frame = tables[table]
        dates = frame[date_column]
        mask = dates.le(end) if cumulative else dates.dt.to_period("M").eq(pd.Period(month))
        if condition is not None:
            mask &= condition(frame)
        values = frame["amount_inr"]
        if signed:
            values = values.where(frame["direction"].eq("IN"), -values)
        return float(values.loc[mask].sum())

    if metric in SNAPSHOTS:
        receivable = metric in {"receivables_outstanding", "overdue_receivables"}
        base = tables["invoices" if receivable else "bills"]
        base_date = "invoice_date" if receivable else "bill_date"
        id_col = "invoice_id" if receivable else "bill_id"
        payments = tables["invoice_receipts" if receivable else "bill_payments"]
        payment_date = "receipt_date" if receivable else "payment_date"
        paid = payments.loc[payments[payment_date].le(end)].groupby(id_col)["amount_inr"].sum()
        issued = base.loc[base[base_date].le(end)].copy()
        balance = (issued["amount_inr"] - issued[id_col].map(paid).fillna(0).round(2)).clip(lower=0).round(2)
        if metric.startswith("overdue"):
            balance = balance.loc[issued["due_date"].lt(end)]
        return float(balance.sum())

    revenue = lambda: amount("invoices", "invoice_date")
    collections = lambda cumulative=False: amount("invoice_receipts", "receipt_date", cumulative)
    payments = lambda cumulative=False: amount("bill_payments", "payment_date", cumulative)
    movements = lambda cumulative=False: amount("cash_movements", "movement_date", cumulative, signed=True)

    if metric == "invoiced_revenue":
        return revenue()
    if metric == "customer_collections":
        return collections()
    if metric == "supplier_bills":
        return amount("bills", "bill_date")
    if metric == "supplier_payments":
        return payments()
    if metric == "cash_movements_net":
        return movements()
    if metric in {"cash_inflows", "cash_outflows"}:
        direction = "IN" if metric == "cash_inflows" else "OUT"
        return amount("cash_movements", "movement_date", condition=lambda f: f["direction"].eq(direction))
    if metric == "net_cash_change":
        return collections() - payments() + movements()
    if metric == "closing_cash":
        opening = float(tables["opening_balance"].iloc[0]["opening_cash_inr"])
        return opening + collections(True) - payments(True) + movements(True)
    if metric == "operating_profit_proxy":
        bills = amount("bills", "bill_date", condition=lambda f: f["cost_type"].isin(["direct", "overhead"]))
        expenses = amount("cash_movements", "movement_date", condition=lambda f:
                          f["profit_treatment"].eq("operating_expense") & f["direction"].eq("OUT"))
        return revenue() - bills - expenses
    raise ValueError(f"Unknown metric {metric}")


def main():
    tables = load_data()
    passed = failed = 0

    for month in MONTHS:
        for metric in METRICS:
            try:
                kwargs = ({"as_of_date": pd.Period(month, freq="M").end_time.strftime("%Y-%m-%d")}
                          if metric in SNAPSHOTS else {"start_month": month, "end_month": month})
                result = run_metric_query(tables, metric, **kwargs)
                actual = float(result["value_inr"].sum())
                expected = expected_value(tables, metric, month)
                if abs(actual - expected) > 0.02:
                    raise AssertionError(f"query {actual:,.2f} vs CSV {expected:,.2f}")
                print(f"PASS {month} {metric}: {actual:,.2f}")
                passed += 1
            except Exception as error:
                print(f"FAIL {month} {metric}: {type(error).__name__}: {error}")
                failed += 1

    # Check the evidence handed to the explanation step using a fixed intent.
    intent = {
        "needs_clarification": False, "metrics": ["invoiced_revenue"],
        "start_month": "2026-10", "end_month": "2026-10",
        "comparison_start_month": None, "comparison_end_month": None,
        "as_of_month": None, "filters": {}, "group_by": [], "limit": 10,
    }

    def inspect_evidence(question, evidence):
        row = evidence["analyses"][0]
        expected = expected_value(tables, "invoiced_revenue", "2026-10")
        assert row["period"]["start_month"] == "2026-10"
        assert abs(float(row["results"][0]["value_inr"]) - expected) <= 0.02
        assert "invoices.csv" in row["source_files"]
        return "Evidence received."

    try:
        with patch("src.cashpilot.assistant.interpret_question", return_value=intent), \
             patch("src.cashpilot.assistant.explain_with_evidence", side_effect=inspect_evidence):
            answer_question(tables, "October revenue", "2026-08")
        print("PASS explanation input matches CSV evidence")
        passed += 1
    except Exception as error:
        print(f"FAIL explanation evidence: {error}")
        failed += 1

    try:
        with patch("src.cashpilot.assistant.interpret_question", return_value=intent), \
             patch("src.cashpilot.assistant.explain_with_evidence", side_effect=ValueError("Unavailable")):
            result = answer_question(tables, "October revenue", "2026-08")
        assert result["evidence"]["analyses"] and result["answer"]
        print("PASS explanation failure preserves calculated evidence")
        passed += 1
    except Exception as error:
        print(f"FAIL explanation fallback: {error}")
        failed += 1

    try:
        support = _cash_support(tables, "2026-10", "2026-10")
        components = support["components_inr"]
        net = components["customer_collections"] - components["supplier_payments"] + components["cash_movements_net"]
        categories = support["cash_movements_by_category"]
        assert abs(net - expected_value(tables, "net_cash_change", "2026-10")) <= 0.02
        assert abs(sum(row["value_inr"] for row in categories) - components["cash_movements_net"]) <= 0.02
        print("PASS cash support reconciles to CSV")
        passed += 1
    except Exception as error:
        print(f"FAIL cash support: {error}")
        failed += 1
    print(f"\nPassed: {passed} | Failed: {failed}")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
