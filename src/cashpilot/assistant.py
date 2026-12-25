import json

import pandas as pd
from groq import APIError

from .financial_queries import (
    SNAPSHOT_METRICS,
    compare_metric_periods,
    run_metric_query,
)
from .llm_client import explain_with_evidence, interpret_question


METRIC_SOURCES = {
    "invoiced_revenue": ["invoices.csv", "customers.csv"],
    "customer_collections": [
        "invoice_receipts.csv",
        "invoices.csv",
        "customers.csv",
    ],
    "receivables_outstanding": [
        "invoices.csv",
        "invoice_receipts.csv",
        "customers.csv",
    ],
    "overdue_receivables": [
        "invoices.csv",
        "invoice_receipts.csv",
        "customers.csv",
    ],
    "supplier_bills": ["bills.csv", "vendors.csv"],
    "supplier_payments": [
        "bill_payments.csv",
        "bills.csv",
        "vendors.csv",
    ],
    "payables_outstanding": [
        "bills.csv",
        "bill_payments.csv",
        "vendors.csv",
    ],
    "overdue_payables": [
        "bills.csv",
        "bill_payments.csv",
        "vendors.csv",
    ],
    "cash_movements_net": ["cash_movements.csv"],
    "cash_inflows": ["cash_movements.csv"],
    "cash_outflows": ["cash_movements.csv"],
    "net_cash_change": [
        "invoice_receipts.csv",
        "bill_payments.csv",
        "cash_movements.csv",
    ],
    "closing_cash": [
        "opening_balance.csv",
        "invoice_receipts.csv",
        "bill_payments.csv",
        "cash_movements.csv",
    ],
    "operating_profit_proxy": [
        "invoices.csv",
        "bills.csv",
        "cash_movements.csv",
    ],
}

METRIC_BASIS = {
    "invoiced_revenue": "Invoice amounts grouped by invoice date.",
    "customer_collections": "Receipt amounts grouped by receipt date.",
    "receivables_outstanding": (
        "Invoices issued by the reporting date less linked receipts "
        "received by that date."
    ),
    "overdue_receivables": (
        "Positive invoice balances past their due date at the reporting date."
    ),
    "supplier_bills": "Supplier bill amounts grouped by bill date.",
    "supplier_payments": "Bill payment amounts grouped by payment date.",
    "payables_outstanding": (
        "Bills issued by the reporting date less linked payments made by that date."
    ),
    "overdue_payables": (
        "Positive supplier bill balances past their due date at the reporting date."
    ),
    "cash_movements_net": (
        "Cash movement inflows are positive and outflows are negative."
    ),
    "cash_inflows": "Cash movement rows with direction IN.",
    "cash_outflows": "Cash movement rows with direction OUT.",
    "net_cash_change": (
        "Customer collections minus supplier payments plus signed cash movements."
    ),
    "closing_cash": (
        "Opening cash plus cumulative net cash change through the reporting month."
    ),
    "operating_profit_proxy": (
        "Invoiced revenue less direct bills, overhead bills, and operating "
        "expenses paid. This is a simplified project measure."
    ),
}


def _records(frame: pd.DataFrame) -> list[dict]:
    """Convert a result frame to JSON-safe records; missing values become null."""
    return json.loads(frame.to_json(orient="records", date_format="iso"))


def _month_end_date(month: str) -> str:
    """Return the final calendar date in a YYYY-MM reporting month."""
    return pd.Period(month, freq="M").end_time.strftime("%Y-%m-%d")


def _cash_support(tables, start_month, end_month):
    """Calculate the components of net cash change for one period."""
    components = {}
    for metric in ("customer_collections", "supplier_payments", "cash_movements_net"):
        frame = run_metric_query(
            tables, metric, start_month=start_month, end_month=end_month
        )
        components[metric] = round(float(frame["value_inr"].sum()), 2)

    categories = run_metric_query(
        tables,
        "cash_movements_net",
        start_month=start_month,
        end_month=end_month,
        group_by=["cash_category", "direction"],
        limit=100,
    )
    return {
        "start_month": start_month,
        "end_month": end_month,
        "components_inr": components,
        "cash_movements_by_category": _records(categories.sort_values("value_inr", key=lambda values: values.abs(), ascending=False)),
        "source_files": [
            "invoice_receipts.csv", "bill_payments.csv", "cash_movements.csv"
        ],
    }


def answer_question(
    tables: dict[str, pd.DataFrame],
    question: str,
    selected_month: str,
    prior_context: dict | None = None,
) -> dict:
    """Interpret a question, calculate approved evidence, then explain it."""
    intent = interpret_question(
        question,
        selected_month,
        prior_context=prior_context,
    )

    if intent["needs_clarification"]:
        return {
            "intent": intent,
            "evidence": None,
            "result_table": None,
            "answer": intent["clarification_question"],
        }

    analyses = []
    result_frames = []

    current_start = intent["start_month"]
    current_end = intent["end_month"]
    comparison_start = intent["comparison_start_month"]
    comparison_end = intent["comparison_end_month"]
    as_of_month = intent.get("as_of_month") or selected_month
    filters = intent["filters"]
    group_by = intent["group_by"]
    limit = intent["limit"]

    for metric in intent["metrics"]:
        if comparison_start is not None:
            result_frame = compare_metric_periods(
                tables,
                metric,
                current_start_month=current_start,
                current_end_month=current_end,
                comparison_start_month=comparison_start,
                comparison_end_month=comparison_end,
                filters=filters,
                group_by=group_by,
                limit=limit,
            )

            period_info = {
                "current": {
                    "start_month": current_start,
                    "end_month": current_end,
                },
                "comparison": {
                    "start_month": comparison_start,
                    "end_month": comparison_end,
                },
            }

        elif metric in SNAPSHOT_METRICS:
            # Use the month explicitly requested in the question, if supplied.
            report_date = _month_end_date(as_of_month)

            result_frame = run_metric_query(
                tables,
                metric,
                as_of_date=report_date,
                filters=filters,
                group_by=group_by,
                limit=limit,
            )

            period_info = {
                "as_of_month": as_of_month,
                "as_of_date": report_date,
            }

        else:
            result_frame = run_metric_query(
                tables,
                metric,
                start_month=current_start,
                end_month=current_end,
                filters=filters,
                group_by=group_by,
                limit=limit,
            )

            period_info = {
                "start_month": current_start,
                "end_month": current_end,
            }

        display_frame = result_frame.copy()
        display_frame.insert(0, "metric", metric)
        result_frames.append(display_frame)

        analyses.append(
            {
                "metric": metric,
                "period": period_info,
                "filters": filters,
                "group_by": group_by,
                "calculation_basis": METRIC_BASIS[metric],
                "source_files": METRIC_SOURCES[metric],
                "results": _records(result_frame),
            }
        )

    evidence = {
        "selected_reporting_month": selected_month,
        "analyses": analyses,
        "limitations": [
            "The supplied records are synthetic.",
            "Observed trends do not establish business causes.",
            "The operating-profit proxy is simplified and is not audited profit.",
        ],
    }

    if "net_cash_change" in intent["metrics"] and not filters:
        periods = [(current_start, current_end)]
        if comparison_start is not None:
            periods.append((comparison_start, comparison_end))
        evidence["supporting_cash_analysis"] = [
            _cash_support(tables, start, end) for start, end in periods
        ]
    result_table = pd.concat(
        result_frames,
        ignore_index=True,
        sort=False,
    )

    try:
        answer = explain_with_evidence(question, evidence)
    except (APIError, ValueError, OSError):
        answer = (
            "The financial results were calculated, but the explanation "
            "is currently unavailable. Please review the results below."
        )

    return {
        "intent": intent,
        "evidence": evidence,
        "result_table": result_table,
        "answer": answer,
    }