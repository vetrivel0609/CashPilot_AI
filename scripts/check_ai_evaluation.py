import time

import pandas as pd
from groq import RateLimitError

from src.cashpilot.assistant import answer_question
from src.cashpilot.data_loader import load_data


SELECTED_MONTH = "2026-08"
REQUEST_DELAY_SECONDS = 25
MAX_ATTEMPTS = 4

CASES = [
    {
        "question": "Show invoiced revenue for October 2026.",
        "metrics": ["invoiced_revenue"],
        "start": "2026-10",
        "end": "2026-10",
        "numeric_check": "invoiced_revenue",
    },
    {
        "question": "Show customer collections for September 2026.",
        "metrics": ["customer_collections"],
        "start": "2026-09",
        "end": "2026-09",
        "numeric_check": "customer_collections",
    },
    {
        "question": "Show invoiced revenue by region in October 2026.",
        "metrics": ["invoiced_revenue"],
        "start": "2026-10",
        "end": "2026-10",
        "group_by": ["region"],
    },
    {
        "question": (
            "Compare invoiced revenue in Q3 2026 versus Q2 2026 "
            "by region."
        ),
        "metrics": ["invoiced_revenue"],
        "start": "2026-07",
        "end": "2026-09",
        "comparison_start": "2026-04",
        "comparison_end": "2026-06",
        "group_by": ["region"],
    },
    {
        "question": (
            "Show invoiced revenue for the South region "
            "in October 2026."
        ),
        "metrics": ["invoiced_revenue"],
        "start": "2026-10",
        "end": "2026-10",
        "filters": {"region": "South"},
    },
    {
        "question": "Show outstanding receivables by region as of October 2026.",
        "metrics": ["receivables_outstanding"],
        "as_of": "2026-10",
        "group_by": ["region"],
    },
    {
        "question": "Which customers have the largest overdue balances?",
        "metrics": ["overdue_receivables"],
        "as_of": "2026-08",
        "group_by": ["customer"],
    },
    {
        "question": "Show payables outstanding as of September 2026.",
        "metrics": ["payables_outstanding"],
        "as_of": "2026-09",
    },
    {
        "question": (
            "Show customer collections for each month "
            "of the last three months."
        ),
        "metrics": ["customer_collections"],
        "start": "2026-06",
        "end": "2026-08",
        "group_by": ["month"],
    },
    {
        "question": (
            "Show net cash change and invoiced revenue "
            "for October 2026."
        ),
        "metrics": ["net_cash_change", "invoiced_revenue"],
        "start": "2026-10",
        "end": "2026-10",
    },
    {
        "question": "How is the business performing?",
        "clarification": True,
    },
    {
        "question": "Show revenue for January 2027.",
        "clarification": True,
    },
    {
        "question": (
            "Show supplier payments by vendor "
            "for September 2026."
        ),
        "metrics": ["supplier_payments"],
        "start": "2026-09",
        "end": "2026-09",
        "group_by": ["vendor"],
    },
    {
        "question": (
            "Show invoiced revenue for the South region "
            "by service line in October 2026."
        ),
        "metrics": ["invoiced_revenue"],
        "start": "2026-10",
        "end": "2026-10",
        "group_by": ["service_line"],
        "filters": {"region": "South"},
    },
    {
        "question": (
            "Compare operating profit proxy in Q3 2026 "
            "with Q2 2026."
        ),
        "metrics": ["operating_profit_proxy"],
        "start": "2026-07",
        "end": "2026-09",
        "comparison_start": "2026-04",
        "comparison_end": "2026-06",
    },
]


def expected_csv_total(tables, metric, start, end):
    """Calculate an independent total from the source records."""

    if metric == "invoiced_revenue":
        frame = tables["invoices"]
        date_column = "invoice_date"

    elif metric == "customer_collections":
        frame = tables["invoice_receipts"]
        date_column = "receipt_date"

    else:
        raise ValueError(f"No independent total check for {metric}")

    dates = pd.to_datetime(frame[date_column])
    months = dates.dt.to_period("M").astype(str)

    amounts = pd.to_numeric(frame["amount_inr"], errors="raise")

    mask = months.between(start, end)

    return float(amounts.loc[mask].sum())


def get_result_with_retry(tables, question):
    """Retry requests when Groq reaches its rate limit."""

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return answer_question(
                tables,
                question,
                SELECTED_MONTH,
            )

        except RateLimitError as error:
            if attempt == MAX_ATTEMPTS:
                raise

            wait_seconds = 65

            response = getattr(error, "response", None)

            if response is not None:
                retry_after = response.headers.get("retry-after")

                if retry_after:
                    try:
                        wait_seconds = max(
                            1,
                            int(float(retry_after)) + 2,
                        )
                    except (ValueError, TypeError):
                        pass

            print(
                f"  Rate limit reached. "
                f"Waiting {wait_seconds} seconds."
            )

            time.sleep(wait_seconds)


def check_case(case, tables):
    """Evaluate one financial question."""

    result = get_result_with_retry(
        tables,
        case["question"],
    )

    intent = result.get("intent") or {}
    checks = []

    def check(label, condition):
        checks.append((label, bool(condition)))

    print("  Actual interpreted intent:")

    for key in (
        "needs_clarification",
        "metrics",
        "start_month",
        "end_month",
        "comparison_start_month",
        "comparison_end_month",
        "as_of_month",
        "filters",
        "group_by",
    ):
        print(f"    {key}: {intent.get(key)}")

    if case.get("clarification"):
        check(
            "Clarification requested",
            intent.get("needs_clarification") is True,
        )
        return checks

    check(
        "Question interpreted",
        intent.get("needs_clarification") is False,
    )

    check(
        "Correct metrics",
        set(intent.get("metrics", [])) == set(case["metrics"]),
    )

    field_map = {
        "start": "start_month",
        "end": "end_month",
        "comparison_start": "comparison_start_month",
        "comparison_end": "comparison_end_month",
        "as_of": "as_of_month",
    }

    for expected_key, actual_key in field_map.items():
        if expected_key in case:
            check(
                actual_key,
                intent.get(actual_key) == case[expected_key],
            )

    if "group_by" in case:
        check(
            "Correct grouping",
            set(case["group_by"])
            <= set(intent.get("group_by", [])),
        )

    if "filters" in case:
        actual_filters = intent.get("filters") or {}

        for key, expected_value in case["filters"].items():
            actual_value = actual_filters.get(key, "")

            check(
                f"Correct filter: {key}",
                str(actual_value).casefold()
                == str(expected_value).casefold(),
            )

    evidence = result.get("evidence") or {}
    analyses = evidence.get("analyses", [])

    check(
        "Evidence available",
        bool(analyses),
    )

    check(
        "Sources included",
        bool(analyses)
        and all(
            bool(analysis.get("source_files"))
            for analysis in analyses
        ),
    )

    check(
        "Explanation returned",
        bool(result.get("answer")),
    )

    if "numeric_check" in case:
        metric = case["numeric_check"]

        expected = expected_csv_total(
            tables,
            metric,
            case["start"],
            case["end"],
        )

        analysis = next(
            (
                item
                for item in analyses
                if item.get("metric") == metric
            ),
            None,
        )

        rows = analysis.get("results", []) if analysis else []

        if rows and all("value_inr" in row for row in rows):
            actual = sum(
                float(row["value_inr"])
                for row in rows
            )

            difference = abs(actual - expected)

            print(f"  Expected CSV total: ₹{expected:,.2f}")
            print(f"  Calculated total: ₹{actual:,.2f}")

            check(
                f"CSV total difference ₹{difference:,.2f}",
                difference <= 0.01,
            )

        else:
            check(
                "Numeric result available",
                False,
            )

    return checks


def main():
    tables = load_data()

    passed = 0
    failed = 0

    print(f"Selected reporting month: {SELECTED_MONTH}")
    print(f"Total cases: {len(CASES)}")

    for number, case in enumerate(CASES, start=1):
        print(f"\nCase {number}: {case['question']}")

        try:
            checks = check_case(case, tables)

            for label, success in checks:
                status = "PASS" if success else "FAIL"
                print(f"  {status}: {label}")

            if checks and all(
                success for _, success in checks
            ):
                passed += 1
            else:
                failed += 1

        except Exception as error:
            failed += 1

            print(
                f"  ERROR: {type(error).__name__}: {error}"
            )

        if number < len(CASES):
            print(
                f"  Waiting {REQUEST_DELAY_SECONDS} seconds "
                "before the next case."
            )

            time.sleep(REQUEST_DELAY_SECONDS)

    print("\nEvaluation summary")
    print(f"Passed cases: {passed}")
    print(f"Failed cases: {failed}")
    print(f"Total cases: {len(CASES)}")

    if failed == 0:
        print("PASS: All evaluated cases passed.")
    else:
        print("Some cases need investigation.")


if __name__ == "__main__":
    main()