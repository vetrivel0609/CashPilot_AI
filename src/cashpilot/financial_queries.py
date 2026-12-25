import pandas as pd

from .cash_analysis import calculate_payables_as_of
from .metrics import calculate_monthly_metrics
from .working_capital import calculate_receivables_as_of


SUPPORTED_METRICS = {
    "invoiced_revenue",
    "customer_collections",
    "receivables_outstanding",
    "overdue_receivables",
    "supplier_bills",
    "supplier_payments",
    "payables_outstanding",
    "overdue_payables",
    "cash_movements_net",
    "cash_inflows",
    "cash_outflows",
    "net_cash_change",
    "closing_cash",
    "operating_profit_proxy",
}

GROUP_COLUMNS = {
    "month": "month",
    "customer": "customer_name",
    "customer_id": "customer_id",
    "region": "region",
    "industry": "industry",
    "risk_band": "risk_band",
    "service_line": "service_line",
    "project_code": "project_code",
    "vendor": "vendor_name",
    "vendor_id": "vendor_id",
    "vendor_category": "category",
    "cost_category": "cost_category",
    "cost_type": "cost_type",
    "cash_category": "category",
    "direction": "direction",
    "channel": "channel",
    "aging_bucket": "aging_bucket",
}

FILTER_COLUMNS = {
    "customer": ("customer_name", "customer_id"),
    "customer_id": ("customer_id",),
    "region": ("region",),
    "industry": ("industry",),
    "risk_band": ("risk_band",),
    "service_line": ("service_line",),
    "project_code": ("project_code",),
    "vendor": ("vendor_name", "vendor_id"),
    "vendor_id": ("vendor_id",),
    "vendor_category": ("category",),
    "cost_category": ("cost_category",),
    "cost_type": ("cost_type",),
    "cash_category": ("category",),
    "direction": ("direction",),
    "channel": ("channel",),
    "aging_bucket": ("aging_bucket",),
}

SNAPSHOT_METRICS = {
    "receivables_outstanding",
    "overdue_receivables",
    "payables_outstanding",
    "overdue_payables",
}

MONTHLY_METRICS = {
    "net_cash_change",
    "closing_cash",
    "operating_profit_proxy",
}


def _get_metric_frame(
    tables: dict[str, pd.DataFrame],
    metric: str,
    as_of_date: str | None,
) -> tuple[pd.DataFrame, str, str, str]:
    """Build a transaction or snapshot frame for one approved metric."""
    customers = tables["customers"]
    vendors = tables["vendors"][["vendor_id", "vendor_name", "category"]]

    if metric == "invoiced_revenue":
        frame = tables["invoices"].merge(
            customers,
            on="customer_id",
            how="left",
        )
        return frame, "invoice_date", "amount_inr", "transactions"

    if metric == "customer_collections":
        invoice_details = tables["invoices"][
            ["invoice_id", "customer_id", "service_line", "project_code"]
        ]
        frame = (
            tables["invoice_receipts"]
            .merge(invoice_details, on="invoice_id", how="left")
            .merge(customers, on="customer_id", how="left")
        )
        return frame, "receipt_date", "amount_inr", "transactions"

    if metric in {"receivables_outstanding", "overdue_receivables"}:
        if not as_of_date:
            raise ValueError(f"{metric} requires an explicit as_of_date.")

        frame = calculate_receivables_as_of(tables, as_of_date)
        customer_details = customers[
            ["customer_id", "industry", "risk_band", "payment_terms_days"]
        ]
        frame = frame.merge(customer_details, on="customer_id", how="left")

        if metric == "overdue_receivables":
            frame = frame.loc[frame["is_overdue"]].copy()

        return frame, "", "outstanding_inr", "snapshot"

    if metric == "supplier_bills":
        frame = tables["bills"].merge(
            vendors,
            on="vendor_id",
            how="left",
        )
        return frame, "bill_date", "amount_inr", "transactions"

    if metric == "supplier_payments":
        bill_details = tables["bills"][
            ["bill_id", "vendor_id", "cost_category", "cost_type"]
        ]
        frame = (
            tables["bill_payments"]
            .merge(bill_details, on="bill_id", how="left")
            .merge(vendors, on="vendor_id", how="left")
        )
        return frame, "payment_date", "amount_inr", "transactions"

    if metric in {"payables_outstanding", "overdue_payables"}:
        if not as_of_date:
            raise ValueError(f"{metric} requires an explicit as_of_date.")

        frame = calculate_payables_as_of(tables, as_of_date)
        vendor_details = vendors[["vendor_id", "category"]]
        frame = frame.merge(vendor_details, on="vendor_id", how="left")

        if metric == "overdue_payables":
            frame = frame.loc[frame["is_overdue"]].copy()

        return frame, "", "outstanding_inr", "snapshot"

    if metric in {"cash_movements_net", "cash_inflows", "cash_outflows"}:
        frame = tables["cash_movements"].copy()

        if metric == "cash_movements_net":
            frame["query_value_inr"] = frame["amount_inr"].where(
                frame["direction"].eq("IN"),
                -frame["amount_inr"],
            )
        elif metric == "cash_inflows":
            frame = frame.loc[frame["direction"].eq("IN")].copy()
            frame["query_value_inr"] = frame["amount_inr"]
        else:
            frame = frame.loc[frame["direction"].eq("OUT")].copy()
            frame["query_value_inr"] = frame["amount_inr"]

        return frame, "movement_date", "query_value_inr", "transactions"

    if metric in MONTHLY_METRICS:
        column = {
            "net_cash_change": "net_cash_change_inr",
            "closing_cash": "closing_cash_inr",
            "operating_profit_proxy": "operating_profit_proxy_inr",
        }[metric]
        frame = calculate_monthly_metrics(tables)
        return frame, "month", column, "monthly"

    raise ValueError(f"Unsupported metric: {metric}")


def _apply_filters(
    frame: pd.DataFrame,
    filters: dict[str, object] | None,
) -> pd.DataFrame:
    """Apply only allowlisted filters that exist in the selected metric."""
    result = frame.copy()

    for filter_name, requested in (filters or {}).items():
        if requested is None or requested == "":
            continue

        candidate_columns = FILTER_COLUMNS.get(filter_name)
        if candidate_columns is None:
            raise ValueError(f"Unsupported filter: {filter_name}")

        existing_columns = [
            column for column in candidate_columns if column in result.columns
        ]
        if not existing_columns:
            raise ValueError(
                f"Filter '{filter_name}' is not available for this metric."
            )

        requested_values = (
            requested if isinstance(requested, list) else [requested]
        )
        targets = {
            str(value).strip().casefold()
            for value in requested_values
        }

        matches = pd.Series(False, index=result.index)
        for column in existing_columns:
            values = (
                result[column]
                .astype("string")
                .str.strip()
                .str.casefold()
            )
            matches |= values.isin(targets)

        result = result.loc[matches].copy()

    return result


def run_metric_query(
    tables: dict[str, pd.DataFrame],
    metric: str,
    *,
    start_month: str | None = None,
    end_month: str | None = None,
    as_of_date: str | None = None,
    filters: dict[str, object] | None = None,
    group_by: list[str] | None = None,
    limit: int = 20,
) -> pd.DataFrame:
    """Calculate one allowlisted metric with validated filters and grouping."""
    if metric not in SUPPORTED_METRICS:
        raise ValueError(f"Unsupported metric: {metric}")

    if limit < 1 or limit > 100:
        raise ValueError("Limit must be between 1 and 100.")

    groups = group_by or []
    if len(groups) > 2:
        raise ValueError("Use no more than two grouping dimensions.")

    if len(set(groups)) != len(groups):
        raise ValueError("A grouping dimension was specified more than once.")

    for dimension in groups:
        if dimension not in GROUP_COLUMNS:
            raise ValueError(f"Unsupported grouping dimension: {dimension}")

    frame, date_column, value_column, frame_type = _get_metric_frame(
        tables,
        metric,
        as_of_date,
    )

    frame = _apply_filters(frame, filters)

    if frame_type == "snapshot":
        if "month" in groups:
            raise ValueError("Snapshot metrics cannot be grouped by month.")
    else:
        if not start_month or not end_month:
            raise ValueError(
                "Time-based metrics require start_month and end_month."
            )

        start = pd.Period(start_month, freq="M")
        end = pd.Period(end_month, freq="M")
        if end < start:
            raise ValueError(
                "End month must be the same as or after start month."
            )

        if frame_type == "monthly":
            frame["month"] = frame[date_column].astype("string")
        else:
            frame["month"] = (
                frame[date_column].dt.to_period("M").astype("string")
            )

        frame = frame.loc[
            frame["month"].between(
                str(start),
                str(end),
                inclusive="both",
            )
        ].copy()

    if frame.empty:
        return pd.DataFrame(columns=groups + ["value_inr"])

    frame["value_inr"] = pd.to_numeric(
        frame[value_column],
        errors="raise",
    )

    result_groups = []
    for dimension in groups:
        column = GROUP_COLUMNS[dimension]

        if dimension == "month":
            if "month" not in frame.columns:
                raise ValueError(
                    "Month grouping is unavailable for this metric."
                )
        elif column not in frame.columns:
            raise ValueError(
                f"Grouping by '{dimension}' is not available for this metric."
            )

        if column != dimension:
            frame[dimension] = frame[column]

        result_groups.append(dimension)

    if result_groups:
        result = (
            frame.groupby(
                result_groups,
                dropna=False,
                as_index=False,
            )
            .agg(
                value_inr=("value_inr", "sum"),
                record_count=("value_inr", "size"),
            )
        )
        result["value_inr"] = result["value_inr"].round(2)

        if result_groups == ["month"]:
            return result.sort_values("month").reset_index(drop=True)

        return (
            result.sort_values("value_inr", ascending=False)
            .head(limit)
            .reset_index(drop=True)
        )

    return pd.DataFrame(
        [
            {
                "value_inr": round(float(frame["value_inr"].sum()), 2),
                "record_count": len(frame),
            }
        ]
    )


def compare_metric_periods(
    tables: dict[str, pd.DataFrame],
    metric: str,
    *,
    current_start_month: str,
    current_end_month: str,
    comparison_start_month: str,
    comparison_end_month: str,
    as_of_date: str | None = None,
    filters: dict[str, object] | None = None,
    group_by: list[str] | None = None,
    limit: int = 20,
) -> pd.DataFrame:
    """Compare one metric across two equal-length, inclusive periods."""
    current_start = pd.Period(current_start_month, freq="M")
    current_end = pd.Period(current_end_month, freq="M")
    comparison_start = pd.Period(comparison_start_month, freq="M")
    comparison_end = pd.Period(comparison_end_month, freq="M")

    current_length = current_end.ordinal - current_start.ordinal
    comparison_length = comparison_end.ordinal - comparison_start.ordinal

    if current_end < current_start:
        raise ValueError(
            "Current end month must be on or after its start month."
        )
    if comparison_end < comparison_start:
        raise ValueError(
            "Comparison end month must be on or after its start month."
        )
    if current_length != comparison_length:
        raise ValueError(
            "Current and comparison periods must contain the same "
            "number of months."
        )

    groups = group_by or []
    if "month" in groups:
        raise ValueError(
            "Choose another grouping for a period comparison; "
            "the periods themselves are being compared."
        )

    def run_period(
        start: pd.Period,
        end: pd.Period,
    ) -> pd.DataFrame:
        if metric in SNAPSHOT_METRICS:
            cutoff = end.end_time.strftime("%Y-%m-%d")
            return run_metric_query(
                tables,
                metric,
                as_of_date=cutoff,
                filters=filters,
                group_by=groups,
                limit=limit,
            )

        return run_metric_query(
            tables,
            metric,
            start_month=str(start),
            end_month=str(end),
            filters=filters,
            group_by=groups,
            limit=limit,
        )

    current = run_period(current_start, current_end).copy()
    comparison = run_period(comparison_start, comparison_end).copy()

    for frame in (current, comparison):
        if "value_inr" not in frame.columns:
            frame["value_inr"] = pd.Series(dtype="float64")
        if "record_count" not in frame.columns:
            frame["record_count"] = pd.Series(dtype="int64")

    if groups:
        current = current.rename(
            columns={
                "value_inr": "current_value_inr",
                "record_count": "current_record_count",
            }
        )
        comparison = comparison.rename(
            columns={
                "value_inr": "comparison_value_inr",
                "record_count": "comparison_record_count",
            }
        )

        result = current.merge(comparison, on=groups, how="outer")
        result["current_value_inr"] = result[
            "current_value_inr"
        ].fillna(0.0)
        result["comparison_value_inr"] = result[
            "comparison_value_inr"
        ].fillna(0.0)
        result["current_record_count"] = result[
            "current_record_count"
        ].fillna(0).astype(int)
        result["comparison_record_count"] = result[
            "comparison_record_count"
        ].fillna(0).astype(int)
    else:
        result = pd.DataFrame(
            [
                {
                    "current_value_inr": float(current["value_inr"].sum()),
                    "comparison_value_inr": float(
                        comparison["value_inr"].sum()
                    ),
                    "current_record_count": int(
                        current["record_count"].sum()
                    ),
                    "comparison_record_count": int(
                        comparison["record_count"].sum()
                    ),
                }
            ]
        )

    result["change_inr"] = (
        result["current_value_inr"] - result["comparison_value_inr"]
    ).round(2)

    def percentage_change(row):
        previous_value = row["comparison_value_inr"]
        if previous_value == 0:
            return "N/A"

        return round(
            100 * row["change_inr"] / abs(previous_value),
            2,
        )

    percentages = [
        percentage_change(row)
        for _, row in result.iterrows()
    ]
    result["change_pct"] = pd.Series(
        percentages,
        index=result.index,
        dtype="object",
    )

    result["current_value_inr"] = result[
        "current_value_inr"
    ].round(2)
    result["comparison_value_inr"] = result[
        "comparison_value_inr"
    ].round(2)

    if groups:
        return (
            result.sort_values("current_value_inr", ascending=False)
            .head(limit)
            .reset_index(drop=True)
        )

    return result