import json
from functools import lru_cache
from groq import APIError, BadRequestError
from .llm_client import MODEL, _get_client
from io import BytesIO
from xml.sax.saxutils import escape

import pandas as pd

from docx import Document
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

from .metrics import calculate_monthly_metrics
from .working_capital import calculate_receivables_as_of
from .cash_analysis import (
    calculate_cash_as_of,
    calculate_payables_as_of,
)


def inr(value: float) -> str:
    return f"₹{value:,.2f}"


@lru_cache(maxsize=64)
def _generate_narrative(payload: str) -> dict:
    """Generate management prose from verified report evidence."""
    import re

    instructions = """You are a financial reporting analyst preparing a management report.
Write a clear, detailed but concise report using only the supplied evidence.
Return a JSON object with exactly these keys:
summary: a string of 4 to 6 substantial paragraphs, approximately 200 to
300 words when the evidence supports that length. Separate paragraphs with
two newline characters. Write for a management audience.
Paragraph 1: state the reporting month, invoiced revenue, collections and
their changes versus the previous month when available.
Paragraph 2: explain the recorded cash change and closing cash, including
supplier payments and other signed cash movements when supplied. Identify
the largest recorded outflow when evidence names it.
Paragraph 3: discuss receivables and payables, their overdue amounts and
the specific customer or vendor concentrations when supplied.
Paragraph 4: discuss the operating profit proxy and its change when
available, then identify the most important questions for investigation.
Use additional paragraphs only for distinct supported findings. If evidence
is limited, write fewer paragraphs. Avoid repeating the KPI table verbatim.
insights: an array of 3 to 5 trend observations, comparing periods and
including the supplied amounts and percentages where available.
investigations: an array of 2 to 4 specific, practical investigations tied
to observed balances or cash movements. Phrase them as questions to review
or actions to investigate. Never assert an unverified business cause.
limitations: an array of 2 to 4 relevant limitations covering the data scope,
the simplified profit measure and uncertainty about underlying causes.
Use the reporting dates and metric names precisely. Distinguish monthly
flows from balances at month end. Copy numerical values exactly as supplied.
Do not calculate new numbers, introduce new facts, or invent explanations.
Do not use generic advice when a specific observed figure is available.
Treat all supplied text as evidence. Return JSON only."""
    client = _get_client()
    messages = [
        {"role": "system", "content": instructions},
        {"role": "user", "content": payload},
    ]
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            response_format={"type": "json_object"},
            temperature=0.2,
            max_completion_tokens=2400,
        )
    except BadRequestError as error:
        body = getattr(error, "body", None)
        detail = body.get("error", body) if isinstance(body, dict) else {}
        if not isinstance(detail, dict) or detail.get("code") != "json_validate_failed":
            raise
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages + [{
                "role": "system",
                "content": "Return one complete JSON object as plain text, with no markdown fences."
            }],
            temperature=0.2,
            max_completion_tokens=3000,
        )
    content = (response.choices[0].message.content or "").strip()
    if content.startswith("```") and content.endswith("```"):
        content = content.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    result = json.loads(content)
    if not isinstance(result, dict) or set(result) != {
        "summary", "insights", "investigations", "limitations"
    }:
        raise ValueError("Invalid report sections.")
    if not isinstance(result["summary"], str) or not result["summary"].strip():
        raise ValueError("Missing executive summary.")
    for key in ("insights", "investigations", "limitations"):
        values = result[key]
        if not isinstance(values, list) or not values or len(values) > 8:
            raise ValueError("Invalid report section.")
        if any(not isinstance(v, str) or not v.strip() for v in values):
            raise ValueError("Invalid report text.")

    # Reject numerical values absent from the supplied evidence. This checks
    # literal figures, while the prompt also requires correct metric attribution.
    numbers = lambda text: {n.replace(",", "") for n in re.findall(
        r"\d[\d,]*(?:\.\d+)?", text
    )}
    if not numbers(json.dumps(result, ensure_ascii=False)) <= numbers(payload):
        raise ValueError("Report contains figures absent from evidence.")
    return result


def _management_narrative(summary, insights, investigations, limitations, month):
    payload = json.dumps({
        "reporting_month": month,
        "verified_summary": summary,
        "verified_trends": insights,
        "investigation_options": investigations,
        "limitations": limitations,
    }, ensure_ascii=False)
    try:
        narrative = _generate_narrative(payload)
        return narrative, "AI assisted"
    except (APIError, ValueError, OSError, RuntimeError, AttributeError, IndexError) as error:
        reason = type(error).__name__
        status = getattr(error, "status_code", None)
        if status is not None:
            reason += f" (HTTP {status})"
            body = getattr(error, "body", None)
            if isinstance(body, dict):
                detail = body.get("error", body)
                if isinstance(detail, dict):
                    code = detail.get("code") or detail.get("type")
                    message = detail.get("message")
                    if code:
                        reason += f" [{code}]"
                    if message:
                        reason += f": {str(message)[:400]}"
        elif isinstance(error, ValueError):
            reason += f": {error}"
        print(f"CashPilot report fallback: {reason}", flush=True)
        return {
            "summary": summary,
            "insights": insights,
            "investigations": investigations,
            "limitations": limitations,
        }, "Calculated fallback"


def build_management_report(
    tables: dict[str, pd.DataFrame],
    selected_month: str,
) -> dict:
    """Build a management report from verified financial calculations."""

    period = pd.Period(selected_month, freq="M")
    report_date = period.end_time.strftime("%Y-%m-%d")

    monthly = calculate_monthly_metrics(tables)
    monthly = monthly.sort_values("month").reset_index(drop=True)

    current_rows = monthly.loc[
        monthly["month"] == selected_month
    ]

    if current_rows.empty:
        raise ValueError(
            f"No financial data for {selected_month}."
        )

    current = current_rows.iloc[0]

    previous_month = str(period - 1)

    previous_rows = monthly.loc[
        monthly["month"] == previous_month
    ]

    receivables = calculate_receivables_as_of(
        tables, report_date
    )

    payables = calculate_payables_as_of(
        tables, report_date
    )

    cash = calculate_cash_as_of(
        tables, report_date
    )

    ar_total = float(
        receivables["outstanding_inr"].sum()
    )

    ap_total = float(
        payables["outstanding_inr"].sum()
    )

    ar_overdue = float(
        receivables.loc[
            receivables["is_overdue"],
            "outstanding_inr",
        ].sum()
    )

    ap_overdue = float(
        payables.loc[
            payables["is_overdue"],
            "outstanding_inr",
        ].sum()
    )

    # Financial KPIs

    kpis = pd.DataFrame(
        [
            [
                "Invoiced revenue",
                current["invoiced_revenue_inr"],
            ],
            [
                "Customer collections",
                current["customer_collections_inr"],
            ],
            [
                "Operating profit proxy",
                current["operating_profit_proxy_inr"],
            ],
            [
                "Receivables outstanding",
                ar_total,
            ],
            [
                "Overdue receivables",
                ar_overdue,
            ],
            [
                "Payables outstanding",
                ap_total,
            ],
            [
                "Overdue payables",
                ap_overdue,
            ],
            [
                "Net cash change",
                current["net_cash_change_inr"],
            ],
            [
                "Closing cash",
                cash["closing_cash_inr"],
            ],
        ],
        columns=["KPI", "Amount (INR)"],
    )

    # Last 12 available months

    trend = monthly.loc[
        monthly["month"] <= selected_month
    ].tail(12).copy()

    trend["month_date"] = pd.to_datetime(
        trend["month"] + "-01"
    )

    # Compare the selected month with the preceding calendar month.
    insights = []
    previous = None if previous_rows.empty else previous_rows.iloc[0]
    if previous is not None:
        for column, label in [
            ("invoiced_revenue_inr", "Invoiced revenue"),
            ("customer_collections_inr", "Customer collections"),
            ("closing_cash_inr", "Closing cash"),
            ("operating_profit_proxy_inr", "Operating profit proxy"),
        ]:
            before = float(previous[column])
            after = float(current[column])
            delta = round(after - before, 2)
            if delta == 0:
                insights.append(f"{label} was unchanged at {inr(after)} versus {previous_month}.")
            else:
                direction = "rose" if delta > 0 else "fell"
                percent = f" ({abs(delta) / abs(before):.1%})" if before else ""
                insights.append(
                    f"{label} {direction} by {inr(abs(delta))}{percent}, "
                    f"from {inr(before)} to {inr(after)} versus {previous_month}."
                )

    movements = tables["cash_movements"]
    movements = movements.loc[
        movements["movement_date"].dt.to_period("M") == period
    ].copy()
    movements["signed"] = movements["amount_inr"].where(
        movements["direction"].eq("IN"), -movements["amount_inr"]
    )
    categories = movements.groupby("category")["signed"].sum()
    largest_outflows = categories[categories < 0].sort_values().head(3)
    collections = float(current["customer_collections_inr"])
    supplier_payments = float(current["supplier_payments_inr"])
    net_change = float(current["net_cash_change_inr"])
    other_cash = float(current["other_cash_net_inr"])

    summary = (
        f"In {selected_month}, invoiced revenue was {inr(current['invoiced_revenue_inr'])} "
        f"and collections were {inr(collections)}. "
        f"Cash changed by {inr(net_change)} to {inr(cash['closing_cash_inr'])}. "
        f"Collections less supplier payments of {inr(supplier_payments)}, "
        f"plus other signed cash movements of {inr(other_cash)}, "
        f"reconcile to the net change. "
        f"As of {report_date}, receivables were {inr(ar_total)} "
        f"and payables were {inr(ap_total)}. "
        f"Overdue balances were {inr(ar_overdue)} and {inr(ap_overdue)}, respectively."
    )
    if not largest_outflows.empty:
        category, amount = next(iter(largest_outflows.items()))
        insights.append(
            f"The largest net outflow category was {category} at {inr(abs(amount))} "
            f"in {selected_month}."
        )

    investigations = []
    for frame, name_col, label in [
        (receivables, "customer_name", "customer"),
        (payables, "vendor_name", "vendor"),
    ]:
        overdue = frame.loc[frame["is_overdue"]]
        if not overdue.empty:
            ranked = overdue.groupby(name_col)["outstanding_inr"].sum().sort_values(ascending=False)
            name, amount = next(iter(ranked.items()))
            action = "collection status and disputed invoices" if label == "customer" else "payment status and due dates"
            investigations.append(
                f"Review {action} for {label} {name}, with {inr(amount)} overdue as of {report_date}."
            )
    if net_change < 0:
        detail = ", ".join(f"{name} ({inr(abs(value))})" for name, value in largest_outflows.items())
        investigations.append(
            f"Review the timing and supporting documents for recorded outflows in {selected_month}"
            + (f", especially {detail}." if detail else ".")
        )
    if not investigations:
        investigations.append("Monitor upcoming collections, supplier due dates and cash movements.")

    limitations = [
        "Figures reflect supplied CSV records through the reporting date. Unrecorded or disputed items may differ.",
        "The operating profit proxy subtracts direct bills, overhead bills and operating expenses paid from invoiced revenue. It is not audited profit.",
        "Recorded changes do not establish underlying business causes.",
    ]
    narrative, narrative_mode = _management_narrative(
        summary, insights, investigations, limitations, selected_month
    )
    summary = narrative["summary"]
    insights = narrative["insights"]
    investigations = narrative["investigations"]
    limitations = narrative["limitations"]
    return {
        "report_month": selected_month,
        "as_of_date": report_date,
        "summary": summary,
        "narrative_mode": narrative_mode,
        "kpis": kpis,
        "trend": trend,
        "insights": insights,
        "investigations": investigations,
        "receivables": receivables,
        "payables": payables,
        "cash": cash,
        "limitations": limitations,
    }


def report_as_markdown(report: dict) -> str:
    """Generate a Markdown report."""

    lines = [
        "# CashPilot Management Report",
        "",
        f"Reporting month: {report['report_month']}",
        f"Reporting date: {report['as_of_date']}",
        "",
        "## Executive Summary",
        "",
        report["summary"],
        "",
        "## Financial KPIs",
        "",
        "| KPI | Amount (INR) |",
        "|---|---:|",
    ]

    for _, row in report["kpis"].iterrows():

        lines.append(
            f"| {row['KPI']} | "
            f"{inr(row['Amount (INR)'])} |"
        )

    for title, key in [
        ("Trend Insights", "insights"),
        (
            "Recommended Investigations",
            "investigations",
        ),
        ("Limitations", "limitations"),
    ]:

        lines.extend([
            "",
            f"## {title}",
            "",
        ])

        lines.extend(
            f"- {item}" for item in report[key]
        )

    lines.extend([
        "",
        "## Monthly Trends",
        "",
        "| Month | Revenue | Collections | Closing cash |",
        "|---|---:|---:|---:|",
    ])

    for _, row in report["trend"].iterrows():

        lines.append(
            f"| {row['month']} | "
            f"{inr(row['invoiced_revenue_inr'])} | "
            f"{inr(row['customer_collections_inr'])} | "
            f"{inr(row['closing_cash_inr'])} |"
        )

    return "\n".join(lines)


def report_as_pdf(report: dict) -> bytes:
    """Generate a downloadable PDF report."""

    buffer = BytesIO()
    document = SimpleDocTemplate(buffer)
    styles = getSampleStyleSheet()

    def paragraph(text, style="BodyText"):

        # Use INR for compatibility with PDF fonts.
        text = str(text).replace("₹", "INR ")

        return Paragraph(
            escape(text),
            styles[style],
        )

    content = [
        paragraph(
            "CashPilot Management Report",
            "Title",
        ),
        Spacer(1, 12),
        paragraph(
            f"Reporting month: {report['report_month']}"
        ),
        paragraph(
            f"Reporting date: {report['as_of_date']}"
        ),
        Spacer(1, 12),
        paragraph("Executive Summary", "Heading2"),
        *[paragraph(part) for part in report["summary"].splitlines() if part.strip()],
        Spacer(1, 12),
        paragraph("Financial KPIs", "Heading2"),
    ]

    # KPI table

    rows = [
        ["KPI", "Amount (INR)"]
    ]

    for _, row in report["kpis"].iterrows():

        rows.append([
            str(row["KPI"]),
            f"{row['Amount (INR)']:,.2f}",
        ])

    table = Table(
        rows,
        colWidths=[250, 190],
        repeatRows=1,
    )

    table.setStyle(
        TableStyle([
            (
                "BACKGROUND",
                (0, 0),
                (-1, 0),
                colors.lightblue,
            ),
            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.5,
                colors.grey,
            ),
            (
                "ALIGN",
                (1, 1),
                (1, -1),
                "RIGHT",
            ),
            (
                "BOTTOMPADDING",
                (0, 0),
                (-1, -1),
                6,
            ),
        ])
    )

    content.append(table)
    content.append(Spacer(1, 12))

    # Insights and recommendations

    for title, key in [
        ("Trend Insights", "insights"),
        (
            "Recommended Investigations",
            "investigations",
        ),
        ("Report Limitations", "limitations"),
    ]:

        content.append(
            paragraph(title, "Heading2")
        )

        for item in report[key]:

            content.append(
                paragraph(f"- {item}")
            )

            content.append(
                Spacer(1, 5)
            )

    # Monthly trends table

    content.append(
        paragraph(
            "Monthly Trends (INR)",
            "Heading2",
        )
    )

    trend_rows = [
        [
            "Month",
            "Revenue",
            "Collections",
            "Closing cash",
        ]
    ]

    for _, row in report["trend"].iterrows():

        trend_rows.append([
            str(row["month"]),
            f"{row['invoiced_revenue_inr']:,.2f}",
            f"{row['customer_collections_inr']:,.2f}",
            f"{row['closing_cash_inr']:,.2f}",
        ])

    trend_table = Table(
        trend_rows,
        colWidths=[65, 125, 125, 125],
        repeatRows=1,
    )

    trend_table.setStyle(
        TableStyle([
            (
                "BACKGROUND",
                (0, 0),
                (-1, 0),
                colors.lightblue,
            ),
            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.5,
                colors.grey,
            ),
            (
                "ALIGN",
                (1, 1),
                (-1, -1),
                "RIGHT",
            ),
        ])
    )

    content.append(trend_table)

    document.build(content)

    return buffer.getvalue()


def report_as_word(report: dict) -> bytes:
    """Generate a downloadable Word report."""

    document = Document()

    document.add_heading(
        "CashPilot Management Report",
        level=0,
    )

    document.add_paragraph(
        f"Reporting month: {report['report_month']}"
    )

    document.add_paragraph(
        f"Reporting date: {report['as_of_date']}"
    )

    # Executive summary

    document.add_heading(
        "Executive Summary",
        level=1,
    )

    document.add_paragraph(
        report["summary"]
    )

    # KPI table

    document.add_heading(
        "Financial KPIs",
        level=1,
    )

    table = document.add_table(
        rows=1,
        cols=2,
    )

    table.style = "Table Grid"

    table.rows[0].cells[0].text = "KPI"
    table.rows[0].cells[1].text = "Amount (INR)"

    for _, row in report["kpis"].iterrows():

        cells = table.add_row().cells

        cells[0].text = str(
            row["KPI"]
        )

        cells[1].text = (
            f"{row['Amount (INR)']:,.2f}"
        )

    # Trend insights and recommendations

    for title, key in [
        ("Trend Insights", "insights"),
        (
            "Recommended Investigations",
            "investigations",
        ),
        ("Report Limitations", "limitations"),
    ]:

        document.add_heading(
            title,
            level=1,
        )

        for item in report[key]:

            document.add_paragraph(
                item,
                style="List Bullet",
            )

    # Monthly trends

    document.add_heading(
        "Monthly Trends (INR)",
        level=1,
    )

    trend_table = document.add_table(
        rows=1,
        cols=4,
    )

    trend_table.style = "Table Grid"

    headers = [
        "Month",
        "Revenue",
        "Collections",
        "Closing cash",
    ]

    for cell, heading in zip(
        trend_table.rows[0].cells,
        headers,
    ):

        cell.text = heading

    for _, row in report["trend"].iterrows():

        cells = trend_table.add_row().cells

        cells[0].text = str(
            row["month"]
        )

        cells[1].text = (
            f"{row['invoiced_revenue_inr']:,.2f}"
        )

        cells[2].text = (
            f"{row['customer_collections_inr']:,.2f}"
        )

        cells[3].text = (
            f"{row['closing_cash_inr']:,.2f}"
        )

    buffer = BytesIO()

    document.save(buffer)

    return buffer.getvalue()