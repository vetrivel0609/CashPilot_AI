import pandas as pd
import plotly.express as px
import streamlit as st

from groq import (
    APIConnectionError,
    APIError,
    APIStatusError,
    RateLimitError,
)

from src.cashpilot.assistant import answer_question
from src.cashpilot.cash_analysis import (
    calculate_cash_as_of,
    calculate_payables_as_of,
)
from src.cashpilot.data_loader import CSV_FILES, DATA_DIR, load_data
from src.cashpilot.management_report import (
    build_management_report,
    report_as_markdown,
    report_as_pdf,
    report_as_word,
)
from src.cashpilot.metrics import calculate_monthly_metrics
from src.cashpilot.working_capital import calculate_receivables_as_of


st.set_page_config(
    page_title="CashPilot AI",
    page_icon="💸",
    layout="wide",
)

st.title("CashPilot AI")
st.caption("Financial dashboard, AI analysis, and management reports.")


@st.cache_data
def get_data():
    return load_data()


try:
    tables = get_data()
except (OSError, ValueError, KeyError):
    st.error(
        "The financial CSV files could not be loaded. "
        "Check the required files and columns in the data folder."
    )
    st.stop()


monthly = calculate_monthly_metrics(tables)

periods = sorted(
    tables["monthly_summary"]["month"].dt.to_period("M").unique()
)

if not periods:
    st.error("No reporting months are available.")
    st.stop()

# Dataset explorer

def show_dataset(table_name, widget_key):
    frame = tables[table_name]
    filename = CSV_FILES[table_name]
    st.caption(f"{filename} | {len(frame):,} rows | {len(frame.columns)} columns")
    st.dataframe(frame, use_container_width=True, hide_index=True)
    st.download_button(
        "Download " + filename,
        data=(DATA_DIR / filename).read_bytes(),
        file_name=filename,
        mime="text/csv",
        key=widget_key + "_download",
    )


dashboard_tab, chat_tab, report_tab = st.tabs(
    ["Financial Dashboard", "Ask CashPilot", "Management Report"]
)

with dashboard_tab:
    selected_period = st.selectbox(
        "Reporting month",
        periods,
        index=len(periods) - 1,
        format_func=lambda period: period.strftime("%B %Y"),
    )

    selected_month = str(selected_period)
    as_of_date = selected_period.end_time.strftime("%Y-%m-%d")

    month_rows = monthly.loc[monthly["month"] == selected_month]

    if month_rows.empty:
        st.error(f"No financial metrics found for {selected_month}.")
        st.stop()

    month_data = month_rows.iloc[0]

    receivables = calculate_receivables_as_of(tables, as_of_date)
    payables = calculate_payables_as_of(tables, as_of_date)
    cash = calculate_cash_as_of(tables, as_of_date)


    def inr(value):
        return f"₹{value:,.2f}"


    # Financial overview

    st.subheader(f"Key Figures as of {as_of_date}")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Invoiced this month", inr(month_data["invoiced_revenue_inr"]))
    k2.metric("Collections this month", inr(month_data["customer_collections_inr"]))
    k3.metric("Receivables outstanding", inr(receivables["outstanding_inr"].sum()))
    k4.metric("Closing cash", inr(cash["closing_cash_inr"]))

    k5, k6, k7, k8 = st.columns(4)
    k5.metric("Operating profit proxy", inr(month_data["operating_profit_proxy_inr"]))
    k6.metric("Supplier payables", inr(payables["outstanding_inr"].sum()))
    k7.metric("Overdue invoices", int(receivables["is_overdue"].sum()))
    k8.metric("Overdue bills", int(payables["is_overdue"].sum()))


    # Revenue and collections trend

    trend = monthly.loc[monthly["month"] <= selected_month].copy()
    trend["month_date"] = pd.to_datetime(trend["month"] + "-01")

    st.subheader("Revenue and Collections Trend")

    fig = px.line(
        trend,
        x="month_date",
        y=["invoiced_revenue_inr", "customer_collections_inr"],
        markers=True,
        labels={
            "month_date": "Month",
            "value": "Amount (INR)",
            "variable": "Measure",
        },
    )
    st.plotly_chart(fig, use_container_width=True, key="dashboard_revenue_collections")


    # Working capital and cash

    tab_ar, tab_ap, tab_cash = st.tabs(["Receivables", "Payables", "Cash"])

    with tab_ar:
        st.subheader("Receivables by Aging")

        ar_aging = (
            receivables.groupby("aging_bucket", as_index=False)["outstanding_inr"]
            .sum()
        )
        st.bar_chart(ar_aging, x="aging_bucket", y="outstanding_inr")

        st.subheader("Invoice Details")
        st.dataframe(
            receivables.sort_values("outstanding_inr", ascending=False),
            use_container_width=True,
        )

        st.download_button(
            "Download Receivables CSV",
            data=receivables.to_csv(index=False).encode("utf-8"),
            file_name=f"receivables_{as_of_date}.csv",
            mime="text/csv",
        )

    with tab_ap:
        st.subheader("Payables by Aging")

        ap_aging = (
            payables.groupby("aging_bucket", as_index=False)["outstanding_inr"]
            .sum()
        )
        st.bar_chart(ap_aging, x="aging_bucket", y="outstanding_inr")

        st.subheader("Bill Details")
        st.dataframe(
            payables.sort_values("outstanding_inr", ascending=False),
            use_container_width=True,
        )

        st.download_button(
            "Download Payables CSV",
            data=payables.to_csv(index=False).encode("utf-8"),
            file_name=f"payables_{as_of_date}.csv",
            mime="text/csv",
        )

    with tab_cash:
        st.subheader("Cash Reconciliation")

        cash_table = pd.DataFrame(
            [{"Measure": key, "Amount (INR)": value} for key, value in cash.items()]
        )
        st.dataframe(cash_table, hide_index=True, use_container_width=True)


with chat_tab:
    # Ask CashPilot

    st.divider()
    st.header("Ask CashPilot")
    st.caption(
        "The selected reporting month is the default "
        "when your question does not specify a period."
    )

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    with st.form("question_form", clear_on_submit=True):
        question = st.text_input(
            "Your question",
            placeholder="Compare collections for August through October 2026",
        )
        submitted = st.form_submit_button("Ask")

    if submitted:
        if not question.strip():
            st.warning("Enter a question first.")
        else:
            prior_context = None

            for previous in reversed(st.session_state.chat_history):
                previous_intent = previous.get("intent")
                if previous_intent and not previous_intent.get(
                    "needs_clarification", True
                ):
                    prior_context = previous_intent
                    break

            try:
                result = answer_question(
                    tables,
                    question.strip(),
                    selected_month,
                    prior_context=prior_context,
                )

                st.session_state.chat_history.append(
                    {
                        "question": question.strip(),
                        "answer": result.get("answer", ""),
                        "intent": result.get("intent"),
                        "evidence": result.get("evidence"),
                        "result_table": result.get("result_table"),
                    }
                )

            except RateLimitError:
                st.warning("Groq rate limit reached. Wait a minute and try again.")

            except APIConnectionError:
                st.warning("Could not connect to Groq. Please try again.")

            except APIStatusError as error:
                st.warning(f"Groq returned HTTP {error.status_code}.")

            except APIError:
                st.warning("The AI service is currently unavailable.")

            except Exception as error:
                st.error(f"Could not answer the question: {error}")


    for message_index, message in enumerate(st.session_state.chat_history):
        with st.chat_message("user"):
            st.write(message["question"])

        with st.chat_message("assistant"):
            st.markdown(message.get("answer") or "No answer was returned.")

            evidence = message.get("evidence") or {}

            sources = set(evidence.get("source_files", []))
            for analysis in evidence.get("analyses", []):
                sources.update(analysis.get("source_files", []))

            if sources:
                st.caption("Sources: " + ", ".join(sorted(sources)))
                linked_tables = [
                    name for name, filename in CSV_FILES.items()
                    if filename in sources
                ]
                if linked_tables:
                    with st.expander("Inspect source CSV records"):
                        source_table = st.selectbox(
                            "Source dataset",
                            linked_tables,
                            format_func=lambda name: CSV_FILES[name],
                            key=f"chat_source_{message_index}",
                        )
                        show_dataset(source_table, f"chat_source_{message_index}")

            result_table = message.get("result_table")
            if isinstance(result_table, pd.DataFrame) and not result_table.empty:
                st.dataframe(result_table, use_container_width=True)

            if evidence:
                with st.expander("Calculation Evidence"):
                    st.json(evidence)

    if st.session_state.chat_history:
        if st.button("Clear Conversation"):
            st.session_state.chat_history = []
            st.rerun()

    with st.expander("Explore supplied CSV datasets"):
        dataset_name = st.selectbox(
            "Dataset",
            list(CSV_FILES),
            format_func=lambda name: CSV_FILES[name],
            key="dataset_browser",
        )
        show_dataset(dataset_name, "dataset_browser")

with report_tab:
    # Management report

    st.divider()
    st.header("Management Report")

    report = build_management_report(tables, selected_month)
    if report.get("narrative_mode") == "AI assisted":
        st.success("Groq AI successfully assisted this report.")
    else:
        st.warning("Calculated report fallback is active.")
    
    st.caption(f"Reporting date: {report['as_of_date']}")

    st.subheader("Executive Summary")
    st.write(report["summary"])

    st.subheader("Financial KPIs")
    st.dataframe(
        report["kpis"],
        hide_index=True,
        use_container_width=True,
        column_config={
            "Amount (INR)": st.column_config.NumberColumn(format="₹%.2f")
        },
    )

    report_trend = report["trend"]

    st.subheader("Revenue and Collections Trend")
    report_chart = px.line(
        report_trend,
        x="month_date",
        y=["invoiced_revenue_inr", "customer_collections_inr"],
        markers=True,
        labels={
            "month_date": "Month",
            "value": "Amount (INR)",
            "variable": "Measure",
        },
    )
    st.plotly_chart(report_chart, use_container_width=True, key="report_revenue_collections")

    st.subheader("Closing Cash Trend")
    cash_chart = px.line(
        report_trend,
        x="month_date",
        y="closing_cash_inr",
        markers=True,
        labels={
            "month_date": "Month",
            "closing_cash_inr": "Closing Cash (INR)",
        },
    )
    st.plotly_chart(cash_chart, use_container_width=True, key="report_closing_cash")


    # Receivables risk

    st.subheader("Receivables Risk")

    overdue_ar = report["receivables"].loc[
        report["receivables"]["is_overdue"]
    ]

    if overdue_ar.empty:
        st.info("No overdue receivables for this reporting date.")
    else:
        customer_risk = (
            overdue_ar.groupby(
                ["customer_id", "customer_name"],
                as_index=False,
            )["outstanding_inr"]
            .sum()
            .sort_values("outstanding_inr", ascending=False)
            .head(10)
        )
        st.caption("Customers with the largest overdue balances.")
        st.dataframe(customer_risk, hide_index=True, use_container_width=True)


    # Payables risk

    st.subheader("Payables Risk")

    overdue_ap = report["payables"].loc[
        report["payables"]["is_overdue"]
    ]

    if overdue_ap.empty:
        st.info("No overdue payables for this reporting date.")
    else:
        vendor_risk = (
            overdue_ap.groupby(
                ["vendor_id", "vendor_name"],
                as_index=False,
            )["outstanding_inr"]
            .sum()
            .sort_values("outstanding_inr", ascending=False)
            .head(10)
        )
        st.caption("Vendors with the largest overdue balances.")
        st.dataframe(vendor_risk, hide_index=True, use_container_width=True)


    # Report insights and investigations

    st.subheader("Trend Insights")

    if report["insights"]:
        for insight in report["insights"]:
            st.markdown(f"- {insight}")
    else:
        st.info("Previous month data is unavailable for comparison.")

    st.subheader("Recommended Investigations")
    for investigation in report["investigations"]:
        st.markdown(f"- {investigation}")

    st.subheader("Report Limitations")
    for limitation in report["limitations"]:
        st.markdown(f"- {limitation}")


    # Report downloads

    st.subheader("Download Management Report")

    pdf_col, word_col, md_col = st.columns(3)

    with pdf_col:
        st.download_button(
            "Download PDF",
            data=report_as_pdf(report),
            file_name=f"CashPilot_Report_{selected_month}.pdf",
            mime="application/pdf",
        )

    with word_col:
        st.download_button(
            "Download Word",
            data=report_as_word(report),
            file_name=f"CashPilot_Report_{selected_month}.docx",
            mime=(
                "application/vnd.openxmlformats-officedocument."
                "wordprocessingml.document"
            ),
        )

    with md_col:
        st.download_button(
            "Download Markdown",
            data=report_as_markdown(report).encode("utf-8"),
            file_name=f"CashPilot_Report_{selected_month}.md",
            mime="text/markdown",
        )
