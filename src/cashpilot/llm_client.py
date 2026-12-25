import json
import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from groq import Groq


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROMPT_DIR = PROJECT_ROOT / "prompts"
INTENT_PROMPT_PATH = PROMPT_DIR / "intent_prompt.txt"
ANSWER_PROMPT_PATH = PROMPT_DIR / "answer_prompt.txt"

load_dotenv(PROJECT_ROOT / ".env")

MIN_DATA_MONTH = "2024-11"
MAX_DATA_MONTH = "2026-10"

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

ALLOWED_METRICS = {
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

SNAPSHOT_METRICS = {
    "receivables_outstanding",
    "overdue_receivables",
    "payables_outstanding",
    "overdue_payables",
}

ALLOWED_FILTERS = {
    "customer",
    "customer_id",
    "region",
    "industry",
    "risk_band",
    "service_line",
    "project_code",
    "vendor",
    "vendor_id",
    "vendor_category",
    "cost_category",
    "cost_type",
    "cash_category",
    "direction",
    "channel",
    "aging_bucket",
}

ALLOWED_GROUPINGS = {
    "month",
    "customer",
    "customer_id",
    "region",
    "industry",
    "risk_band",
    "service_line",
    "project_code",
    "vendor",
    "vendor_id",
    "vendor_category",
    "cost_category",
    "cost_type",
    "cash_category",
    "direction",
    "channel",
    "aging_bucket",
}


def _validate_month(value: Any, field_name: str) -> str | None:
    """Validate a YYYY-MM month and ensure it falls within the dataset."""
    if value is None:
        return None

    if not isinstance(value, str) or not re.fullmatch(
        r"\d{4}-(0[1-9]|1[0-2])", value
    ):
        raise ValueError(f"{field_name} must use YYYY-MM format.")

    if not MIN_DATA_MONTH <= value <= MAX_DATA_MONTH:
        raise ValueError(
            f"{field_name} must be between "
            f"{MIN_DATA_MONTH} and {MAX_DATA_MONTH}."
        )

    return value


def _shift_month(month: str, offset: int) -> str:
    """Shift a YYYY-MM month by a number of calendar months."""
    year, month_number = map(int, month.split("-"))
    index = year * 12 + month_number - 1 + offset
    return f"{index // 12:04d}-{index % 12 + 1:02d}"


def _month_count(start_month: str, end_month: str) -> int:
    """Return the inclusive number of calendar months in a range."""
    start_year, start_number = map(int, start_month.split("-"))
    end_year, end_number = map(int, end_month.split("-"))

    return (end_year - start_year) * 12 + end_number - start_number + 1


def _get_client() -> Groq:
    """Create a Groq client or raise a helpful configuration error."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Add it to the project-root .env file."
        )

    return Groq(
        api_key=api_key,
        timeout=30.0,
        max_retries=2,
    )


def _read_prompt(path: Path, prompt_name: str) -> str:
    """Read a prompt file and report a clear error if it is missing."""
    if not path.exists():
        raise FileNotFoundError(f"{prompt_name} not found: {path}")

    return path.read_text(encoding="utf-8")


def _parse_json_object(content: str, response_name: str) -> dict:
    """Parse a JSON object returned by the LLM."""
    try:
        result = json.loads(content)
    except json.JSONDecodeError as error:
        raise ValueError(f"Groq returned invalid JSON for {response_name}.") from error

    if not isinstance(result, dict):
        raise ValueError(f"Groq response for {response_name} must be a JSON object.")

    return result


def _normalise_filters(value: Any) -> dict[str, str]:
    """Keep only supported filters with simple string values."""
    if value is None:
        return {}

    if not isinstance(value, dict):
        raise ValueError("filters must be a JSON object.")

    filters: dict[str, str] = {}

    for key, filter_value in value.items():
        if key not in ALLOWED_FILTERS:
            raise ValueError(f"Unsupported filter: {key!r}")

        if not isinstance(filter_value, (str, int, float)):
            raise ValueError(f"Filter value for {key!r} must be text or a number.")

        filters[key] = str(filter_value).strip()

    return {key: value for key, value in filters.items() if value}


def _normalise_groupings(value: Any) -> list[str]:
    """Keep supported, unique groupings, up to two."""
    if value is None:
        return []

    if not isinstance(value, list):
        raise ValueError("group_by must be a JSON list.")

    groupings: list[str] = []

    for grouping in value:
        if grouping not in ALLOWED_GROUPINGS:
            raise ValueError(f"Unsupported grouping: {grouping!r}")

        if grouping not in groupings:
            groupings.append(grouping)

    if len(groupings) > 2:
        raise ValueError("At most two groupings are supported.")

    return groupings


def _normalise_metrics(value: Any, needs_clarification: bool) -> list[str]:
    """Validate requested metrics and enforce the supported metric limit."""
    if value is None:
        value = []

    if not isinstance(value, list):
        raise ValueError("metrics must be a JSON list.")

    metrics: list[str] = []

    for metric in value:
        if metric not in ALLOWED_METRICS:
            raise ValueError(f"Unsupported metric: {metric!r}")

        if metric not in metrics:
            metrics.append(metric)

    if len(metrics) > 3:
        raise ValueError("At most three metrics may be requested.")

    if not needs_clarification and not metrics:
        raise ValueError("The interpreter returned no metrics.")

    return metrics


def interpret_question(
    question: str,
    selected_month: str,
    prior_context: dict | None = None,
) -> dict:
    """
    Interpret a financial question and validate the returned analysis request.

    Explicit periods in the question are allowed to be later than selected_month.
    selected_month is used only as a default when the question omits a period.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Enter a question first.")

    question = question.strip()
    selected_month = _validate_month(selected_month, "Selected reporting month")

    if selected_month is None:
        raise ValueError("A selected reporting month is required.")

    system_prompt = _read_prompt(INTENT_PROMPT_PATH, "Intent prompt")
    client = _get_client()

    user_payload = {
        "question": question,
        "selected_month": selected_month,
        "prior_context": prior_context,
    }

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": json.dumps(user_payload, ensure_ascii=False, default=str),
            },
        ],
        response_format={"type": "json_object"},
        temperature=0,
        max_completion_tokens=500,
    )

    content = response.choices[0].message.content
    if not content:
        raise ValueError("Groq returned an empty intent response.")

    intent = _parse_json_object(content, "intent")

    needs_clarification = intent.get("needs_clarification", False)
    if not isinstance(needs_clarification, bool):
        raise ValueError("needs_clarification must be true or false.")

    clarification_question = intent.get("clarification_question")
    if clarification_question is not None and not isinstance(
        clarification_question, str
    ):
        raise ValueError("clarification_question must be text or null.")

    if needs_clarification:
        return {
            "needs_clarification": True,
            "clarification_question": (
                clarification_question
                or "Please clarify which financial metric or period you mean."
            ),
            "metrics": [],
            "start_month": None,
            "end_month": None,
            "comparison_start_month": None,
            "comparison_end_month": None,
            "as_of_month": None,
            "filters": {},
            "group_by": [],
            "limit": 10,
        }

    metrics = _normalise_metrics(
        intent.get("metrics"),
        needs_clarification=False,
    )

    filters = _normalise_filters(intent.get("filters"))
    group_by = _normalise_groupings(intent.get("group_by"))

    raw_limit = intent.get("limit", 10)
    if isinstance(raw_limit, bool) or not isinstance(raw_limit, int):
        raise ValueError("limit must be an integer.")

    limit = max(1, min(raw_limit, 100))

    # Validate every supplied month against the dataset, but do not compare
    # explicit question dates with selected_month. The selected month is a
    # default only; it is not a cutoff for explicit question periods.
    start_month = _validate_month(intent.get("start_month"), "start_month")
    end_month = _validate_month(intent.get("end_month"), "end_month")
    comparison_start_month = _validate_month(
        intent.get("comparison_start_month"),
        "comparison_start_month",
    )
    comparison_end_month = _validate_month(
        intent.get("comparison_end_month"),
        "comparison_end_month",
    )
    as_of_month = _validate_month(intent.get("as_of_month"), "as_of_month")

    has_comparison = (
        comparison_start_month is not None
        or comparison_end_month is not None
    )

    if has_comparison:
        if comparison_start_month is None or comparison_end_month is None:
            raise ValueError(
                "A comparison requires both comparison start and end months."
            )

        if comparison_start_month > comparison_end_month:
            raise ValueError(
                "Comparison start month must be the same as or before "
                "comparison end month."
            )

        if start_month is None or end_month is None:
            raise ValueError(
                "A comparison requires both the current period start and end months."
            )

    has_period = start_month is not None or end_month is not None

    if has_period:
        # A single explicitly named month is a one-month period.
        if start_month is None:
            start_month = end_month
        if end_month is None:
            end_month = start_month

        if start_month is None or end_month is None:
            raise ValueError("Could not determine the requested period.")

        if start_month > end_month:
            raise ValueError(
                "Start month must be the same as or before end month."
            )
    else:
        # No period was specified. Use the selected month and two preceding
        # months, clamped to the dataset's available range.
        end_month = selected_month
        start_month = max(MIN_DATA_MONTH, _shift_month(end_month, -2))

    if has_comparison:
        current_span = _month_count(start_month, end_month)
        comparison_span = _month_count(
            comparison_start_month,
            comparison_end_month,
        )

        if current_span != comparison_span:
            raise ValueError(
                "The comparison periods must cover the same number of months."
            )

    # Snapshot metrics use an explicitly requested as-of month when provided.
    # Otherwise, selected_month is their default snapshot month.
    if any(metric in SNAPSHOT_METRICS for metric in metrics):
        as_of_month = as_of_month or selected_month
    else:
        as_of_month = None

    return {
        "needs_clarification": False,
        "clarification_question": None,
        "metrics": metrics,
        "start_month": start_month,
        "end_month": end_month,
        "comparison_start_month": comparison_start_month,
        "comparison_end_month": comparison_end_month,
        "as_of_month": as_of_month,
        "filters": filters,
        "group_by": group_by,
        "limit": limit,
    }


def explain_with_evidence(
    question: str,
    evidence: dict,
) -> str:
    """
    Ask Groq to explain evidence already calculated by Python and Pandas.

    The model receives evidence only; it is not asked to calculate figures.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("A question is required for the explanation.")

    if not isinstance(evidence, dict):
        raise ValueError("Evidence must be a dictionary.")

    system_prompt = _read_prompt(ANSWER_PROMPT_PATH, "Answer prompt")
    client = _get_client()

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "question": question.strip(),
                        "EVIDENCE_JSON": evidence,
                    },
                    ensure_ascii=False,
                    default=str,
                ),
            },
        ],
        temperature=0.2,
        max_completion_tokens=700,
    )

    answer = response.choices[0].message.content
    if not answer:
        raise ValueError("Groq returned an empty explanation.")

    return answer.strip()