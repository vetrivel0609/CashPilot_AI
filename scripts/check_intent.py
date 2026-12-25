from src.cashpilot.llm_client import interpret_question


intent = interpret_question(
    "Which customers have the largest overdue balances?",
    selected_month="2026-10",
)

print(intent)