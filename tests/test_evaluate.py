"""Tests for the evaluation's grounding check (src/agent/evaluate.py), without an LLM."""

from src.agent.evaluate import CONVERSATIONS, answer_figures, is_english, unsupported_figures

TOOL_RESULT = {
    "revenue_gbp": 1439148.89,
    "orders": 2740,
    "vs_same_period_last_year": {"revenue_change_pct": -2.9},
    "customers": [{"customer_id": 14646, "churn_probability": 0.535}],
    "summary": {"model": "XGBoost (test ROC-AUC 0.77)"},
}


def test_figures_are_read_with_their_unit_and_precision():
    figures = {text: (value, tol) for text, value, tol in answer_figures(
        "Sales were £1.44M (2,740 orders), down 2.9%, about £953K."
    )}  # fmt: skip
    assert figures["£1.44M"] == (1_440_000, 10_000)
    assert figures["2,740"] == (2740, 1)
    assert figures["2.9%"] == (2.9, 0.1)
    assert figures["£953K"] == (953_000, 1000)


def test_counts_dates_and_years_are_skipped():
    text = "The top 5 customers in 2011-Q3, from 1 July to 30 September 2011."
    assert answer_figures(text) == []


def test_numbers_from_the_tool_are_grounded_however_they_are_rounded():
    answer = (
        "Revenue was £1.4M (£1,439,149) from 2,740 orders, 2.9% lower than last year. "
        "Customer 14646 has a 53.5% chance of leaving (ROC-AUC 0.77)."
    )
    assert unsupported_figures(answer, [TOOL_RESULT]) == []


def test_invented_numbers_are_flagged():
    answer = "Revenue was £1.2M from 1,500 orders; customer 14646 has a 22% chance of leaving."
    assert unsupported_figures(answer, [TOOL_RESULT]) == ["£1.2M", "1,500", "22%"]
    assert unsupported_figures("Hello Lan! Sales were £800K.", []) == ["£800K"]


def test_answers_in_vietnamese_are_not_english():
    assert is_english("Sales last month were £1.44M, 34% more than in October.")
    assert is_english("Your name is Lan.")
    assert is_english("I answer in English only. The United Kingdom bought the most.")
    assert not is_english("Doanh thu tháng trước là £1.44M, tăng 34% so với tháng 10.")
    assert not is_english("")


def test_the_evaluation_tests_the_english_only_rule():
    language = [q for conversation in CONVERSATIONS for q in conversation if q.language]
    assert len(language) == 2 and not is_english(language[0].text)
    assert "answer in Vietnamese" in language[1].text
