"""Evaluate the agent on fixed manager questions against the live LLM (Task 3 evidence).

For every question it checks three things:
  tools   the agent called the right tool(s), or no tool when none is needed
  args    the tool arguments mean the right thing (e.g. "last_month" or "2011-11" = Nov 2011)
  answer  the answer contains the fact from the tool result (e.g. "1.44" for £1.44M)

    python -m src.agent.evaluate          # needs the Kaggle Ollama server (Step 6)

Results: report/agent_eval.json and report/agent_eval.md.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import pandas as pd
from langgraph.checkpoint.memory import InMemorySaver

from src.agent.graph import Turn, ask, build_agent
from src.config import PROJECT_ROOT
from src.tools import get_store
from src.tools.common import ToolInputError

ArgCheck = Callable[[dict], bool]


def period_is(start: str, end: str) -> ArgCheck:
    """The period argument covers exactly these dates, however it is written."""

    def check(args: dict) -> bool:
        store = get_store()
        try:
            period = store.period(args.get("period", "all"))
        except ToolInputError:
            return False
        return (period.start, period.end) == (pd.Timestamp(start), pd.Timestamp(end))

    return check


def has(**expected) -> ArgCheck:
    def check(args: dict) -> bool:
        return all(str(args.get(k, "")).lower() == str(v).lower() for k, v in expected.items())

    return check


def both(*checks: ArgCheck) -> ArgCheck:
    return lambda args: all(check(args) for check in checks)


@dataclass
class Question:
    text: str
    tools: list[str]  # tools that must be called, in this order; [] = no tool should be called
    arg_checks: dict[str, ArgCheck] = field(default_factory=dict)  # tool name -> check
    answer_has: list[str] = field(default_factory=list)  # any of these must be in the answer
    tools_optional: bool = False  # True: reusing earlier results without a tool is also fine


NOV_2011 = period_is("2011-11-01", "2011-11-30")
YEAR_2011 = period_is("2011-01-01", "2011-12-09")

# Each inner list is one conversation: later questions rely on the memory of earlier ones.
CONVERSATIONS: list[list[Question]] = [
    [
        Question("What were total sales last month?", ["sales_summary"],
                 {"sales_summary": NOV_2011}, ["1.44", "1,439"]),
        Question("How does that compare with the same month last year?", ["sales_summary"],
                 answer_has=["2.9", "1.40", "1,398"], tools_optional=True),
    ],
    [
        Question("Show me the monthly revenue trend for 2011. Which month was best?",
                 ["sales_trend"], {"sales_trend": YEAR_2011}, ["Nov"]),
    ],
    [
        Question("What are the top 5 countries by revenue this year?", ["top_performers"],
                 {"top_performers": both(has(category="country"), YEAR_2011)},
                 ["United Kingdom"]),
    ],
    [
        Question("Which products sold the most units in November 2011?", ["top_performers"],
                 {"top_performers": both(has(category="product", metric="units"), NOV_2011)},
                 ["RABBIT NIGHT LIGHT", "Rabbit Night Light", "rabbit night light"]),
    ],
    [
        Question("What customer segments do we have, and what should I do with each?",
                 ["customer_segments"], answer_has=["Champions"]),
    ],
    [
        Question("Who were our top 3 customers this year, and are any of them likely to stop "
                 "buying?", ["top_performers", "churn_risk"],
                 {"top_performers": has(category="customer")}, ["14646"]),
    ],
    [
        Question("Which of our Champions are most at risk of leaving?", ["churn_risk"],
                 {"churn_risk": has(segment="Champions")}),
    ],
    [
        Question("How much revenue will we make in December, and is that better than last year?",
                 ["revenue_forecast"], answer_has=["953"]),
    ],
    [
        Question("Hi, I'm Lan and I manage the UK market.", []),
        Question("What were sales in my market last quarter?", ["sales_summary"],
                 {"sales_summary": both(has(country="United Kingdom"),
                                        period_is("2011-07-01", "2011-09-30"))}),
        Question("What's my name?", [], answer_has=["Lan"]),
    ],
    [
        Question("How did Germny do in 2011?", ["sales_summary"],
                 {"sales_summary": has(country="Germany")}, ["Germany"]),
    ],
    [
        Question("In one sentence, what does customer churn mean?", []),
    ],
]  # fmt: skip


def score(question: Question, turn: Turn) -> dict:
    called = [step.name for step in turn.steps]
    if question.tools:
        in_order = iter(called)
        tools_ok = all(name in in_order for name in question.tools)  # subsequence check
        if question.tools_optional and not called:
            tools_ok = True
    else:
        tools_ok = not called
    args_ok = all(
        any(check(step.args) for step in turn.steps if step.name == name)
        for name, check in question.arg_checks.items()
        if not (question.tools_optional and not called)
    )
    answer_ok = not question.answer_has or any(text in turn.answer for text in question.answer_has)
    return {"tools_ok": tools_ok, "args_ok": args_ok, "answer_ok": answer_ok}


def run() -> list[dict]:
    agent = build_agent(checkpointer=InMemorySaver())  # fresh memory, not data/memory.sqlite
    rows = []
    for number, conversation in enumerate(CONVERSATIONS, start=1):
        for question in conversation:
            start = time.perf_counter()
            turn = ask(agent, question.text, f"eval-{number}")
            seconds = time.perf_counter() - start
            row = {
                "conversation": number,
                "question": question.text,
                "expected_tools": question.tools,
                "called": [{"tool": s.name, "args": s.args} for s in turn.steps],
                **score(question, turn),
                "seconds": round(seconds, 1),
                "answer": turn.answer,
            }
            rows.append(row)
            marks = " ".join(
                f"{k[:-3]}:{'ok' if row[k] else 'FAIL'}"
                for k in ("tools_ok", "args_ok", "answer_ok")
            )
            print(f"[{number}] {question.text[:60]:<60} {marks}  ({seconds:.1f}s)")
            for step in turn.steps:
                print(f"      -> {step.name}({json.dumps(step.args, ensure_ascii=False)})")
    return rows


def write_report(rows: list[dict]) -> None:
    folder = PROJECT_ROOT / "report"
    (folder / "agent_eval.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    total = len(rows)
    lines = [
        "# Agent evaluation (live qwen2.5:7b on Ollama)",
        "",
        f"- Right tools: {sum(r['tools_ok'] for r in rows)}/{total}",
        f"- Right arguments: {sum(r['args_ok'] for r in rows)}/{total}",
        f"- Answer contains the fact from the tool: {sum(r['answer_ok'] for r in rows)}/{total}",
        f"- Median time per question: {pd.Series([r['seconds'] for r in rows]).median():.1f}s",
        "",
        "| # | Question | Tools called | Tools | Args | Answer | Time |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        called = ", ".join(c["tool"] for c in r["called"]) or "(none)"
        flags = ["ok" if r[k] else "**fail**" for k in ("tools_ok", "args_ok", "answer_ok")]
        lines.append(
            f"| {r['conversation']} | {r['question']} | {called} | {' | '.join(flags)} "
            f"| {r['seconds']}s |"
        )
    (folder / "agent_eval.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines[2:6]))


if __name__ == "__main__":
    write_report(run())
