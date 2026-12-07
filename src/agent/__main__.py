"""Chat with the agent in the terminal, with the tool calls shown:

python -m src.agent                 # continues the conversation "terminal"
python -m src.agent --thread demo2  # another conversation (each has its own memory)
"""

from __future__ import annotations

import argparse
import json
import time

from src.agent.graph import ask, build_agent, make_checkpointer


def short(value, limit: int = 160) -> str:
    text = json.dumps(value, ensure_ascii=False)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--thread", default="terminal", help="conversation name (memory key)")
    args = parser.parse_args()

    print("Loading data and models...")
    agent = build_agent(checkpointer=make_checkpointer())
    print(f"Conversation '{args.thread}'. Type your question, or 'exit' to quit.\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        start = time.perf_counter()
        turn = ask(agent, question, args.thread)
        for step in turn.steps:
            print(f"  [tool] {step.name}({short(step.args, 100)}) -> {short(step.result)}")
        print(f"\nAssistant ({time.perf_counter() - start:.1f}s): {turn.answer}\n")


if __name__ == "__main__":
    main()
