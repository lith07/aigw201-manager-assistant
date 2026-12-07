"""LangGraph agent: ChatOllama LLM + tool calling + SqliteSaver conversation memory.

llm.py       connection to Ollama (URL + Bearer token), `python -m src.agent.llm` checks it
prompts.py   the system prompt (what "today" means, rules for using tools)
graph.py     the agent graph (LLM -> tools -> LLM), memory, trimming, ask() for one question
evaluate.py  runs a fixed set of manager questions and checks which tools the agent calls
__main__.py  terminal chat: `python -m src.agent`
"""
