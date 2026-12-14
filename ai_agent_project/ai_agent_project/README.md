# AI Data Analysis Agent — Built From Scratch (No LangChain)

A tool-calling AI agent built **by hand**, from first principles — no
LangChain, no agent framework — to demonstrate real understanding of how
agents actually work: the tool-calling loop, memory, and safe tool
execution, not just gluing together a framework's abstractions.

## What it does

A conversational agent that can:
- **Analyze a CSV dataset** (load it, inspect its schema, get summary
  statistics, filter/group/aggregate) using real `pandas` operations
- **Query a local SQLite database** (read-only — SQL injection / accidental
  writes are blocked at the tool level)
- **Search the web** for information not available locally (external API)
- **Do safe arithmetic** (AST-based — never calls `eval()` on LLM-generated
  text, which is a real security consideration when an LLM writes code that
  your program then executes)

All of it through the **same tool-calling protocol** modern LLM APIs use
(OpenAI function calling), with a memory system that keeps multi-turn
context across the conversation.

## Why "no LangChain" is the point

Frameworks like LangChain are useful in production, but hide exactly the
mechanics an interviewer will ask about. This repo implements the loop
explicitly:

```python
# agent.py — the actual loop, simplified
while True:
    response = client.chat.completions.create(
        model=model, messages=memory.get_messages(),
        tools=TOOL_SCHEMAS, tool_choice="auto",
    )
    message = response.choices[0].message
    memory.add_assistant_message(message)

    if not message.tool_calls:
        return message.content          # done — final answer

    for tool_call in message.tool_calls:
        result = execute(tool_call)      # run the real Python function
        memory.add_tool_result(tool_call.id, result)
    # loop again so the LLM can see the tool result(s) and respond
```

## Project structure

```
ai_agent_project/
├── src/
│   ├── tools.py          # tool implementations + JSON schemas (CSV, SQL, web, calc)
│   ├── memory.py          # conversation memory (multi-turn context)
│   ├── agent.py            # the hand-written tool-calling loop
│   └── llm_client.py       # OpenAI client factory (swap providers here only)
├── data/
│   ├── setup_data.py       # generates sample_sales.csv + knowledge.db
│   ├── sample_sales.csv    # (generated)
│   └── knowledge.db        # (generated)
├── tests/
│   ├── fake_llm.py         # fake OpenAI-shaped client — no API key/network needed
│   └── test_agent.py       # tests the REAL agent loop + REAL tools end-to-end
├── cli.py                   # interactive chat entry point
├── requirements.txt
├── .env.example
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
cp .env.example .env            # then add your OPENAI_API_KEY

python data/setup_data.py       # generates the demo CSV + SQLite DB

# Run the test suite (NO API key or network needed — uses a fake LLM client)
python -m unittest tests/test_agent.py -v

# Chat with the real agent (needs OPENAI_API_KEY)
export $(cat .env | xargs)      # or use python-dotenv in cli.py
python cli.py
```

Example conversation once running:

```
You: Load data/sample_sales.csv and tell me total sales by region
Agent:   [tool] load_csv(...) -> Loaded 'data/sample_sales.csv': 500 rows...
         [tool] filter_and_aggregate(...) -> region / East 71759.54 / North 96728.95 ...
Agent: North had the highest total sales at $96,728.95, followed by South ($100,420.05)...

You: Which products in the catalog are out of stock?
Agent:   [tool] query_database(...) -> name | price | in_stock / Widget C | 9.75 | 0
Agent: Widget C is currently out of stock.
```

## Testing without an API key (this is the part worth highlighting)

`tests/fake_llm.py` implements a tiny fake that mimics the exact shape of
an OpenAI SDK response (`response.choices[0].message.tool_calls[i].function.name`,
etc.) and plays back a **scripted** sequence of LLM responses. This means
`tests/test_agent.py` exercises the **real** `agent.py` loop and the
**real** tool functions (real pandas, real SQLite) — only the LLM's
decisions are scripted, not the plumbing around it. That's what lets the
whole loop be tested deterministically, in CI, with no API cost and no
flakiness from a live model's non-determinism.

Tests cover:
- A full multi-step conversation (load CSV → aggregate → final answer)
- An unknown tool name failing gracefully instead of crashing
- The `max_iterations` safety limit actually stopping a runaway loop
- A direct answer with no tool calls at all
- The safe calculator tool actually computing a real result

## Key techniques demonstrated

- Manual implementation of the OpenAI **function-calling** / tool-use
  protocol (the same pattern LangChain, AutoGPT-style agents, etc. are
  built on top of)
- **Memory** management for multi-turn context, with trimming so a long
  conversation doesn't grow the prompt unbounded
- **Tool safety**: an AST-based calculator (no `eval()`), a SQL guard that
  rejects anything but `SELECT`, and a `max_iterations` cap against
  runaway loops
- **Testable agent design**: the agent's dependency on the LLM client is
  injected, so a deterministic fake can stand in for it in tests — a
  pattern that matters a lot in real agent codebases, which are otherwise
  notoriously hard to test
- Multiple real external tool categories: a dataframe (pandas), a database
  (SQLite), and a live web API (DuckDuckGo search)

## Possible extensions

- Swap the OpenAI client for Anthropic's Messages API (`tool_use` content
  blocks) — the loop structure in `agent.py` is provider-agnostic in spirit;
  only `llm_client.py` and the message-shape glue in `memory.py` would change
- Add a vector-store "document Q&A" tool for a RAG-style chatbot variant
- Add streaming responses for a more responsive CLI/UI
- Wrap the agent behind the FastAPI pattern from the sentiment-analysis
  project, so it's callable as a web service, not just a CLI

---
*Built as part of an AI/ML portfolio — LLM tool calling, agent design, testable AI systems.*
