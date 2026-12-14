"""
cli.py
------
Interactive command-line chat loop for the agent. Run:

    python cli.py

Type 'exit' to quit. Try things like:
    "Load data/sample_sales.csv and tell me the average sales by region"
    "Which region sold the most units, and what's that as a percentage of total units?"
    "What products are in the knowledge database and which ones are out of stock?"
    "Search the web for the latest trends in customer churn prediction"
"""

import sys

sys.path.insert(0, "src")

from agent import Agent
from llm_client import get_openai_client
from memory import ConversationMemory

SYSTEM_PROMPT = """You are a helpful data analysis assistant with access to tools:
- load_csv / get_csv_schema / get_summary_stats / filter_and_aggregate: analyze a loaded CSV dataset
- query_database: run read-only SQL queries against a local database
- search_web: search the web for current information
- calculate: do arithmetic safely

Always use a tool to get real data or compute real numbers rather than guessing.
Be concise and cite the actual numbers the tools return."""


def main():
    client = get_openai_client()
    agent = Agent(client=client, model="gpt-4o-mini")
    memory = ConversationMemory(system_prompt=SYSTEM_PROMPT)

    print("AI Agent ready. Try: 'Load data/sample_sales.csv and tell me the average sales by region'")
    print("Type 'exit' to quit.\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        if not user_input:
            continue
        answer = agent.run(user_input, memory)
        print(f"Agent: {answer}\n")


if __name__ == "__main__":
    main()
