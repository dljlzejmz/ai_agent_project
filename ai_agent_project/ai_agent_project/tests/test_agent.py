"""
test_agent.py
-------------
Tests the agent LOOP end-to-end (tool selection -> execution -> feeding
results back -> final answer) using the FakeClient from fake_llm.py, so no
network access or API key is required.

Run:
    python -m unittest tests/test_agent.py -v
(from the project root)
"""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from agent import Agent
from fake_llm import FakeClient, FakeMessage, FakeToolCall
from memory import ConversationMemory


class TestAgentLoop(unittest.TestCase):
    def test_executes_tool_calls_and_returns_final_answer(self):
        # Arrange: a tiny real CSV the agent will actually load and query.
        tmp_dir = tempfile.mkdtemp()
        csv_path = os.path.join(tmp_dir, "mini_sales.csv")
        with open(csv_path, "w") as f:
            f.write("region,sales\nNorth,100\nSouth,200\nNorth,150\n")

        # Scripted LLM behavior:
        #   step 1 -> ask to call load_csv
        #   step 2 -> ask to call filter_and_aggregate
        #   step 3 -> give the final text answer (no more tool calls)
        scripted = [
            FakeMessage(tool_calls=[
                FakeToolCall("call_1", "load_csv", json.dumps({"path": csv_path}))
            ]),
            FakeMessage(tool_calls=[
                FakeToolCall("call_2", "filter_and_aggregate", json.dumps({
                    "filter_expr": "", "group_by": "region",
                    "agg_column": "sales", "agg_func": "mean",
                }))
            ]),
            FakeMessage(content="North's average sales are 125.0 and South's are 200.0."),
        ]
        client = FakeClient(scripted)
        agent = Agent(client=client, verbose=False)
        memory = ConversationMemory(system_prompt="You are a data analysis assistant.")

        # Act
        answer = agent.run("What's the average sales per region?", memory)

        # Assert: the final answer came through...
        self.assertIn("125.0", answer)
        self.assertIn("200.0", answer)
        # ...exactly 3 LLM round trips happened (2 tool-call steps + final)...
        self.assertEqual(len(client.chat.completions.calls), 3)
        # ...and the REAL tool results (from REAL pandas execution) made it
        # into memory as 'tool' role messages.
        tool_messages = [m for m in memory.get_messages() if m.get("role") == "tool"]
        self.assertEqual(len(tool_messages), 2)
        self.assertIn("Loaded", tool_messages[0]["content"])
        self.assertIn("North", tool_messages[1]["content"])
        self.assertIn("125", tool_messages[1]["content"])

    def test_unknown_tool_name_does_not_crash_the_loop(self):
        scripted = [
            FakeMessage(tool_calls=[FakeToolCall("call_1", "not_a_real_tool", "{}")]),
            FakeMessage(content="I couldn't find that tool, so I can't help with that request."),
        ]
        client = FakeClient(scripted)
        agent = Agent(client=client, verbose=False)
        memory = ConversationMemory(system_prompt="test")

        answer = agent.run("do something weird", memory)

        self.assertEqual(answer, "I couldn't find that tool, so I can't help with that request.")
        tool_messages = [m for m in memory.get_messages() if m.get("role") == "tool"]
        self.assertEqual(len(tool_messages), 1)
        self.assertIn("unknown tool", tool_messages[0]["content"].lower())

    def test_max_iterations_safety_limit_is_respected(self):
        # Every scripted response asks for ANOTHER tool call -- the agent
        # must stop after max_iterations rather than looping forever.
        scripted = [
            FakeMessage(tool_calls=[FakeToolCall(f"call_{i}", "calculate", json.dumps({"expression": "1+1"}))])
            for i in range(10)
        ]
        client = FakeClient(scripted)
        agent = Agent(client=client, max_iterations=3, verbose=False)
        memory = ConversationMemory(system_prompt="test")

        answer = agent.run("loop forever please", memory)

        self.assertIn("maximum number of reasoning steps", answer)
        self.assertEqual(len(client.chat.completions.calls), 3)

    def test_direct_answer_with_no_tool_calls(self):
        # Simplest case: the LLM answers directly, no tools needed at all.
        scripted = [FakeMessage(content="Hi! How can I help you today?")]
        client = FakeClient(scripted)
        agent = Agent(client=client, verbose=False)
        memory = ConversationMemory(system_prompt="test")

        answer = agent.run("hello", memory)

        self.assertEqual(answer, "Hi! How can I help you today?")
        self.assertEqual(len(client.chat.completions.calls), 1)

    def test_calculate_tool_is_actually_executed(self):
        # Confirms the AST-based safe calculator really computes, not just
        # that the plumbing passes strings around.
        scripted = [
            FakeMessage(tool_calls=[
                FakeToolCall("call_1", "calculate", json.dumps({"expression": "(120 - 95) / 95 * 100"}))
            ]),
            FakeMessage(content="That's about a 26.3% increase."),
        ]
        client = FakeClient(scripted)
        agent = Agent(client=client, verbose=False)
        memory = ConversationMemory(system_prompt="test")

        agent.run("what's the percentage change from 95 to 120?", memory)

        tool_messages = [m for m in memory.get_messages() if m.get("role") == "tool"]
        self.assertAlmostEqual(float(tool_messages[0]["content"]), 26.315789473684212, places=5)


if __name__ == "__main__":
    unittest.main()
