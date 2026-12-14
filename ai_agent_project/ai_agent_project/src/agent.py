"""
agent.py
--------
The agent loop itself, written BY HAND -- no LangChain -- implementing the
standard "tool calling" pattern used by modern LLM APIs (OpenAI,
OpenAI-compatible endpoints, etc.):

    1. Send the conversation history + available tool schemas to the LLM.
    2. If the LLM's response includes tool_calls, execute each tool locally
       and feed its result back as a "tool" role message.
    3. Repeat until the LLM responds with plain text (no more tool calls),
       or a max-iteration safety limit is hit (never loop forever).

This loop works with ANY client whose `.chat.completions.create(...)` call
returns an OpenAI-SDK-shaped response -- a real OpenAI client in
production, or a scripted fake client in tests (see tests/fake_llm.py).
That's what makes this exact code both the real agent AND the thing under
test, without mocking out the interesting logic.
"""

import json

from tools import TOOL_FUNCTIONS, TOOL_SCHEMAS


class Agent:
    def __init__(self, client, model: str = "gpt-4o-mini", max_iterations: int = 6,
                 tool_functions=None, tool_schemas=None, verbose: bool = True):
        self.client = client
        self.model = model
        self.max_iterations = max_iterations
        self.tool_functions = tool_functions or TOOL_FUNCTIONS
        self.tool_schemas = tool_schemas or TOOL_SCHEMAS
        self.verbose = verbose

    def run(self, user_input: str, memory) -> str:
        """Runs one full user turn: may involve several tool-calling round trips."""
        memory.add_user_message(user_input)

        for _ in range(self.max_iterations):
            response = self.client.chat.completions.create(
                model=self.model,
                messages=memory.get_messages(),
                tools=self.tool_schemas,
                tool_choice="auto",
            )
            message = response.choices[0].message
            memory.add_assistant_message(message)

            tool_calls = getattr(message, "tool_calls", None)
            if not tool_calls:
                return message.content or ""

            for tool_call in tool_calls:
                result = self._execute_tool(tool_call)
                if self.verbose:
                    print(f"  [tool] {tool_call.function.name}({tool_call.function.arguments}) -> {result[:200]}")
                memory.add_tool_result(tool_call.id, result)

        return "Reached the maximum number of reasoning steps without a final answer."

    def _execute_tool(self, tool_call) -> str:
        name = tool_call.function.name
        try:
            args = json.loads(tool_call.function.arguments or "{}")
        except json.JSONDecodeError:
            return f"Error: could not parse arguments for tool '{name}'."

        func = self.tool_functions.get(name)
        if func is None:
            return f"Error: unknown tool '{name}'."

        try:
            return str(func(**args))
        except Exception as e:
            return f"Error running tool '{name}': {e}"
