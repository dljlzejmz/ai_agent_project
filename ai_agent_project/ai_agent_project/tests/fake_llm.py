"""
fake_llm.py
-----------
A minimal fake that mimics the shape of the OpenAI SDK's
`client.chat.completions.create(...)` response, just enough for agent.py
to work against it unmodified. This lets the agent LOOP itself (tool
selection, execution, feeding results back, final answer) be tested
deterministically, with zero network access and no API key -- the exact
same agent.py code path runs in tests and in production.

Usage: build a FakeClient with a list of "scripted" FakeMessage objects.
Each call to .chat.completions.create() pops the next one off the script,
in order -- simulating what the real LLM would have said at each step.
"""


class FakeFunctionCall:
    def __init__(self, name: str, arguments: str):
        self.name = name
        self.arguments = arguments  # JSON string, exactly like the real SDK


class FakeToolCall:
    def __init__(self, call_id: str, name: str, arguments: str):
        self.id = call_id
        self.function = FakeFunctionCall(name, arguments)


class FakeMessage:
    def __init__(self, content: str = None, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls


class FakeChoice:
    def __init__(self, message: FakeMessage):
        self.message = message


class FakeResponse:
    def __init__(self, message: FakeMessage):
        self.choices = [FakeChoice(message)]


class _ScriptedCompletions:
    def __init__(self, scripted_messages):
        self._script = list(scripted_messages)
        self.calls = []  # records every call's kwargs, for assertions in tests

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if not self._script:
            raise RuntimeError("Fake LLM script exhausted: no more scripted responses.")
        return FakeResponse(self._script.pop(0))


class _FakeChatNamespace:
    def __init__(self, completions):
        self.completions = completions


class FakeClient:
    """Mimics `openai.OpenAI()`'s `.chat.completions.create(...)` shape."""

    def __init__(self, scripted_messages):
        self.chat = _FakeChatNamespace(_ScriptedCompletions(scripted_messages))
