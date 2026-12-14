"""
memory.py
---------
A simple conversation memory manager: keeps the running list of messages
(system, user, assistant, tool) that gets sent back to the LLM on every
turn. LLM APIs are stateless, so the agent has no memory of earlier turns
unless the full history (or a summary of it) is resent on every call --
that resending IS the agent's "memory".

Includes basic trimming so long conversations don't grow the prompt
unbounded (keeps the system prompt + the most recent N messages).
"""


class ConversationMemory:
    def __init__(self, system_prompt: str, max_messages: int = 30):
        self.system_prompt = system_prompt
        self.max_messages = max_messages
        self.messages = [{"role": "system", "content": system_prompt}]

    def add_user_message(self, content: str):
        self.messages.append({"role": "user", "content": content})
        self._trim()

    def add_assistant_message(self, message):
        """
        `message` is an OpenAI-SDK-shaped message object (real or fake, see
        tests/fake_llm.py) with .content and optionally .tool_calls. We
        store a plain dict so memory itself has no dependency on any
        specific SDK's object types.
        """
        entry = {"role": "assistant", "content": message.content or ""}
        tool_calls = getattr(message, "tool_calls", None)
        if tool_calls:
            entry["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in tool_calls
            ]
        self.messages.append(entry)
        self._trim()

    def add_tool_result(self, tool_call_id: str, result: str):
        self.messages.append({"role": "tool", "tool_call_id": tool_call_id, "content": str(result)})
        self._trim()

    def get_messages(self):
        return self.messages

    def _trim(self):
        # Always keep the system prompt (index 0); drop the oldest
        # exchanges first once we exceed the cap.
        if len(self.messages) > self.max_messages:
            overflow = len(self.messages) - self.max_messages
            self.messages = [self.messages[0]] + self.messages[1 + overflow:]
