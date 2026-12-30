"""Chapter 24, "Patterns from Production" - how long does Atlas wait for its model?

Every model that Atlas builds comes from `claude`, so there's one place for the limit.
Without one, LangChain's `ChatAnthropic` tells Anthropic's client to wait for as long as
it takes. The client has a limit of ten minutes of its own, and never gets to use it.

The limit is on silence, and it starts again with each piece of an answer that comes in.
Atlas asks for its answers whole, so there it's the time for the answer. With a stream
that sends something now and then, an answer can take longer.

- Resolve's client tries three times, so one silent call takes 30 minutes and about two
  seconds. Then a person gets the customer. Until then, her conversation is busy, and
  `forget` and `hold` are refused.
- Triage's client doesn't repeat, and its step does. That makes the same three tries, and
  then a person gets her, too.
- A run can call the model several times, and each call has a limit of its own.
- A call that was given up may still be on the bill, and no count in Atlas has it.
- A stop waits for the call, too. So does a copy that's told to leave, and its time is up
  long before (Chapter 22). Another copy carries that run on, and asks again.

Ten minutes is a guess. A whole answer of 16,000 tokens takes minutes, so before you set
a shorter limit, measure how long your longest answers take.

`atlas/naive.py` and `atlas/hello.py` don't use this. The first is Chapter 1's draft
without any limits, and the second is Chapter 2's first agent.
"""

from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

SECONDS = 600.0


def claude(**settings: Any) -> BaseChatModel:
    return init_chat_model("claude-sonnet-5", timeout=SECONDS, **settings)
