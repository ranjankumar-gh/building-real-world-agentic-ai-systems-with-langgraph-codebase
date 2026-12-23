"""Chapter 6, "Conditional Edges and Dynamic Control Flow": the searches one
question is worth.

A loop that repeats the same search of the same articles gets the same answer.
So every pass of Atlas's Retrieve step asks something different: the question as
the customer put it, then its main words, and then, if only one main word is
left, the main words of the customer's last two messages. "What's the window?"
leaves out what it's about. "Do you sell submarines?" doesn't, and adding the
message before it would find the last question's article again. When there's no
different search left, `next_search` returns None and the loop has a reason to
stop before its limit.

No model is involved, so the loop can be tested offline. A model could write the
second and third searches instead; the loop's exits stay the same.
"""

import re

from atlas.tools import text_of

FILLER = frozenset(
    "a an and are be can could do does for from get had have how i i'd i'm in is it "
    "like me my of on or our please so that the there this to want was we what what's "
    "when where which will with would you your".split()
)


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower().replace("\u2019", "'"))


def main_words(text: str) -> str:
    return " ".join(word for word in _words(text) if word not in FILLER)


def _customer_texts(messages: list) -> list[str]:
    texts = []
    for message in messages:
        if getattr(message, "type", None) == "human":
            texts.append(text_of(message))
        elif isinstance(message, dict) and message.get("role") == "user":
            texts.append(str(message.get("content", "")))
    return texts


def searches(messages: list) -> list[str]:
    """Up to three different searches for the newest question, closest first."""
    said = _customer_texts(messages)[-2:]
    if not said:
        return []
    asked = said[-1]
    tries = [asked, main_words(asked)]
    if len(tries[1].split()) == 1:  # too little to go on: add the message before
        tries.append(main_words(" ".join(said)))
    different: dict[str, str] = {}
    for text in tries:
        different.setdefault(" ".join(_words(text)), text)
    different.pop("", None)
    return list(different.values())


def next_search(messages: list, done: int) -> str | None:
    """The search to try after `done` of them, or None if nothing new is left."""
    left = searches(messages)[done:]
    return left[0] if left else None
