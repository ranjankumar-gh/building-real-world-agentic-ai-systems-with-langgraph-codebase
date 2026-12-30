"""Chapter 23, "Security, Privacy, and Governance" - the only way in from outside.

`Copy` (Chapter 22) believes the customer's number and the approver's name. `Door` stands
in front of it, and your web server calls nothing else. Whoever calls hands over a token,
and never a number or a name of their own:

- `prove` turns a token into a `Pass`, or into None. It's your login. `signed` is a
  stand-in with the standard library, for trying things out: it can't take a token back
  before its time is up, and a real login can.
- the owner and the amount of a ticket come from the ticket system, and never from the
  request.
- only a lead approves, starts again, and erases. Any colleague may stop. The name that's
  written down is the one on the pass, whatever the answer says.
- an answer to a refund has to bring back what the person was shown.
- before a colleague's decision takes effect, a line is written, and a second one says
  what came of it (`atlas/audit.py`).

What it doesn't do. It isn't a web server, and it limits no tries. Whoever has the
program's memory or the database's password goes around it. So does LangGraph's Agent
Server, which has checks of its own in `atlas/auth.py`.
"""

import hashlib
import hmac
import json
from base64 import urlsafe_b64decode, urlsafe_b64encode
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from time import time

from atlas.audit import EVERYBODY, write_line
from atlas.containment import give_back, revoke
from atlas.erasure import ErasureReport
from atlas.live import NotTheirs, owner, watch
from atlas.memory import SAFE_ID
from atlas.serve import Copy, on

STAFF = {"support_agent", "support_lead"}
LEAD = {"support_lead"}


class NotAllowed(Exception):
    """No pass, an old one, or one that isn't good for this."""


@dataclass(frozen=True)
class Pass:
    """What the login proved. A customer's `name` is the customer's number."""

    name: str
    role: str


class Door:
    def __init__(
        self,
        copy: Copy,
        prove: Callable[[str], Pass | None],
        ticket_of: Callable[[str], dict | None],
    ) -> None:
        self.copy, self.prove, self.ticket_of = copy, prove, ticket_of
        self.store = copy.atlas.store

    def let_in(self, token: str, roles: set[str]) -> Pass:
        who = self.prove(token)
        if who is None or who.role not in roles or not SAFE_ID.fullmatch(who.name):
            raise NotAllowed
        return who

    # --- For the customer -------------------------------------------------------

    def message(
        self, token: str, text: str, chat: str | None = None, about: str | None = None
    ) -> str:
        """`about` is the number of a ticket. Whose it is, the ticket system says."""
        who = self.let_in(token, {"customer"})
        ticket = self.ticket_of(about) if about else None
        if about and ticket is None:
            raise NotTheirs(chat)  # the same as for somebody else's
        return self.copy.message(chat, who.name, text, ticket)

    def watch(self, token: str, chat: str) -> Iterator[str]:
        return watch(self.copy.atlas, chat, self.let_in(token, {"customer"}).name)

    # --- For a colleague --------------------------------------------------------

    def answer(self, token: str, chat: str, question_id: str, said: dict) -> str:
        """A lead's yes or no, under the name that the login proved."""
        who = self.let_in(token, LEAD)
        saved = self.copy.atlas.get_state(on(chat))
        asked = next((i for i in saved.interrupts if i.id == question_id), None)
        if asked is None:
            return "not waiting"
        if "decisions" not in said:  # about money: what did you see?
            if not said.get("shown"):
                return "unusable"
            said = {**said, "by": who.name}
        about = {"chat": chat, "question": question_id}
        customer_id = owner(saved)
        self.write(customer_id, "answered", who, said=kinds(said), **about)
        came_to = self.copy.answer(chat, question_id, said)
        self.write(customer_id, "answer came to", who, result=came_to, **about)
        return came_to

    def stop(self, token: str, customer_id: str | None = None) -> None:
        """Nothing more happens for this customer, or for anybody. A run that's going
        ends before its next model call, tool, or payment."""
        who = self.let_in(token, STAFF)
        to = subject(customer_id)
        self.write(customer_id, "stopped", who)
        revoke(self.store, to, f"stopped by {who.name}")

    def go_on(self, token: str, customer_id: str | None = None) -> None:
        who = self.let_in(token, LEAD)
        to = subject(customer_id)
        self.write(customer_id, "allowed again", who)
        give_back(self.store, to)

    def forget(self, token: str, customer_id: str) -> ErasureReport:
        """Keep a list of the numbers outside this database, for the day when you put
        back a backup. This one would be as old as the backup."""
        who = self.let_in(token, LEAD)
        subject(customer_id)
        self.write(customer_id, "erasure began", who)
        report = self.copy.forget(customer_id)
        self.write(customer_id, "erased", who)
        return report

    def write(self, customer_id: str | None, event: str, who: Pass, **facts) -> None:
        write_line(self.store, customer_id, event, who.name, **facts)


def subject(customer_id: str | None) -> str:
    """None is everybody. An empty field on a form isn't."""
    if customer_id is not None and not SAFE_ID.fullmatch(customer_id):
        raise ValueError(f"unsafe customer id: {customer_id!r}")
    return EVERYBODY if customer_id is None else customer_id


def kinds(said: dict) -> str:
    """"approve", or "reject, approve" for several. A reason is the person's own words,
    and it may be about the customer, so it isn't kept."""
    given = said.get("decisions") or [said]
    known = {"approve", "edit", "reject"}
    kind = [one.get("type") if isinstance(one, dict) else None for one in given]
    return ", ".join(one if one in known else "unknown" for one in kind)


# --- A stand-in for your login ---------------------------------------------------


def seal(key: bytes, body: bytes) -> str:
    return hmac.new(key, body, hashlib.sha256).hexdigest()


def token_for(key: bytes, who: Pass, seconds: float = 900) -> str:
    body = json.dumps({**asdict(who), "until": time() + seconds}).encode()
    return f"{urlsafe_b64encode(body).decode()}.{seal(key, body)}"


def signed(key: bytes) -> Callable[[str], Pass | None]:
    def prove(token: str) -> Pass | None:
        try:
            coded, given = token.split(".")
            body = urlsafe_b64decode(coded)
            if not hmac.compare_digest(seal(key, body).encode(), given.encode()):
                return None  # changed, or signed with another key
            says = json.loads(body)
        except ValueError:
            return None
        if says.pop("until") < time():
            return None
        return Pass(**says)

    return prove
