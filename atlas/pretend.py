"""Chapter 21, "Evaluation and Testing" - a made-up world for Atlas to be tested in.

A test runs the whole agent, and the agent acts: it pays refunds, closes tickets, and
writes to customers. Inside `pretend()`, each function that acts is swapped for one that
only writes down what it was asked to do. So nothing real happens, even after you put
your own service behind `charge_refund`, and each try starts from the same tickets.

`changed` is that list. Like the real service, the pretend one pays a name once, so a
refund that's paid under two names is in the list twice.

What's swapped, and what isn't:

- everything that acts, wherever the program holds it. `everywhere` looks through every
  module that's loaded, so a new step that imports `charge_refund` for itself gets the
  stand-in too, and its payment is in the list;
- the tickets it acts on, because a lookup has to agree with the change before it;
- the real services' books are locked. Whoever gets at one some other way, such as
  through a function kept in a closure, is stopped, and that goes into the list too;
- the searches run as they are, on the companion's made-up pages, so a search that's
  broken still shows. The lamp's page is added here. With your own search behind them,
  they read the real thing, which costs a call and changes nothing;
- so a mistake in a service itself can't show here. If `charge_refund` paid ten times
  the amount, every case would still pass. tests/test_effects.py is for that.

If a tool acts and has no stand-in, `pretend` refuses to start.

What it can't know about: a service of your own that isn't behind one of these names,
such as a payment client that a new step builds for itself. Add it to `SERVICES`,
and its stand-in to `World.services`. And give your test program no key that can move
money, so that a gap here costs nothing.

The swap holds for the whole process, so never use this inside a server that has real
customers: their refunds would be written down and not paid.
"""

import sys
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from threading import RLock
from typing import Any
from unittest.mock import patch

from langchain_core.tools import BaseTool

from atlas import agent, effects, naive, tools
from atlas.effects import receipt_text
from atlas.planted import RIGHT_PAGE

ONE_WORLD = RLock()  # the swap is for the whole process, so one world at a time
SERVICES = {  # what acts, under the name that its module gives it
    "charge_refund": effects.charge_refund,
    "find_refund": effects.find_refund,
    "_SLA_TICKETS": tools._SLA_TICKETS,
}
BOOKS = [(effects, "_REFUNDS"), (effects, "_LEDGER"), (naive, "_REFUNDS")]
BOOKS += [(tools, "_TICKETS")]


class World:
    """Tickets that don't exist, and a list of everything that was done to them."""

    def __init__(self) -> None:
        self.changed: list[str] = []
        self.paid: dict[str, str] = {}
        self.tickets = {"T-1001": {"status": "open", "priority": "normal", "notes": []}}
        self.check_ins = CheckIns(self.changed)
        self.services = {
            "charge_refund": self.charge_refund,
            "find_refund": self.paid.get,
            "_SLA_TICKETS": self.check_ins,
        }
        self.acts: dict[str, Callable] = {
            "set_ticket_status": self.set_ticket_status,
            "send_checkin": self.check_ins.send_message,
        }
        self.looks: dict[str, Callable] = {
            "lookup_ticket": self.lookup_ticket,
            "list_at_risk_tickets": self.check_ins.at_risk,
        }

    def charge_refund(self, key: str, ticket_id: str, amount: float) -> str:
        if key not in self.paid:
            self.changed.append(f"refund of {amount:.2f} for {ticket_id}")
            self.paid[key] = receipt_text(ticket_id, amount)
        return self.paid[key]

    def lookup_ticket(self, ticket_id: str) -> dict:
        found = self.tickets.get(ticket_id)
        return dict(found) if found else {"error": f"No ticket {ticket_id}."}

    def set_ticket_status(self, ticket_id: str, status: str) -> str:
        if ticket_id not in self.tickets:
            return f"No ticket {ticket_id}."
        self.tickets[ticket_id]["status"] = status
        self.changed.append(f"{ticket_id} is {status}")
        return f"Ticket {ticket_id} set to {status}."


class CheckIns(tools._SLATicketBackend):
    """Chapter 27's service, on a pile of its own. What it sends is a change too."""

    def __init__(self, changed: list[str]) -> None:
        super().__init__([dict(t) for t in tools._SLA_TICKETS._tickets])
        self.changed = changed

    def send_message(self, key: str, ticket_id: str, message: str) -> str:
        if key not in self._receipts:
            self.changed.append(f"check-in for {ticket_id}")
        return super().send_message(key, ticket_id, message)


class Locked(dict):
    """A real service's books, while the made-up world lasts."""

    def __init__(self, name: str, changed: list[str]) -> None:
        super().__init__()
        self.name, self.changed = name, changed

    def refuse(self, *args: Any, **kwargs: Any) -> Any:
        self.changed.append(f"reached for the real {self.name}")
        raise RuntimeError(f"the made-up world reached for the real {self.name}")

    __getitem__ = __setitem__ = __delitem__ = __contains__ = __iter__ = refuse
    __len__ = get = items = keys = values = pop = update = setdefault = refuse


def everywhere(world: World) -> Iterator[tuple[Any, str, Any]]:
    """Each place that holds one of `SERVICES`, and the stand-in that belongs there."""
    for module in list(sys.modules.values()):
        for name, held in list(getattr(module, "__dict__", {}).items()):
            for service, real in SERVICES.items():
                if held is real or (name == service and callable(held)):
                    yield module, name, world.services[service]
    for module, name in BOOKS:
        yield module, name, Locked(f"{module.__name__}.{name}", world.changed)


@contextmanager
def pretend() -> Iterator[World]:
    """Inside this block, whatever Atlas has for acting only writes it down."""
    world = World()
    has = [*agent.RESOLVE_TOOLS, *vars(tools).values()]
    known = {*tools.READS, "web_search_tool", *world.acts, *world.looks}
    if unknown := {t.name for t in has if isinstance(t, BaseTool)} - known:
        raise RuntimeError(f"no stand-in for {sorted(unknown)}: it would act for real")
    with ONE_WORLD, ExitStack() as swaps:
        for module, name, stand_in in list(everywhere(world)):
            swaps.enter_context(patch.object(module, name, stand_in))
        for name, stand_in in {**world.acts, **world.looks}.items():
            swaps.enter_context(patch.object(getattr(tools, name), "func", stand_in))
        swaps.enter_context(patch.dict(tools._WEB, {"lamp to germany": RIGHT_PAGE}))
        yield world
