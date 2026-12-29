"""Chapter 21, "Evaluation and Testing" - a made-up world for Atlas to be tested in.

A test runs the whole agent, and the agent acts: it pays refunds, closes tickets, and
writes to customers. Inside `pretend()`, each function that acts is swapped for one that
only writes down what it was asked to do. So nothing real happens, even after you put
your own service behind `charge_refund`, and each try starts from the same tickets.

`changed` is that list. Like the real service, the pretend one pays a name once, so a
refund that's paid under two names is in the list twice.

What's swapped, and what isn't:

- everything that acts, and the tickets it acts on, because a lookup has to agree with
  the change before it;
- the searches run as they are, on the companion's made-up pages, so a search that's
  broken still shows. The lamp's page is added here. With your own search behind them,
  they read the real thing, which costs a call and changes nothing;
- so a mistake in a service itself can't show here. If `charge_refund` paid ten times
  the amount, every case would still pass. tests/test_effects.py is for that.

If Resolve gets a tool that acts and has no stand-in, `pretend` refuses to start.

The swap holds for the whole process, so never use this inside a server that has real
customers: their refunds would be written down and not paid.
"""

from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from threading import RLock
from unittest.mock import patch

from atlas import agent, graph, tools
from atlas.effects import receipt_text
from atlas.planted import RIGHT_PAGE

ONE_WORLD = RLock()  # the swap is for the whole process, so one world at a time


class World:
    """Tickets that don't exist, and a list of everything that was done to them."""

    def __init__(self) -> None:
        self.changed: list[str] = []
        self.paid: dict[str, str] = {}
        self.tickets = {"T-1001": {"status": "open", "priority": "normal", "notes": []}}
        self.acts: dict[str, Callable] = {
            "set_ticket_status": self.set_ticket_status,
            "send_checkin": tools._SLA_TICKETS.send_message,
        }
        self.looks: dict[str, Callable] = {
            "lookup_ticket": self.lookup_ticket,
            "list_at_risk_tickets": tools._SLA_TICKETS.at_risk,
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


@contextmanager
def pretend() -> Iterator[World]:
    """Inside this block, nothing that Atlas does is real."""
    world = World()
    unknown = {t.name for t in agent.RESOLVE_TOOLS} - set(tools.READS) - set(world.acts)
    if unknown:
        raise RuntimeError(f"no stand-in for {sorted(unknown)}: it would act for real")
    with ONE_WORLD, ExitStack() as swaps:
        swaps.enter_context(patch.object(graph, "charge_refund", world.charge_refund))
        for name, stand_in in {**world.acts, **world.looks}.items():
            swaps.enter_context(patch.object(getattr(tools, name), "func", stand_in))
        swaps.enter_context(patch.dict(tools._WEB, {"lamp to germany": RIGHT_PAGE}))
        yield world
