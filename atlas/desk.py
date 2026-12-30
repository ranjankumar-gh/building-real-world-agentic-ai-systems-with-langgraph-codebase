"""Chapter 27, "Capstone" - what SLA Watch needs from your ticket system and your mail.

Two calls, and nothing else: which customers are waiting for us, and send this. `Desk`
says what they have to look like. `PretendDesk` is a stand-in that keeps tickets in a
dictionary and writes down what it was asked to send."""

from typing import Protocol, TypedDict


class Waiting(TypedDict):
    """A ticket on which a customer waits for us, and not the other way around."""

    id: str
    customer: str
    since: float  # when she started to wait, in seconds since 1970, UTC
    version: int  # a new number each time that anything on the ticket changes


class Desk(Protocol):
    def waiting(self) -> list[Waiting]:
        """Every open ticket that waits for us. One that's closed, or that we have
        answered, isn't in it. If this can't be known, raise an error. Give it a time
        limit of a few seconds: while it hangs, Atlas's clock stands still."""

    def write(self, name: str, customer: str, text: str) -> None:
        """Send this to the address in your own records. `name` is the same for each try
        of one message, for a mail service that remembers names. Any error means that
        nobody knows whether it was sent. Give it a time limit, too, and raise an error
        when it's over. After that, it mustn't go on trying by itself."""


class PretendDesk:
    def __init__(self, tickets: list[Waiting]) -> None:
        self.tickets = {ticket["id"]: ticket for ticket in tickets}
        self.sent: list[tuple[str, str]] = []  # customer and text, once for each call

    def waiting(self) -> list[Waiting]:
        return [ticket.copy() for ticket in self.tickets.values()]

    def write(self, name: str, customer: str, text: str) -> None:
        self.sent.append((customer, text))

    def close(self, ticket: str) -> None:
        self.tickets.pop(ticket, None)

    def wrote_again(self, ticket: str) -> None:
        self.tickets[ticket]["version"] += 1
