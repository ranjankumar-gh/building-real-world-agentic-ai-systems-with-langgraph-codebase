"""Chapter 18 - run Atlas's deep research agent, and say what it left open.

`missing` has the sources that are still open, and `not_needed` the ones that the lead
left out, with its reasons. Both come from the run's own list and not from its report. `thread_id`
names the conversation (Chapter 9), and `customer_id` says whose files the run reads and
writes (`research_namespace`)."""

from atlas.deep_research import deep_research_agent, left_open, not_needed


def run_deep_research(thread_id: str, customer_id: str, request: str) -> dict:
    result = deep_research_agent.invoke(
        {"messages": [{"role": "user", "content": request}]},
        config={"configurable": {"thread_id": thread_id, "customer_id": customer_id}},
    )
    return {
        **result,
        "missing": left_open(result),
        "not_needed": not_needed(result),
    }
