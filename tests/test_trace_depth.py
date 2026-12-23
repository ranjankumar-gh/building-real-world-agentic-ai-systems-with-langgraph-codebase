"""An address must be masked however deep it sits in a run's inputs or outputs.

LangSmith's anonymizer stops ten containers down by default. A tool call's
arguments start several levels in, so nesting of a few more was enough to
export an address unmasked.
"""

import pytest

from atlas.tracing import mask_email


def nest(value: str, depth: int) -> dict:
    node: dict | str = value
    for _ in range(depth):
        node = {"child": node}
    return node


@pytest.mark.parametrize("depth", [1, 5, 9, 10, 11, 25, 200])
def test_address_is_masked_at_any_depth(depth: int) -> None:
    masked = str(mask_email(nest("write to jane@example.com", depth)))
    assert "jane@example.com" not in masked
    assert "[REDACTED_EMAIL]" in masked
