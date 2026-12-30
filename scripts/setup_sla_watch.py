"""Chapter 27: SLA Watch's tables, made once for each release and never by the program.

Run it after `scripts/setup_checkpointer.py` and `scripts/setup_store.py`:

    uv run python -m scripts.setup_sla_watch
"""

import sys

from atlas.sla_watch import set_up
from scripts.setup_checkpointer import resolve_dsn


def main() -> int:
    try:
        set_up(resolve_dsn())
    except Exception as exc:  # the address has a password in it, so it isn't printed
        print(f"FAILED: {type(exc).__name__}", file=sys.stderr)
        return 1
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
