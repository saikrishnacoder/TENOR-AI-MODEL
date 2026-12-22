"""Allow ``python -m mie``: delegate to the command-line interface."""

from mie.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
