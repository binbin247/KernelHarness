"""Allow running `python -m nano_kernel_agent` directly."""

from nano_kernel_agent.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
