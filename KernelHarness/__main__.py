"""Allow running `python -m KernelHarness` directly."""

from KernelHarness.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
