"""
Compatibility wrapper for the legacy runner name.

Use `telegram_agent_runner.py` as the canonical entrypoint.
"""

from telegram_agent_runner import main


if __name__ == "__main__":
    main()
