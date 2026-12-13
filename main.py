"""
Main entry point for DocuMind - Intelligent Document RAG Assistant.

Run this file from the project root in your VS Code PowerShell terminal:
    python main.py
"""

import sys

from cli.menu import run_cli
from config.settings import Settings
from orchestration.workflow import DocuMindOrchestrator


def main() -> int:
    """Initialize settings, orchestrator, and start the CLI."""
    try:
        settings = Settings.from_env()
        orchestrator = DocuMindOrchestrator(settings=settings)
        run_cli(orchestrator)
        return 0
    except KeyboardInterrupt:
        print("\n\nInterrupted by user. Exiting DocuMind.")
        return 0
    except Exception as exc:
        print(f"Fatal startup error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
