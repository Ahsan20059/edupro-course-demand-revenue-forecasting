"""Compatibility entry point for deployments configured with this script."""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from app import run

    run()
