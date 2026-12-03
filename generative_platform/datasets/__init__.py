"""Compatibility namespace for the toolkit datasets package."""

from pathlib import Path

__path__ = [str(Path(__file__).resolve().parents[2] / "datasets")]
