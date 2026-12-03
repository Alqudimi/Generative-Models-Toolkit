"""Compatibility namespace for the toolkit evaluation package."""

from pathlib import Path

__path__ = [str(Path(__file__).resolve().parents[2] / "evaluation")]
