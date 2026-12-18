"""Load config.yaml and give every module the same paths."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


def path(name):
    """Return a project folder or file from the `paths` section of config.yaml."""
    return ROOT / CONFIG["paths"][name]
