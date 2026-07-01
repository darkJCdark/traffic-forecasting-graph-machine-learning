"""Loads and exposes protocol.yaml — the frozen contract every model and the
evaluator must obey. This module never hardcodes a value that protocol.yaml
already specifies.
"""

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = REPO_ROOT / "protocol.yaml"


def load_protocol(path: Path = PROTOCOL_PATH) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)
