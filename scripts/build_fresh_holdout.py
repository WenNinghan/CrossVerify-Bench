"""Build the frozen 24-question holdout, including executable integer reference answers."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crossverify.holdout import build_fresh_holdout_bank

BANK = ROOT / "data" / "fresh_holdout.json"


def build():
    """Build the deterministic 24-question holdout bank."""
    return build_fresh_holdout_bank()


if __name__ == "__main__":
    BANK.parent.mkdir(exist_ok=True)
    BANK.write_text(json.dumps(build(), indent=2, ensure_ascii=False) + "\n", encoding="utf8")
