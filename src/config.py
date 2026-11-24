"""Load an experiment config (experiments/*.json) and resolve its paths."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# v2 (section merging, 109 chunks) is the default; v1 (177 chunks) is kept as a baseline.
# See docs/research_log.md, 2026-11-24.
DEFAULT_CONFIG = ROOT / "experiments" / "retrieval_v2.json"


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else DEFAULT_CONFIG
    cfg = json.loads(path.read_text(encoding="utf-8"))
    cfg["paths"] = {k: ROOT / v for k, v in cfg["paths"].items()}
    cfg["_config_path"] = str(path)
    return cfg
