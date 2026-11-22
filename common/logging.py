"""Logging setup plus a helper that writes the config next to every result."""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S"))
        logger.addHandler(h)
        logger.setLevel(level)
        logger.propagate = False
    return logger


def save_json_with_config(path: str | Path, result: dict, config: dict) -> None:
    """Write a result file that always carries the config that produced it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"config": config, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "result": result}
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
