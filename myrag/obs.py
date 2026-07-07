"""Central logging setup — console + rotating daily file. `log everything`."""
from __future__ import annotations
import logging
import os
import sys
from datetime import datetime

_CONFIGURED: set[str] = set()

# Project root = parent of the `myrag` package dir.
from myrag import config

LOG_DIR = str(config.LOG_DIR)


def get_logger(name: str = "myrag", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if name in _CONFIGURED:
        return logger

    logger.setLevel(level)
    logger.propagate = False
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)-22s | %(message)s",
        datefmt="%H:%M:%S",
    )

    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    os.makedirs(LOG_DIR, exist_ok=True)
    fh = logging.FileHandler(
        os.path.join(LOG_DIR, f"myrag_{datetime.now():%Y%m%d}.log"), encoding="utf-8"
    )
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    _CONFIGURED.add(name)
    return logger
