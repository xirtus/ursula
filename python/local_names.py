"""Map this repository's names to the names training files have on this computer.

The code uses neutral names (``chiffon``, ``refsynth``, ``custom_silence``). Audio and cached
features made earlier may sit on disk under other names. List those in a private JSON file that
maps the neutral name to the name on disk, and nothing has to be renamed or rebuilt:

    {"chiffon": "name-on-disk", "cache_custom": "folder-on-disk"}

The file is ``$URSULA_LOCAL_NAMES``, or ``~/.config/ursula/local_names.json``. Without it every
name stays as it is. Never commit it.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Dict

DEFAULT_PATH = Path.home() / ".config" / "ursula" / "local_names.json"


@lru_cache(maxsize=1)
def _names() -> Dict[str, str]:
    path = Path(os.environ.get("URSULA_LOCAL_NAMES") or DEFAULT_PATH)
    if not path.is_file():
        return {}
    return {str(k): str(v) for k, v in json.loads(path.read_text(encoding="utf-8")).items()}


def _swap(name: str, table: Dict[str, str]) -> str:
    """Replace the longest known name that `name` starts with, as a whole word."""
    for key in sorted(table, key=len, reverse=True):
        if name == key or (name.startswith(key) and name[len(key)] in "_-."):
            return table[key] + name[len(key):]
    return name


def on_disk(name: str) -> str:
    """The name a file, folder or symbol has on this computer."""
    return _swap(name, _names())


def from_disk(name: str) -> str:
    """The neutral name for a file or folder found on this computer."""
    return _swap(name, {v: k for k, v in _names().items()})
