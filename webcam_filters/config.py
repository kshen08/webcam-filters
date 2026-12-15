"""Configuration loading/saving.

``config.default.json`` (committed) holds every tunable with its default value.
``config.json`` (git-ignored) is the user's personal copy: it is created on first
launch, any keys missing from it are filled in from the defaults, and the control
panel writes its last-used settings back into it.
"""

from __future__ import annotations

import copy
import json
import threading
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.default.json"
USER_CONFIG_PATH = PROJECT_ROOT / "config.json"


def _deep_merge(base: dict, override: dict) -> dict:
    """Return ``base`` updated recursively with ``override``."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def resolve_path(path: str | Path) -> Path:
    """Resolve a config path relative to the project root."""
    p = Path(path).expanduser()
    return p if p.is_absolute() else PROJECT_ROOT / p


class Config:
    """Thread-safe nested-dict config with dotted-key access."""

    def __init__(self, path: Path = USER_CONFIG_PATH, default_path: Path = DEFAULT_CONFIG_PATH):
        self.path = Path(path)
        self.default_path = Path(default_path)
        self._lock = threading.RLock()
        defaults = json.loads(self.default_path.read_text())
        user: dict = {}
        if self.path.exists():
            try:
                user = json.loads(self.path.read_text())
            except json.JSONDecodeError as exc:
                print(f"[config] {self.path} is not valid JSON ({exc}); using defaults.")
        self._data = _deep_merge(defaults, user)
        if not self.path.exists():
            self.save()

    def get(self, dotted: str, default: Any = None) -> Any:
        with self._lock:
            node: Any = self._data
            for part in dotted.split("."):
                if not isinstance(node, dict) or part not in node:
                    return default
                node = node[part]
            return copy.deepcopy(node)

    def set(self, dotted: str, value: Any) -> None:
        with self._lock:
            parts = dotted.split(".")
            node = self._data
            for part in parts[:-1]:
                node = node.setdefault(part, {})
            node[parts[-1]] = value

    def section(self, name: str) -> dict:
        return self.get(name, {}) or {}

    def save(self) -> None:
        with self._lock:
            text = json.dumps(self._data, indent=2)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(text + "\n")
        tmp.replace(self.path)
