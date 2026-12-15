"""Tiny plugin registry used for transitions and gestures.

Each plugin package (``transitions/``, ``gestures/``) creates a ``Registry`` and
auto-imports every module inside it, so dropping a new file that uses the
``@registry.register`` decorator is all it takes to make an option appear in the
control panel.
"""

from __future__ import annotations

import importlib
import pkgutil
from typing import Generic, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    def __init__(self, kind: str):
        self.kind = kind
        self._items: dict[str, type[T]] = {}

    def register(self, cls: type[T]) -> type[T]:
        """Class decorator. The class must define ``name`` and ``display_name``."""
        name = getattr(cls, "name", None)
        if not name:
            raise ValueError(f"{cls.__name__} must define a non-empty 'name' attribute")
        if name in self._items and self._items[name] is not cls:
            raise ValueError(f"Duplicate {self.kind} name {name!r}")
        self._items[name] = cls
        return cls

    def get(self, name: str) -> type[T]:
        try:
            return self._items[name]
        except KeyError:
            raise KeyError(f"Unknown {self.kind} {name!r}. Available: {self.names()}") from None

    def names(self) -> list[str]:
        return list(self._items)

    def choices(self) -> list[tuple[str, str]]:
        """``[(name, display_name), ...]`` in registration order, for dropdowns."""
        return [(n, getattr(c, "display_name", n)) for n, c in self._items.items()]

    def __contains__(self, name: str) -> bool:
        return name in self._items

    def __len__(self) -> int:
        return len(self._items)


def autoload(package_name: str, package_path) -> None:
    """Import every non-private module in a package so their decorators run."""
    for mod in pkgutil.iter_modules(package_path):
        if not mod.name.startswith("_") and mod.name != "base":
            importlib.import_module(f"{package_name}.{mod.name}")
