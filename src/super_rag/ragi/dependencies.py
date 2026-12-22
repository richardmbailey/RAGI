"""Lazy optional-dependency admission for the RAGI web process."""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from types import ModuleType


class MissingWebDependencyError(RuntimeError):
    """Raised with an actionable diagnostic when the optional web stack is absent."""


def require_web_dependencies(
    *,
    importer: Callable[[str], ModuleType] = import_module,
) -> tuple[ModuleType, ModuleType, ModuleType]:
    modules: list[ModuleType] = []
    for name in ("fastapi", "uvicorn", "python_multipart"):
        try:
            modules.append(importer(name))
        except ModuleNotFoundError as exc:
            missing = exc.name or name
            raise MissingWebDependencyError(
                "RAGI web dependencies are not installed; install the local project "
                f"with the 'web' optional dependency group (missing module: {missing})"
            ) from exc
    return modules[0], modules[1], modules[2]


__all__ = ["MissingWebDependencyError", "require_web_dependencies"]
