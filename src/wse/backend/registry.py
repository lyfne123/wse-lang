"""Thread-safe backend singleton registry and explicit global backend config."""

from __future__ import annotations

import threading
from collections.abc import Iterable

from .backend import Backend


class BackendRegistry:
    """Singleton registry mapping canonical names and aliases to Backend instances."""

    _instance: BackendRegistry | None = None
    _instance_lock = threading.Lock()

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_name: dict[str, Backend] = {}
        self._ordered_singletons: list[Backend] = []

    @classmethod
    def instance(cls) -> BackendRegistry:
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def register_singleton(
        self,
        name: str,
        backend: Backend,
        *,
        aliases: Iterable[str] = (),
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("backend name must be a non-empty string")
        if not isinstance(backend, Backend):
            raise TypeError(f"expected Backend, got {type(backend).__name__}")
        names = [name]
        for alias in aliases:
            if not isinstance(alias, str) or not alias.strip():
                raise ValueError("backend alias must be a non-empty string")
            if alias not in names:
                names.append(alias)

        with self._lock:
            # Validate all names atomically before mutating registry state.
            for key in names:
                existing = self._by_name.get(key)
                if existing is not None and existing is not backend:
                    raise ValueError(
                        f"backend name {key!r} is already registered to {existing.type_name!r}"
                    )
            for key in names:
                self._by_name[key] = backend
            if not any(item is backend for item in self._ordered_singletons):
                self._ordered_singletons.append(backend)

    def get_singleton(self, name: str) -> Backend:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("backend name must be a non-empty string")
        with self._lock:
            backend = self._by_name.get(name)
            if backend is None:
                available = ", ".join(sorted(self._by_name))
                raise KeyError(f"unknown backend {name!r}; registered: [{available}]")
            return backend

    def is_registered(self, name: str) -> bool:
        if not isinstance(name, str):
            return False
        with self._lock:
            return name in self._by_name

    def get_all_singletons(self) -> tuple[Backend, ...]:
        with self._lock:
            return tuple(self._ordered_singletons)

    def get_registered_names(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._by_name.keys())


class BackendConfig:
    """Thread-safe global target selection (mirrors PyPTO BackendConfig).

    Explicit target selection has no implicit default: calling get_backend()
    before set_backend() raises ValueError. Re-setting the same backend is
    idempotent; changing to a different backend raises ValueError unless
    reset_for_testing() is called.
    """

    _lock = threading.Lock()
    _backend: Backend | None = None

    @classmethod
    def set_backend(cls, target: str | Backend) -> None:
        resolved = (
            BackendRegistry.instance().get_singleton(target)
            if isinstance(target, str)
            else target
        )
        if not isinstance(resolved, Backend):
            raise TypeError(f"expected backend name or Backend, got {type(target).__name__}")
        with cls._lock:
            if cls._backend is not None and cls._backend is not resolved:
                raise ValueError(
                    f"backend is already configured as {cls._backend.type_name!r}; "
                    f"cannot change to {resolved.type_name!r}"
                )
            cls._backend = resolved

    @classmethod
    def get_backend(cls) -> Backend:
        with cls._lock:
            if cls._backend is None:
                raise ValueError("backend has not been configured; call set_backend() first")
            return cls._backend

    @classmethod
    def try_get_backend(cls) -> Backend | None:
        with cls._lock:
            return cls._backend

    @classmethod
    def is_configured(cls) -> bool:
        with cls._lock:
            return cls._backend is not None

    @classmethod
    def reset_for_testing(cls) -> None:
        with cls._lock:
            cls._backend = None


def get_backend_instance(name: str) -> Backend:
    return BackendRegistry.instance().get_singleton(name)


def get_built_in_backends() -> tuple[Backend, ...]:
    return BackendRegistry.instance().get_all_singletons()


def set_backend(target: str | Backend) -> None:
    BackendConfig.set_backend(target)


def get_backend() -> Backend:
    return BackendConfig.get_backend()


def try_get_backend() -> Backend | None:
    return BackendConfig.try_get_backend()


def is_backend_configured() -> bool:
    return BackendConfig.is_configured()


def reset_backend_for_testing() -> None:
    BackendConfig.reset_for_testing()
