"""Explicit, scoped prediction caching for frozen SDK models."""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class PredictionCache:
    maximum_bytes: int
    allowed_models: tuple[Any, ...] = field(repr=False)
    hits: int = 0
    misses: int = 0
    stored_bytes: int = 0
    entries: OrderedDict[tuple[int, bytes], np.ndarray] = field(default_factory=OrderedDict, repr=False)

    def predict(self, model: Any, rows: Any, calculate: Callable[[], np.ndarray]) -> np.ndarray:
        if not any(owner is model for owner in self.allowed_models):
            return calculate()
        frame = pd.DataFrame(rows)
        # Full precision and an explicit missingness mask avoid collisions from
        # rounded JSON numbers or sentinel-like categorical strings. SHA-256 is
        # applied to canonical data, not a non-cryptographic pandas row hash.
        content = frame.to_csv(index=False, float_format='%.17g').encode()
        content += frame.isna().to_numpy(dtype=np.uint8).tobytes()
        schema = repr((tuple(frame.columns), tuple(map(str, frame.dtypes)), frame.shape)).encode()
        key = (id(model), hashlib.sha256(schema+content).digest())
        if key in self.entries:
            self.hits += 1
            self.entries.move_to_end(key)
            return self.entries[key].copy()
        self.misses += 1
        values = np.asarray(calculate(), dtype=float).copy()
        size = values.nbytes+1024  # Conservative per-entry key/container allowance.
        if size <= self.maximum_bytes:
            while self.entries and self.stored_bytes+size > self.maximum_bytes:
                _, evicted = self.entries.popitem(last=False)
                self.stored_bytes -= evicted.nbytes+1024
            self.entries[key] = values
            self.stored_bytes += size
        return values.copy()

    def invalidate(self, model: Any) -> None:
        for key in [key for key in self.entries if key[0] == id(model)]:
            self.stored_bytes -= self.entries.pop(key).nbytes+1024


_ACTIVE: ContextVar[PredictionCache | None] = ContextVar('modelwitness_prediction_cache', default=None)


def cached_prediction(model: Any, rows: Any, calculate: Callable[[], np.ndarray]) -> np.ndarray:
    active = _ACTIVE.get()
    return calculate() if active is None else active.predict(model, rows, calculate)


def invalidate_prediction_cache(model: Any) -> None:
    active = _ACTIVE.get()
    if active is not None:
        active.invalidate(model)


@contextmanager
def prediction_cache(auditor: Any, *, maximum_bytes: int = 8*1024**2) -> Iterator[PredictionCache]:
    """Cache only this auditor's fixed model instances until context exit.

    Keys include raw values, schema and model identity. Returned arrays are copied.
    The cache is local to the current execution context, never persistent or shared
    between users. Fitting/mutating pipelines inside the scope is unsupported;
    calibration explicitly invalidates entries. Cache hits are not fresh evidence.
    """
    if isinstance(maximum_bytes, bool) or not isinstance(maximum_bytes, int) or not 1024 <= maximum_bytes <= 64*1024**2:
        raise ValueError('Prediction cache must be in 1 KiB..64 MiB')
    active = PredictionCache(maximum_bytes, tuple(auditor.models_.values()))
    token = _ACTIVE.set(active)
    try:
        yield active
    finally:
        active.entries.clear()
        active.stored_bytes = 0
        _ACTIVE.reset(token)
