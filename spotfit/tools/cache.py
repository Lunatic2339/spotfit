"""Read-through JSON cache for every external API call.

Modes (settings.data_mode):
    auto    cache hit -> cache; miss -> live call (if key) and store; no key -> synthetic
    offline cache only; miss -> synthetic (no network at all, for the presentation)
    refresh ignore cache, call live and overwrite (once per key per process)
    mock    synthetic only

API keys are never part of the cache key or the stored file.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from ..config import CACHE_DIR, settings


class ApiError(RuntimeError):
    pass


def make_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(total=2, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504))
    session.mount("https://", HTTPAdapter(max_retries=retry, pool_maxsize=32))
    session.headers["User-Agent"] = "SpotFit-AI/0.1 (student project)"
    return session


SESSION = make_session()

_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()
_refreshed: set[str] = set()
stats: Counter = Counter()  # "<namespace>:<source>" -> count


def _path(namespace: str, params: dict) -> Path:
    blob = json.dumps(params, sort_keys=True, ensure_ascii=False)
    digest = hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]
    return CACHE_DIR / namespace / f"{digest}.json"


def _lock(key: str) -> threading.Lock:
    with _locks_guard:
        if key not in _locks:
            _locks[key] = threading.Lock()
        return _locks[key]


def _read(path: Path) -> Any:
    return json.loads(path.read_text("utf-8"))["payload"]


def _write(path: Path, namespace: str, params: dict, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "namespace": namespace,
        "params": params,
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "payload": payload,
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1), "utf-8")
    tmp.replace(path)


def fetch(
    namespace: str,
    params: dict,
    live_fn: Callable[[], Any],
    mock_fn: Callable[[], Any],
    has_key: bool,
) -> tuple[Any, str, str | None]:
    """Return (payload, source, error). Never raises for API failures."""
    mode = settings.data_mode
    if mode == "mock":
        stats[f"{namespace}:synthetic"] += 1
        return mock_fn(), "synthetic", None

    path = _path(namespace, params)
    with _lock(str(path)):
        use_cache = mode != "refresh" or str(path) in _refreshed
        if use_cache and path.exists():
            stats[f"{namespace}:cache"] += 1
            return _read(path), "cache", None
        if mode == "offline" or not has_key:
            stats[f"{namespace}:synthetic"] += 1
            why = "offline cache miss" if mode == "offline" else "no API key"
            return mock_fn(), "synthetic", why if mode == "offline" else None
        try:
            payload = live_fn()
        except Exception as exc:  # network, quota, bad key ...
            stats[f"{namespace}:error"] += 1
            if path.exists():
                return _read(path), "cache", f"live failed, used stale cache: {exc}"
            return mock_fn(), "synthetic", f"live failed: {exc}"
        _write(path, namespace, params, payload)
        _refreshed.add(str(path))
        stats[f"{namespace}:live"] += 1
        return payload, "live", None


def reset_stats() -> None:
    stats.clear()


def summarize_stats() -> dict[str, int]:
    out: Counter = Counter()
    for key, n in stats.items():
        out[key.split(":")[1]] += n
    return dict(out)
