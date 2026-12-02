"""Process-wide TTL store for OpenAQ results.

Streamlit re-executes app.py on every interaction, so state must live in an
imported module. A background thread can prefetch the most-used stations here.
"""
from __future__ import annotations

import threading
import time

_STORE: dict = {}
_LOCK = threading.Lock()
FETCH_SECONDS: dict = {}
_started = {"prefetch": False}


def stored(kind, key, ttl_seconds, fetch):
    cache_key = (kind, key)
    with _LOCK:
        hit = _STORE.get(cache_key)
        if hit and time.time() - hit[0] < ttl_seconds:
            return hit[1]
    started = time.time()
    value = fetch()
    with _LOCK:
        _STORE[cache_key] = (time.time(), value)
        FETCH_SECONDS[cache_key] = round(time.time() - started, 1)
    return value


def start_prefetch_once(target) -> bool:
    with _LOCK:
        if _started["prefetch"]:
            return False
        _started["prefetch"] = True
    threading.Thread(target=target, daemon=True).start()
    return True
