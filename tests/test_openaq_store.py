import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import openaq_store as store


def test_store_reuses_value_within_ttl_and_refetches_after():
    calls = []
    def fetch():
        calls.append(1)
        return len(calls)
    assert store.stored("t", 1, 60, fetch) == 1
    assert store.stored("t", 1, 60, fetch) == 1
    assert store.stored("t", 1, 0, fetch) == 2
    assert ("t", 1) in store.FETCH_SECONDS


def test_store_does_not_cache_failures():
    def boom():
        raise RuntimeError("x")
    try:
        store.stored("t2", 1, 60, boom)
    except RuntimeError:
        pass
    assert store.stored("t2", 1, 60, lambda: 5) == 5


def test_prefetch_starts_once():
    ran = []
    first = store.start_prefetch_once(lambda: ran.append(1))
    second = store.start_prefetch_once(lambda: ran.append(2))
    assert first is True and second is False
