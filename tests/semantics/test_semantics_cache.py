"""Test suite for semantics cache."""

import threading

from ml_switcheroo_ir import Codec, CodecError, Err, Ok

from ml_switcheroo.semantics.cache import (
  STR_KEY_IDENTITY_CODEC,
  LRUCache,
  make_lru_cache_json_codec,
)
from ml_switcheroo.semantics.overlay_monoid import JSON_OBJECT_CODEC, JSON_VALUE_IDENTITY_CODEC


def test_lru_cache_basic() -> None:
  """Verify `LRUCache` emits `a` for lru cache basic."""
  cache: LRUCache[str, int] = LRUCache(capacity=2)
  cache["a"] = 1
  cache["b"] = 2
  assert "a" in cache
  assert cache["a"] == 1
  assert cache["b"] == 2

  # Exceed capacity
  cache["c"] = 3
  # "a" was least recently used since "b" was accessed last
  assert "a" not in cache
  assert "b" in cache
  assert "c" in cache

  assert cache.get("c") == 3
  assert cache.get("a", default=99) == 99


def test_lru_cache_update_existing() -> None:
  """Verify `LRUCache` emits `a` for lru cache update existing."""
  cache: LRUCache[str, int] = LRUCache(capacity=2)
  cache["a"] = 1
  cache["b"] = 2
  cache["a"] = 10

  cache["c"] = 3
  assert "a" in cache
  assert cache["a"] == 10
  assert "b" not in cache


def test_lru_cache_clear() -> None:
  """Verify `LRUCache` handles lru cache clear as expected."""
  cache: LRUCache[str, int] = LRUCache(capacity=2)
  cache["a"] = 1
  cache.clear()
  assert "a" not in cache
  assert cache.get("a") is None


def test_lru_cache_thread_safety() -> None:
  """Verify `LRUCache` returns `1000` for lru cache thread safety."""
  cache: LRUCache[int, int] = LRUCache(capacity=1000)

  def worker(start: int, end: int) -> None:
    """Execute worker test helper.

    Args:
        start: Input `start` parameter value (`int`).
        end: Input `end` parameter value (`int`).
    """
    for i in range(start, end):
      cache[i] = i
      _ = cache[i]
      _ = i in cache
      _ = cache.get(i)

  threads = []
  for i in range(10):
    t = threading.Thread(target=worker, args=(i * 100, (i + 1) * 100))
    threads.append(t)
    t.start()

  for t in threads:
    t.join()

  # The cache should have a valid state, capacity should not exceed 1000
  assert len(cache.cache) == 1000


def test_lru_cache_json_codec_roundtrip_and_errors() -> None:
  """Verify `LRUCache` `dump_json`, `load_json`, and `make_lru_cache_json_codec` roundtrip and `Err` branches."""
  from pydantic import JsonValue

  c_orig: LRUCache[str, dict[str, JsonValue]] = LRUCache(capacity=2)
  c_orig["first"] = {"v": 1}
  c_orig["second"] = {"v": 2}
  dumped = c_orig.dump_json(STR_KEY_IDENTITY_CODEC, JSON_OBJECT_CODEC)

  c_loaded: LRUCache[str, dict[str, JsonValue]] = LRUCache(capacity=5)
  load_ok = c_loaded.load_json(dumped, STR_KEY_IDENTITY_CODEC, JSON_OBJECT_CODEC)
  assert load_ok == Ok(2)
  assert c_loaded.capacity == 2
  assert list(c_loaded.cache.keys()) == ["first", "second"]

  # Error branches leaving state intact
  assert isinstance(c_loaded.load_json("{bad json", STR_KEY_IDENTITY_CODEC, JSON_OBJECT_CODEC), Err)
  assert isinstance(c_loaded.load_json("[]", STR_KEY_IDENTITY_CODEC, JSON_OBJECT_CODEC), Err)
  assert isinstance(c_loaded.load_json('{"capacity": 0}', STR_KEY_IDENTITY_CODEC, JSON_OBJECT_CODEC), Err)
  assert isinstance(c_loaded.load_json('{"capacity": true}', STR_KEY_IDENTITY_CODEC, JSON_OBJECT_CODEC), Err)
  assert isinstance(
    c_loaded.load_json('{"capacity": 2, "entries": "not_list"}', STR_KEY_IDENTITY_CODEC, JSON_OBJECT_CODEC),
    Err,
  )
  assert isinstance(
    c_loaded.load_json('{"capacity": 2, "entries": [123]}', STR_KEY_IDENTITY_CODEC, JSON_OBJECT_CODEC),
    Err,
  )
  assert isinstance(
    c_loaded.load_json(
      '{"capacity": 2, "entries": [{"key": 123, "value": {}}]}',
      STR_KEY_IDENTITY_CODEC,
      JSON_OBJECT_CODEC,
    ),
    Err,
  )
  assert isinstance(
    c_loaded.load_json(
      '{"capacity": 2, "entries": [{"key": "k", "value": "not_obj"}]}',
      STR_KEY_IDENTITY_CODEC,
      JSON_OBJECT_CODEC,
    ),
    Err,
  )

  failing_key_codec: Codec[str, str] = Codec(
    encode=lambda s: s,
    decode=lambda raw: Err(CodecError(path=(), expected="nonempty", actual_description="str", message=raw)),
  )
  c_fail_key = make_lru_cache_json_codec(failing_key_codec, JSON_VALUE_IDENTITY_CODEC)
  assert isinstance(c_fail_key.decode({"capacity": 2, "entries": [{"key": "x", "value": 1}]}), Err)
