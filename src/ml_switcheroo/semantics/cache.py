"""Thread-safe bounded caching utilities and `JsonCodec` serialization for SemanticsManager."""

from __future__ import annotations

import threading
import typing
from collections import OrderedDict

from ml_switcheroo_ir import (
  Codec,
  CodecError,
  Err,
  IrCodecDecodeError,
  JsonCodec,
  Ok,
  Result,
)
from pydantic import JsonValue

from ml_switcheroo.semantics.overlay_monoid import decode_json_text, encode_json_text

K = typing.TypeVar("K")
V = typing.TypeVar("V")

STR_KEY_IDENTITY_CODEC: Codec[str, str] = Codec(
  encode=lambda key: key,
  decode=lambda raw: Ok(raw),
)


class LRUCache(typing.Generic[K, V]):
  """Thread-safe LRU cache with deterministic `JsonCodec` snapshot import/export."""

  def __init__(self, capacity: int = 1000) -> None:
    """Initialize the bounded cache.

    Args:
        capacity: Maximum number of elements to store.
    """
    self.capacity = capacity
    self.cache: OrderedDict[K, V] = OrderedDict()
    self.lock = threading.Lock()

  def __contains__(self, key: K) -> bool:
    """Check if key is in cache.

    Args:
        key: Cache key to check.

    Returns:
        True if key exists in cache, False otherwise.
    """
    with self.lock:
      return key in self.cache

  def __getitem__(self, key: K) -> V:
    """Get an item from cache, marking it as recently used.

    Args:
        key: Cache key to retrieve.

    Returns:
        Cached value associated with ``key``.
    """
    with self.lock:
      value = self.cache.pop(key)
      self.cache[key] = value
      return value

  def __setitem__(self, key: K, value: V) -> None:
    """Set an item in cache, evicting the oldest if at capacity.

    Args:
        key: Cache key to store.
        value: Value to associate with ``key``.
    """
    with self.lock:
      if key in self.cache:
        self.cache.pop(key)
      self.cache[key] = value
      if len(self.cache) > self.capacity:
        self.cache.popitem(last=False)

  def get(self, key: K, default: V | None = None) -> V | None:
    """Get an item with a fallback default.

    Args:
        key: Cache key to look up.
        default: Fallback value if ``key`` is not present.

    Returns:
        Cached value if found, else ``default``.
    """
    with self.lock:
      if key in self.cache:
        value = self.cache.pop(key)
        self.cache[key] = value
        return value
      return default

  def clear(self) -> None:
    """Clear all entries from the cache."""
    with self.lock:
      self.cache.clear()

  def dump_json(self, key_codec: Codec[str, K], val_codec: JsonCodec[V]) -> str:
    """Serialize LRU entries in eviction order via ``make_lru_cache_json_codec``.

    Args:
        key_codec: Bidirectional string codec for keys ``K``.
        val_codec: Lawful ``JsonCodec[V]`` for values ``V``.

    Returns:
        Deterministic JSON string representing ``capacity`` and ordered ``entries``.
    """
    codec = make_lru_cache_json_codec(key_codec, val_codec, capacity=self.capacity)
    return encode_json_text(codec, self)

  def load_json(
    self,
    raw_text: str,
    key_codec: Codec[str, K],
    val_codec: JsonCodec[V],
  ) -> Result[IrCodecDecodeError, int]:
    """Decode ``raw_text`` via ``make_lru_cache_json_codec`` and atomically replace cache contents.

    Args:
        raw_text: Serialized JSON string produced by :meth:`dump_json`.
        key_codec: Bidirectional string codec for keys ``K``.
        val_codec: Lawful ``JsonCodec[V]`` for values ``V``.

    Returns:
        ``Ok(entry_count)`` on success or ``Err(IrCodecDecodeError)`` leaving existing state intact.
    """
    codec = make_lru_cache_json_codec(key_codec, val_codec, capacity=self.capacity)
    decoded = decode_json_text(codec, raw_text)
    if isinstance(decoded, Err):
      return decoded
    restored = decoded.value
    with self.lock:
      self.capacity = restored.capacity
      self.cache = OrderedDict(restored.cache)
      return Ok(len(self.cache))


def make_lru_cache_json_codec(
  key_codec: Codec[str, K],
  val_codec: JsonCodec[V],
  capacity: int = 1000,
) -> JsonCodec[LRUCache[K, V]]:
  """Construct a lawful ``JsonCodec[LRUCache[K, V]]`` preserving LRU entry order and capacity.

  Args:
      key_codec: Bidirectional ``Codec[str, K]`` for cache keys.
      val_codec: Bidirectional ``JsonCodec[V]`` for cache values.
      capacity: Default fallback capacity if omitted from wire payload.

  Returns:
      ``JsonCodec[LRUCache[K, V]]`` witness.
  """

  def _encode_cache(cache_obj: LRUCache[K, V]) -> JsonValue:
    """Encode ``cache_obj`` snapshot under lock into a JSON wire dictionary.

    Args:
        cache_obj: ``LRUCache`` instance to serialize.

    Returns:
        JSON wire object containing ``capacity`` and ordered ``entries``.
    """
    with cache_obj.lock:
      cap = cache_obj.capacity
      entries: list[JsonValue] = [
        {"key": key_codec.encode(k), "value": val_codec.encode(v)} for k, v in cache_obj.cache.items()
      ]
    return {"capacity": cap, "entries": entries}

  def _decode_cache(wire: JsonValue) -> Result[CodecError, LRUCache[K, V]]:
    """Decode a JSON wire dictionary back into a populated ``LRUCache[K, V]``.

    Args:
        wire: Raw JSON wire value.

    Returns:
        ``Ok(LRUCache[K, V])`` or ``Err(CodecError)``.
    """
    if not isinstance(wire, dict):
      return Err(
        CodecError(
          path=(),
          expected="LRUCache JSON object",
          actual_description=type(wire).__name__,
          message="Expected top-level JSON object for LRUCache.",
        )
      )
    raw_cap = wire.get("capacity", capacity)
    raw_entries = wire.get("entries", [])
    if not isinstance(raw_cap, int) or isinstance(raw_cap, bool) or raw_cap < 1:
      return Err(
        CodecError(
          path=("capacity",),
          expected="positive int",
          actual_description=type(raw_cap).__name__,
          message="LRUCache capacity must be a positive integer.",
        )
      )
    if not isinstance(raw_entries, list):
      return Err(
        CodecError(
          path=("entries",),
          expected="list of {key, value} objects",
          actual_description=type(raw_entries).__name__,
          message="LRUCache entries must be a JSON array.",
        )
      )
    restored: LRUCache[K, V] = LRUCache(capacity=raw_cap)
    for idx, item in enumerate(raw_entries):
      if not isinstance(item, dict) or "value" not in item:
        return Err(
          CodecError(
            path=("entries", idx),
            expected="{key: str, value: JsonValue}",
            actual_description=type(item).__name__,
            message="Each LRUCache entry must be an object with string 'key' and 'value'.",
          )
        )
      raw_key = item.get("key")
      if not isinstance(raw_key, str):
        return Err(
          CodecError(
            path=("entries", idx, "key"),
            expected="str",
            actual_description=type(raw_key).__name__,
            message="LRUCache entry 'key' must be a string.",
          )
        )
      k_res = key_codec.decode(raw_key)
      if isinstance(k_res, Err):
        return Err(k_res.error.prepend_path("key").prepend_path(idx).prepend_path("entries"))
      v_res = val_codec.decode(item["value"])
      if isinstance(v_res, Err):
        return Err(v_res.error.prepend_path("value").prepend_path(idx).prepend_path("entries"))
      restored[k_res.value] = v_res.value
    return Ok(restored)

  return Codec(encode=_encode_cache, decode=_decode_cache)


__all__ = [
  "STR_KEY_IDENTITY_CODEC",
  "LRUCache",
  "make_lru_cache_json_codec",
]
