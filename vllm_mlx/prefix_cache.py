# SPDX-License-Identifier: Apache-2.0
"""
Prefix Cache Manager for vllm-mlx.

Wraps mlx-lm's LRUPromptCache to provide prefix caching functionality,
allowing reuse of computed KV cache for common prompt prefixes.

This module provides two implementations:
- PrefixCacheManager: Original trie-based LRU cache (for backward compatibility)
- BlockAwarePrefixCache: Block-based cache with PagedCacheManager integration
"""

import copy
import logging
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from functools import wraps
from typing import Any, Dict, List, Optional, Tuple

try:
    import mlx.core as mx

    HAS_MLX = True
except ImportError:
    HAS_MLX = False

from .paged_cache import BlockCacheData, BlockTable, PagedCacheManager

logger = logging.getLogger(__name__)


def _locked(method):
    """Hold the cache's lock for the whole call.

    A standalone ``EngineCore`` looks up prefixes on the caller's thread while
    its worker stores and evicts entries.
    """

    @wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)

    return wrapper


@dataclass
class CacheEntry:
    """Entry in the prefix cache."""

    prompt_cache: List[Any]  # The cached KV state
    count: int  # Reference count for sharing


@dataclass
class PrefixCacheStats:
    """Statistics for prefix cache performance."""

    hits: int = 0
    misses: int = 0
    tokens_saved: int = 0
    total_queries: int = 0
    evictions: int = 0

    @property
    def hit_rate(self) -> float:
        """Calculate cache hit rate."""
        if self.total_queries == 0:
            return 0.0
        return self.hits / self.total_queries

    def to_dict(self) -> Dict[str, Any]:
        """Convert stats to dictionary."""
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": self.hit_rate,
            "tokens_saved": self.tokens_saved,
            "total_queries": self.total_queries,
            "evictions": self.evictions,
        }


class PrefixCacheManager:
    """
    Manages prefix caching for vllm-mlx using a trie-based LRU cache.

    This implementation is inspired by mlx-lm's LRUPromptCache but adapted
    for vllm-mlx's batching architecture.

    The cache stores KV states keyed by token sequences, allowing:
    - Exact match: Full prompt found in cache
    - Shorter match: Partial prefix found, process remaining tokens
    - Longer match: Cached prefix longer than request, trim excess

    Example:
        cache_manager = PrefixCacheManager(model, max_entries=100)

        # Check for cached prefix
        cache, remaining_tokens = cache_manager.fetch_cache(tokens)
        if cache:
            # Use cached KV, only process remaining_tokens
            pass

        # After generation, store cache for reuse
        cache_manager.store_cache(full_tokens, prompt_cache)
    """

    def __init__(self, model: Any, max_entries: int = 100):
        """
        Initialize the prefix cache manager.

        Args:
            model: The MLX model (used for cache key identification)
            max_entries: Maximum number of cached entries before LRU eviction
        """
        self.model = model
        self.model_key = id(model)
        self.max_size = max_entries

        # Trie-based cache: nested dicts with token keys
        # Structure: {model_key: {token1: {token2: {..., "cache": CacheEntry}}}}
        self._cache: Dict[Any, Dict] = {}

        # LRU tracking: OrderedDict keyed by (model_key, tuple(tokens)), insertion
        # order = least-recently-used first. move_to_end() and popitem() are O(1).
        self._lru: OrderedDict = OrderedDict()
        self._lock = threading.RLock()

        # Statistics
        self.stats = PrefixCacheStats()

    def _search(
        self, tokens: List[int]
    ) -> Tuple[Optional[List[int]], Optional[List[int]], Optional[List[int]], int]:
        """
        Search for cached prefix matching tokens.

        Returns:
            Tuple of (exact, shorter, longer, common_prefix_len)
            - exact: Tokens if exact match found
            - shorter: Tokens of shorter cached prefix
            - longer: Tokens of longer cached prefix
            - common_prefix_len: Length of common prefix with longer match
        """
        if self.model_key not in self._cache:
            return None, None, None, 0

        current = self._cache[self.model_key]
        path: List[int] = []

        # Traverse trie following token sequence
        for i, tok in enumerate(tokens):
            if tok not in current:
                # No match for this token
                # Check if we have a shorter prefix with cache
                if "cache" in current:
                    return None, list(path), None, 0
                return None, None, None, 0

            path.append(tok)
            current = current[tok]

        # Reached end of tokens
        if "cache" in current:
            # Exact match
            return list(tokens), None, None, 0

        # Check for longer cached prefix
        # DFS to find shortest extension with cache
        stack = [(current, list(path))]
        while stack:
            node, node_path = stack.pop()
            if "cache" in node:
                return None, None, node_path, len(tokens)
            for tok, child in node.items():
                if tok != "cache":
                    stack.append((child, node_path + [tok]))

        return None, None, None, 0

    @_locked
    def fetch_cache(self, tokens: List[int]) -> Tuple[Optional[List[Any]], List[int]]:
        """
        Find cached prefix for the given tokens.

        Args:
            tokens: Input token sequence

        Returns:
            Tuple of (cache, remaining_tokens)
            - cache: Cached KV state if found, None otherwise
            - remaining_tokens: Tokens that still need processing
        """
        self.stats.total_queries += 1
        tokens_tuple = tuple(tokens)

        exact, shorter, longer, common_len = self._search(tokens)

        if exact:
            # Exact match - return full cache
            cache_entry = self._get_cache_entry(exact)
            if cache_entry:
                self.stats.hits += 1
                self.stats.tokens_saved += len(tokens)
                self._touch_lru(tokens_tuple)
                # No copy needed - MLX arrays are immutable
                return cache_entry.prompt_cache, []

        if shorter:
            # Shorter prefix cached - return cache and remaining tokens
            cache_entry = self._get_cache_entry(shorter)
            if cache_entry:
                self.stats.hits += 1
                self.stats.tokens_saved += len(shorter)
                self._touch_lru(tuple(shorter))
                remaining = tokens[len(shorter) :]
                # No copy needed - MLX arrays are immutable
                return cache_entry.prompt_cache, remaining

        if longer:
            # Longer prefix cached - trim to match and return
            cache_entry = self._get_cache_entry(longer)
            if cache_entry:
                # Check if cache supports trimming
                prompt_cache = cache_entry.prompt_cache
                if self._can_trim_cache(prompt_cache):
                    trim_amount = len(longer) - len(tokens)
                    trimmed_cache = self._trim_cache(
                        copy.deepcopy(prompt_cache), trim_amount
                    )
                    self.stats.hits += 1
                    self.stats.tokens_saved += len(tokens)
                    return trimmed_cache, []

        # No cache hit
        self.stats.misses += 1
        return None, tokens

    @_locked
    def store_cache(self, tokens: List[int], prompt_cache: List[Any]) -> None:
        """
        Store computed cache for future reuse.

        Args:
            tokens: Token sequence that was processed
            prompt_cache: The computed KV cache to store
        """
        if not tokens:
            return

        tokens_tuple = tuple(tokens)

        # Build trie path
        if self.model_key not in self._cache:
            self._cache[self.model_key] = {}

        current = self._cache[self.model_key]
        for tok in tokens:
            if tok not in current:
                current[tok] = {}
            current = current[tok]

        # Store or update cache entry
        key = (self.model_key, tokens_tuple)
        if "cache" in current:
            current["cache"].count += 1
            # Move to most-recently-used position — O(1) with OrderedDict
            self._lru.move_to_end(key)
        else:
            current["cache"] = CacheEntry(prompt_cache, 1)
            self._lru[key] = None

        # Evict if over capacity
        while len(self._lru) > self.max_size:
            self._evict_lru()

    def _get_cache_entry(self, tokens: List[int]) -> Optional[CacheEntry]:
        """Get cache entry for given tokens."""
        if self.model_key not in self._cache:
            return None

        current = self._cache[self.model_key]
        for tok in tokens:
            if tok not in current:
                return None
            current = current[tok]

        return current.get("cache")

    def _touch_lru(self, tokens_tuple: tuple) -> None:
        """Move entry to most-recently-used position — O(1) with OrderedDict."""
        key = (self.model_key, tokens_tuple)
        if key in self._lru:
            self._lru.move_to_end(key)
        else:
            self._lru[key] = None

    def _evict_lru(self) -> None:
        """Evict least recently used entry — O(1) popitem from OrderedDict."""
        if not self._lru:
            return

        (model_key, tokens_tuple), _ = self._lru.popitem(last=False)
        self._delete_cache(model_key, list(tokens_tuple))
        self.stats.evictions += 1

    def _delete_cache(self, model_key: Any, tokens: List[int]) -> None:
        """Delete cache entry and clean up empty trie branches."""
        if model_key not in self._cache:
            return

        # Navigate to entry
        path: List[Tuple[Dict, Optional[int]]] = [(self._cache[model_key], None)]
        current = self._cache[model_key]

        for tok in tokens:
            if tok not in current:
                return
            path.append((current[tok], tok))
            current = current[tok]

        # Delete cache entry
        if "cache" in current:
            del current["cache"]

        # Clean up empty branches (bottom-up)
        for i in range(len(path) - 1, 0, -1):
            node, cleanup_token = path[i]
            parent, _ = path[i - 1]
            if not node:  # Empty dict
                del parent[cleanup_token]

    def _can_trim_cache(self, prompt_cache: List[Any]) -> bool:
        """Check if cache can be trimmed.

        Compatibility note: trim-capable layers without ``is_trimmable``
        (old KVCache) are trusted via ``hasattr(cache, "trim")``.
        """
        if not prompt_cache:
            return False
        # Fail-closed: any layer vetoing via is_trimmable blocks the stack.
        for cache in prompt_cache:
            fn = getattr(cache, "is_trimmable", None)
            if callable(fn):
                try:
                    if not fn():
                        logger.debug(
                            "Prefix cache reuse skipped: %s is not trimmable",
                            type(cache).__name__,
                        )
                        return False
                except Exception:
                    logger.debug(
                        "Prefix cache reuse skipped: is_trimmable check "
                        "failed for %s",
                        type(cache).__name__,
                        exc_info=True,
                    )
                    return False
            elif fn is not None:
                if not bool(fn):
                    logger.debug(
                        "Prefix cache reuse skipped: %s is not trimmable",
                        type(cache).__name__,
                    )
                    return False
        return all(hasattr(cache, "trim") for cache in prompt_cache)

    def _trim_cache(self, prompt_cache: List[Any], num_tokens: int) -> List[Any]:
        """Trim cache by removing num_tokens from the end."""
        if num_tokens <= 0:
            return prompt_cache
        # Fail-closed: never partially trim a mixed stack.
        if not self._can_trim_cache(prompt_cache):
            return prompt_cache
        for cache in prompt_cache:
            if hasattr(cache, "trim"):
                cache.trim(num_tokens)
        return prompt_cache

    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        return self.stats.to_dict()

    def reset_stats(self) -> None:
        """Reset statistics."""
        self.stats = PrefixCacheStats()

    @_locked
    def clear(self) -> None:
        """Clear all cached entries."""
        self._cache.clear()
        self._lru.clear()
        self.reset_stats()

    def __len__(self) -> int:
        """Return number of cached entries."""
        return len(self._lru)


# =============================================================================
# Block-Aware Prefix Cache (uses PagedCacheManager)
# =============================================================================


@dataclass
class BlockCacheEntry:
    """Entry mapping a token sequence to cache blocks."""

    block_table: BlockTable
    cache_data: List[Any]  # Actual KV cache data per block
    last_access: float


class BlockAwarePrefixCache:
    """
    Prefix cache that uses PagedCacheManager for block-based storage.

    Features:
    - Block-level prefix sharing (64 tokens per block)
    - Copy-on-Write for efficient forking
    - Hash-based deduplication across requests
    - Reference counting for memory efficiency

    This is the recommended cache for production use when memory
    efficiency for concurrent requests is important.

    Example:
        paged_manager = PagedCacheManager(block_size=64, max_blocks=1000)
        cache = BlockAwarePrefixCache(model, paged_manager)

        # Check for cached prefix
        block_table, remaining_tokens = cache.fetch_cache(request_id, tokens)

        # After generation, store cache
        cache.store_cache(request_id, tokens, kv_cache_data)

        # Clean up when request completes
        cache.release_cache(request_id)
    """

    def __init__(
        self,
        model: Any,
        paged_cache_manager: PagedCacheManager,
    ):
        """
        Initialize block-aware prefix cache.

        Args:
            model: The MLX model (used for identification)
            paged_cache_manager: The PagedCacheManager instance for block management
        """
        self.model = model
        self.model_key = id(model)
        self.paged_cache = paged_cache_manager
        self.block_size = paged_cache_manager.block_size
        self._lock = paged_cache_manager._lock

        # Hash table for quick prefix lookup
        # Maps hash(tokens[:block_size*n]) -> (tokens, block_ids)
        self._prefix_index: Dict[str, Tuple[List[int], List[int]]] = {}

        # Request to block table mapping
        self._request_tables: Dict[str, BlockCacheEntry] = {}

        # Statistics
        self._hits = 0
        self._misses = 0
        self._tokens_saved = 0

    @_locked
    def fetch_cache(
        self,
        request_id: str,
        tokens: List[int],
    ) -> Tuple[Optional[BlockTable], List[int]]:
        """
        Find cached prefix blocks for the given tokens.

        Args:
            request_id: Unique request identifier
            tokens: Input token sequence

        Returns:
            Tuple of (block_table, remaining_tokens)
            - block_table: BlockTable if prefix found, None otherwise
            - remaining_tokens: Tokens that need processing
        """
        # A reused request id starts over. Free its old blocks only after the
        # lookup, which may need them.
        self._request_tables.pop(request_id, None)
        previous = self.paged_cache.request_tables.pop(request_id, None)
        try:
            return self._fetch_locked(request_id, tokens)
        finally:
            self._free_table(previous)

    def _fetch_locked(
        self,
        request_id: str,
        tokens: List[int],
    ) -> Tuple[Optional[BlockTable], List[int]]:
        if not tokens:
            return None, tokens

        # Try to find shared prefix blocks
        shared_block_ids, remaining = self.paged_cache.find_shared_prefix(tokens)

        if shared_block_ids:
            # Create block table for this request with shared blocks
            block_table = self.paged_cache.create_block_table(request_id)

            for block_id in shared_block_ids:
                # Increment ref count for sharing
                self.paged_cache.increment_ref(block_id)
                block = self.paged_cache.allocated_blocks.get(block_id)
                if block:
                    block_table.block_ids.append(block_id)
                    block_table.num_tokens += block.token_count

            num_prefix_tokens = len(tokens) - len(remaining)
            self._hits += 1
            self._tokens_saved += num_prefix_tokens

            logger.debug(
                f"Cache hit for {request_id}: "
                f"{len(shared_block_ids)} blocks, {num_prefix_tokens} tokens"
            )

            return block_table, remaining

        # Try prefix index for longer matches
        best_match = self._find_best_prefix_match(tokens)
        if best_match:
            matched_tokens, matched_block_ids = best_match

            # Fork the matched blocks
            block_table = self.paged_cache.create_block_table(request_id)
            for block_id in matched_block_ids:
                self.paged_cache.increment_ref(block_id)
                block = self.paged_cache.allocated_blocks.get(block_id)
                if block:
                    block_table.block_ids.append(block_id)
                    block_table.num_tokens += block.token_count

            remaining = tokens[len(matched_tokens) :]
            self._hits += 1
            self._tokens_saved += len(matched_tokens)

            logger.debug(
                f"Prefix index hit for {request_id}: "
                f"{len(matched_tokens)} tokens matched"
            )

            return block_table, remaining

        # No cache hit
        self._misses += 1
        logger.debug(f"Cache miss for {request_id}")
        return None, tokens

    @_locked
    def store_cache(
        self,
        request_id: str,
        tokens: List[int],
        cache_data: List[Any],
    ) -> Optional[BlockTable]:
        """
        Store computed cache for future reuse.

        This method stores actual tensor data (not references) when cache_data
        contains extracted states from mlx-lm's KVCache.state property.

        Args:
            request_id: Unique request identifier
            tokens: Token sequence that was processed
            cache_data: The computed KV cache to store. Can be:
                - List of KVCache objects (legacy, stores references)
                - List of dicts with 'state': (keys, values) tensors (new, stores slices)

        Returns:
            BlockTable for the stored cache, or None on failure
        """
        if not tokens:
            return None

        # Check if cache_data contains extracted tensor states
        is_tensor_data = (
            cache_data
            and isinstance(cache_data, list)
            and len(cache_data) > 0
            and isinstance(cache_data[0], dict)
            and "state" in cache_data[0]
        )

        # Get or create block table
        block_table = self.paged_cache.get_block_table(request_id)
        if not block_table:
            block_table = self.paged_cache.create_block_table(request_id)

        # Determine tokens we need to cache (not already in block_table)
        existing_tokens = block_table.num_tokens
        new_tokens = tokens[existing_tokens:]

        if not new_tokens:
            # All tokens already cached
            return block_table

        # Allocate blocks for new tokens. Lookups only match whole blocks, so a
        # partial last block could never be reused.
        num_new_blocks = len(new_tokens) // self.block_size

        parent_hash = ""
        for start_idx in range(0, existing_tokens, self.block_size):
            end_idx = min(start_idx + self.block_size, existing_tokens)
            parent_hash = self.paged_cache.compute_block_hash(
                tokens[start_idx:end_idx], parent_hash
            )

        for i in range(num_new_blocks):
            start_idx = i * self.block_size
            end_idx = min(start_idx + self.block_size, len(new_tokens))
            block_tokens = new_tokens[start_idx:end_idx]
            previous_hash = parent_hash
            parent_hash = self.paged_cache.compute_block_hash(
                block_tokens, previous_hash
            )

            # Token range in the original sequence (accounting for existing tokens)
            global_start = existing_tokens + start_idx
            global_end = existing_tokens + end_idx

            # Check if this block already exists (deduplication)
            if len(block_tokens) == self.block_size:
                existing_block = self.paged_cache.find_cached_block(
                    block_tokens, previous_hash
                )
                if existing_block:
                    # Reuse existing block
                    self.paged_cache.increment_ref(existing_block.block_id)
                    block_table.block_ids.append(existing_block.block_id)
                    block_table.num_tokens += len(block_tokens)
                    continue

            # Allocate new block, evicting finished requests when none is free
            while self.paged_cache.free_blocks == 0:
                if not self._evict_oldest_request(request_id):
                    break
            block = self.paged_cache.allocate_block()
            if not block:
                logger.warning(f"Cannot allocate block for {request_id}")
                break

            # Store block data
            block.token_count = len(block_tokens)
            self.paged_cache.stats.total_tokens_cached += len(block_tokens)
            block_table.block_ids.append(block.block_id)
            block_table.num_tokens += len(block_tokens)

            # Extract and store actual tensor slices for this block
            if is_tensor_data and HAS_MLX:
                block_kv_data = self._extract_block_tensor_slice(
                    cache_data, global_start, global_end, len(tokens)
                )
                if block_kv_data:
                    block.cache_data = block_kv_data
                    logger.debug(
                        f"Stored tensor slice for block {block.block_id}: "
                        f"tokens [{global_start}:{global_end}], {len(block_kv_data)} layers"
                    )

            # Register hash for full blocks (for deduplication)
            if len(block_tokens) == self.block_size:
                self.paged_cache.register_block_hash(block, block_tokens, previous_hash)

        if not block_table.block_ids:
            # Nothing reusable, so keep no entry that could evict one later.
            self.paged_cache.request_tables.pop(request_id, None)
            return None

        # Update prefix index
        self._update_prefix_index(tokens, block_table.block_ids)

        # Store entry for request (for legacy compatibility)
        self._request_tables[request_id] = BlockCacheEntry(
            block_table=block_table,
            cache_data=cache_data,
            last_access=time.time(),
        )
        # A repeat can need no new block, so the block limit alone does not
        # bound the number of entries.
        if len(self._request_tables) > self.paged_cache.max_blocks:
            self._evict_oldest_request(request_id)

        blocks_with_data = sum(
            1
            for bid in block_table.block_ids
            if self.paged_cache.allocated_blocks.get(bid)
            and self.paged_cache.allocated_blocks[bid].cache_data is not None
        )

        logger.debug(
            f"Stored cache for {request_id}: "
            f"{len(block_table.block_ids)} blocks ({blocks_with_data} with tensor data), "
            f"{block_table.num_tokens} tokens"
        )

        return block_table

    def _extract_block_tensor_slice(
        self,
        cache_data: List[Dict[str, Any]],
        start_idx: int,
        end_idx: int,
        total_tokens: int,
    ) -> Optional[BlockCacheData]:
        """
        Extract per-layer cache data for a single block.

        Args:
            cache_data: List of extracted layer states
            start_idx: Start token index in the sequence
            end_idx: End token index in the sequence
            total_tokens: Total number of tokens covered by cache_data

        Returns:
            Per-layer block cache state, or None on failure
        """
        if not HAS_MLX or not cache_data:
            return None

        try:
            block_slices: BlockCacheData = []
            for layer_state in cache_data:
                if "state" not in layer_state:
                    block_slices.append(None)
                    continue

                state = layer_state["state"]
                meta_state = layer_state.get("meta_state")
                class_ref = layer_state.get("class_ref")
                class_name = layer_state.get("class_name")

                seq_axis = self._cache_state_seq_axis(state)
                if seq_axis is not None:
                    state_slice = self._slice_concat_cache_state(
                        state, start_idx, end_idx
                    )
                    block_slices.append(
                        {
                            "state": state_slice,
                            "meta_state": meta_state,
                            "class_ref": class_ref,
                            "class_name": class_name,
                            "storage": "concat",
                            "seq_axis": seq_axis,
                        }
                    )
                    continue

                if end_idx == total_tokens:
                    block_slices.append(
                        {
                            "state": state,
                            "meta_state": meta_state,
                            "class_ref": class_ref,
                            "class_name": class_name,
                            "storage": "latest",
                        }
                    )
                else:
                    block_slices.append(None)

            return (
                block_slices
                if any(entry is not None for entry in block_slices)
                else None
            )

        except Exception as e:
            logger.warning(f"Failed to extract block tensor slice: {e}")
            return None

    def _cache_state_seq_axis(self, state: Any) -> Optional[int]:
        """Return the sequence axis for cache states that support block concat."""
        if not isinstance(state, (list, tuple)) or not state:
            return None

        ndims = {
            len(tensor.shape)
            for tensor in state
            if tensor is not None and hasattr(tensor, "shape")
        }
        if len(ndims) != 1:
            return None

        ndim = next(iter(ndims))
        if ndim == 4:
            return 2

        # Qwen3.5-style KV caches use (heads, seq, dim).
        if ndim == 3 and len(state) == 2:
            return 1

        return None

    def _slice_concat_cache_state(
        self,
        state: Tuple[Any, ...] | List[Any],
        start_idx: int,
        end_idx: int,
    ) -> Tuple[Any, ...] | List[Any]:
        """Slice a sequence-backed cache state across the token axis."""
        seq_axis = self._cache_state_seq_axis(state)
        if seq_axis is None:
            raise ValueError("Cache state does not support sequence concatenation")

        seq_len = state[0].shape[seq_axis]
        actual_end = min(end_idx, seq_len)
        if start_idx >= actual_end:
            raise ValueError(
                f"Block slice [{start_idx}:{end_idx}] exceeds seq_len {seq_len}"
            )

        def _slice_tensor(tensor: Any) -> Any:
            slices = [slice(None)] * len(tensor.shape)
            slices[seq_axis] = slice(start_idx, actual_end)
            return tensor[tuple(slices)]

        sliced = [_slice_tensor(tensor) for tensor in state]
        return tuple(sliced) if isinstance(state, tuple) else sliced

    def _concat_cache_states(
        self,
        states: List[Tuple[Any, ...] | List[Any]],
        seq_axis: int,
    ) -> Optional[Tuple[Any, ...] | List[Any]]:
        """Concatenate state fragments for a sequence-backed cache layer."""
        if not states:
            return None
        arity = len(states[0])
        concatenated = []
        for idx in range(arity):
            parts = [state[idx] for state in states]
            if any(part is None for part in parts):
                return None
            concatenated.append(mx.concatenate(parts, axis=seq_axis))
        return tuple(concatenated) if isinstance(states[0], tuple) else concatenated

    def get_cache_for_generation(
        self,
        request_id: str,
    ) -> Tuple[Optional[List[Any]], bool]:
        """
        Get cache data for generation, applying COW if needed.

        Args:
            request_id: Request identifier

        Returns:
            Tuple of (cache_data, was_copied)
        """
        entry = self._request_tables.get(request_id)
        if not entry:
            return None, False

        # Get blocks with COW
        blocks, was_copied = self.paged_cache.get_blocks_for_generation(
            entry.block_table
        )

        if was_copied:
            # Deep copy cache data for modified blocks
            cache_data = copy.deepcopy(entry.cache_data)
        else:
            cache_data = entry.cache_data

        entry.last_access = time.time()
        return cache_data, was_copied

    @_locked
    def release_cache(self, request_id: str) -> None:
        """
        Release cache blocks for a completed request.

        Args:
            request_id: Request identifier
        """
        entry = self._request_tables.pop(request_id, None)
        if entry:
            self._free_table(self.paged_cache.request_tables.pop(request_id, None))
            logger.debug(f"Released cache for {request_id}")

    @_locked
    def release_unstored(self, request_id: str) -> None:
        """Release the blocks of a request that ended without storing a cache."""
        if request_id not in self._request_tables:
            self._free_table(self.paged_cache.request_tables.pop(request_id, None))

    def _free_table(self, table: Optional[BlockTable]) -> None:
        """Drop a table's references and forget the blocks nothing else uses."""
        if table is None:
            return
        freed = {
            block_id
            for block_id in table.block_ids
            if self.paged_cache.free_block(block_id)
        }
        if not freed:
            return
        for block_id in freed:
            self.paged_cache._maybe_evict_cached_block(
                self.paged_cache.blocks[block_id]
            )
        # A table holds its whole prefix, so a block is never freed before the
        # blocks that follow it. Checking the last one is enough.
        self._prefix_index = {
            key: value
            for key, value in self._prefix_index.items()
            if value[1][-1] not in freed
        }

    def _evict_oldest_request(self, keep: str) -> bool:
        """Release the least recently used finished request, except ``keep``.

        Unfinished requests have no entry in ``_request_tables`` and hold their
        own references, so their blocks stay allocated.
        """
        oldest = min(
            (key for key in self._request_tables if key != keep),
            key=lambda key: self._request_tables[key].last_access,
            default=None,
        )
        if oldest is None:
            return False
        self.release_cache(oldest)
        return True

    def fork_cache(
        self,
        source_request_id: str,
        new_request_id: str,
    ) -> Optional[BlockTable]:
        """
        Fork cache from one request to another (COW).

        Args:
            source_request_id: Source request ID
            new_request_id: New request ID

        Returns:
            Forked BlockTable, or None if source not found
        """
        source_entry = self._request_tables.get(source_request_id)
        if not source_entry:
            return None

        # Fork block table (increments ref counts)
        forked_table = self.paged_cache.fork_block_table(
            source_entry.block_table,
            new_request_id,
        )

        # Create new entry with reference to same cache data
        self._request_tables[new_request_id] = BlockCacheEntry(
            block_table=forked_table,
            cache_data=source_entry.cache_data,  # Shared reference
            last_access=time.time(),
        )

        logger.debug(f"Forked cache: {source_request_id} -> {new_request_id}")

        return forked_table

    @_locked
    def reconstruct_cache(
        self,
        block_table: BlockTable,
    ) -> Optional[List[Any]]:
        """
        Reconstruct cache objects from stored block tensor data.

        Sequence-backed caches are concatenated block-by-block. Recurrent
        caches such as ArraysCache are restored from the latest sequence
        boundary snapshot that was actually stored.

        Args:
            block_table: BlockTable containing block IDs to reconstruct from

        Returns:
            List of reconstructed KVCache objects (one per layer),
            or None if reconstruction fails
        """
        if not block_table or not block_table.block_ids:
            return None

        if not HAS_MLX:
            logger.warning("Cannot reconstruct cache: MLX not available")
            return None

        try:
            # Collect cache data from all blocks
            all_block_data = []
            for block_id in block_table.block_ids:
                block = self.paged_cache.allocated_blocks.get(block_id)
                if not block:
                    logger.warning(f"Block {block_id} not found in allocated blocks")
                    return None

                if block.cache_data is None:
                    logger.debug(f"Block {block_id} has no tensor data stored")
                    return None

                all_block_data.append(block.cache_data)

            if not all_block_data:
                return None

            # Get number of layers from the richest block
            num_layers = max(len(block_data) for block_data in all_block_data)
            if num_layers == 0:
                return None

            reconstructed_caches = []
            for layer_idx in range(num_layers):
                raw_layer_entries = [
                    block_data[layer_idx]
                    for block_data in all_block_data
                    if layer_idx < len(block_data)
                ]
                layer_entries = [
                    entry for entry in raw_layer_entries if entry is not None
                ]
                if not layer_entries:
                    return None

                layer_meta = layer_entries[-1]
                state = layer_meta["state"]
                if layer_meta["storage"] == "concat":
                    state = self._concat_cache_states(
                        [entry["state"] for entry in layer_entries],
                        layer_meta["seq_axis"],
                    )
                elif layer_meta["storage"] == "latest":
                    state = layer_entries[-1]["state"]

                if state is None:
                    return None

                cache_cls = layer_meta.get("class_ref")
                meta_state = layer_meta.get("meta_state")

                if cache_cls is not None and hasattr(cache_cls, "from_state"):
                    from mlx_lm.models.cache import (
                        BatchKVCache as _BatchKVCache,
                        KVCache as _KVCache,
                    )

                    if cache_cls is _BatchKVCache:
                        keys, values = state[0], state[1]
                        cache = _KVCache()
                        cache.keys = keys
                        cache.values = values
                        cache.offset = keys.shape[self._cache_state_seq_axis(state)]
                    else:
                        cache = cache_cls.from_state(state, meta_state)
                else:
                    from mlx_lm.models.cache import KVCache

                    if len(state) != 2:
                        return None
                    cache = KVCache()
                    cache.keys, cache.values = state
                    seq_axis = self._cache_state_seq_axis(state)
                    if seq_axis is None:
                        return None
                    cache.offset = cache.keys.shape[seq_axis]

                reconstructed_caches.append(cache)

            if not reconstructed_caches:
                return None

            logger.debug(
                f"Reconstructed cache: {len(reconstructed_caches)} layers, "
                f"{block_table.num_tokens} tokens from {len(block_table.block_ids)} blocks"
            )

            return reconstructed_caches

        except Exception as e:
            logger.warning(f"Failed to reconstruct cache: {e}")
            import traceback

            logger.debug(traceback.format_exc())
            return None

    def _find_best_prefix_match(
        self,
        tokens: List[int],
    ) -> Optional[Tuple[List[int], List[int]]]:
        """Find best matching prefix in the index."""
        best_match = None
        best_len = 0

        # Try progressively longer prefixes
        for num_blocks in range(1, len(tokens) // self.block_size + 1):
            prefix_len = num_blocks * self.block_size
            if prefix_len > len(tokens):
                break

            prefix_tokens = tokens[:prefix_len]
            prefix_hash = self.paged_cache.compute_block_hash(prefix_tokens)

            if prefix_hash in self._prefix_index:
                cached_tokens, block_ids = self._prefix_index[prefix_hash]
                if cached_tokens == prefix_tokens and len(cached_tokens) > best_len:
                    best_match = (cached_tokens, block_ids)
                    best_len = len(cached_tokens)

        return best_match

    def _update_prefix_index(
        self,
        tokens: List[int],
        block_ids: List[int],
    ) -> None:
        """Update prefix index with new token sequence."""
        # Index block-aligned prefixes
        for i in range(1, len(block_ids) + 1):
            prefix_len = min(i * self.block_size, len(tokens))
            prefix_tokens = tokens[:prefix_len]
            prefix_hash = self.paged_cache.compute_block_hash(prefix_tokens)
            self._prefix_index[prefix_hash] = (prefix_tokens, block_ids[:i])

    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        paged_stats = self.paged_cache.get_memory_usage()
        return {
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": (
                self._hits / (self._hits + self._misses)
                if (self._hits + self._misses) > 0
                else 0
            ),
            "tokens_saved": self._tokens_saved,
            "active_requests": len(self._request_tables),
            **paged_stats,
        }

    def reset_stats(self) -> None:
        """Reset statistics."""
        self._hits = 0
        self._misses = 0
        self._tokens_saved = 0
        self.paged_cache.reset_stats()

    @_locked
    def clear(self) -> None:
        """Clear all cached data."""
        self._request_tables.clear()
        self._prefix_index.clear()
        self.paged_cache.clear()
        self.reset_stats()

    def __len__(self) -> int:
        """Return number of active request entries."""
        return len(self._request_tables)
