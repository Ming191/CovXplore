"""CovXplore persistent memory layer.

This module provides a full memory subsystem for agent runs:

1) Type-definition memory (persistent)
2) Error-pattern memory (persistent)
3) Search cache for expensive node lookups (runtime)
4) Hybrid recall/ranking across exact + fuzzy matches

Storage is JSON on disk with schema migration support.
"""

import json
import logging
import math
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_SCHEMA_VERSION = 2
_MAX_ERROR_PATTERNS = 200  # cap to keep file size bounded
_MAX_TYPE_DEFS = 500  # cap type-definition entries


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalise_path(path: str) -> str:
    return path.replace("\\", "/").strip()


def _source_prefix(absolute_path: str) -> str:
    """Extract the normalised filename from an AkaUT absolute node path.

    E.g. ``E:\\...\\hjson_encode.cpp\\Hjson\\Encoder`` → ``hjson_encode.cpp``.
    Falls back to the full path lowercased if no source extension is found.
    """
    norm = _normalise_path(absolute_path)
    parts = norm.split("/")
    source_extensions = {".cpp", ".h", ".hpp", ".c", ".cc", ".cxx"}
    for part in reversed(parts):
        _, ext = os.path.splitext(part)
        if ext.lower() in source_extensions:
            return part.lower()
    return norm.lower()


def _normalise_error(message: str) -> str:
    """Produce a stable fingerprint by stripping paths, line numbers, and addresses."""
    if not message:
        return ""
    # Remove absolute paths (keep only the basename)
    msg = re.sub(r"[A-Za-z]:[/\\][^\s:]+", lambda m: Path(m.group()).name, message)
    msg = re.sub(r"/[^\s:]+/([^\s:/]+)", r"\1", msg)
    # Remove line:col references
    msg = re.sub(r":\d+:\d+", "", msg)
    msg = re.sub(r"line \d+", "line N", msg)
    # Remove hex addresses
    msg = re.sub(r"0x[0-9a-fA-F]+", "0xADDR", msg)
    # Collapse whitespace
    msg = " ".join(msg.split())
    # Truncate
    return msg[:300].lower()


def _extract_symbol(absolute_path: str) -> str:
    """Extract likely symbol name from AkaUT absolute node path."""
    norm = _normalise_path(absolute_path)
    if not norm:
        return ""
    part = norm.split("/")[-1]
    if "(" in part:
        part = part.split("(", 1)[0]
    if "::" in part:
        part = part.split("::")[-1]
    return part.strip()


def _strip_tooling_noise(text: str) -> str:
    """Remove known boilerplate/tool banners from captured source text."""
    if not text:
        return ""

    markers = [
        "You ONLY have access to the following tools",
        "Tool Name:",
        "Tool Description:",
    ]
    out = text
    for marker in markers:
        idx = out.find(marker)
        if idx != -1:
            out = out[:idx]

    out = out.strip()
    if len(out) > 12000:
        out = out[:12000]
    return out


def _is_relevant(entry_prefix: str, target_path: str) -> bool:
    """Return True if an entry with *entry_prefix* is relevant to *target_path*."""
    if not entry_prefix:
        return False

    norm_target = _normalise_path(target_path).lower()
    entry = entry_prefix.lower().strip()

    # Strong match: filename boundary
    target_parts = [p for p in norm_target.split("/") if p]
    if entry in target_parts:
        return True

    # Fallback for legacy behavior
    return entry in norm_target


def _canonical_query(query: str) -> str:
    return " ".join(query.lower().split())


# ---------------------------------------------------------------------------
# MemoryStore
# ---------------------------------------------------------------------------


class MemoryStore:
    """Thread-safe persistent knowledge store for CovXplore agents."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._type_defs: dict[str, dict] = {}  # abs_path -> entry
        self._error_patterns: list[dict] = []
        self._search_cache: dict[str, list[dict]] = {}
        self._search_cache_hits = 0
        self._search_cache_misses = 0
        self._dirty = False

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    @classmethod
    def load(
        cls,
        log_dir: Optional[Path] = None,
        function_path: str = "",
    ) -> "MemoryStore":
        """Load (or create) a MemoryStore from disk."""
        store_path = cls._resolve_path(log_dir)
        store = cls(path=store_path)

        if store_path and store_path.exists():
            try:
                with store_path.open("r", encoding="utf-8") as f:
                    data = json.load(f)
                schema_version = int(data.get("schema_version", 1))

                if schema_version == _SCHEMA_VERSION:
                    store._type_defs = data.get("type_definitions", {})
                    store._error_patterns = data.get("error_patterns", [])
                    logger.info(
                        "[Memory] Loaded %d type defs, %d error patterns from %s",
                        len(store._type_defs),
                        len(store._error_patterns),
                        store_path,
                    )
                elif schema_version == 1:
                    store._migrate_from_v1(data)
                    logger.info(
                        "[Memory] Migrated schema v1 -> v2 (%d type defs, %d error patterns)",
                        len(store._type_defs),
                        len(store._error_patterns),
                    )
                else:
                    logger.warning(
                        "[Memory] Incompatible schema version in %s — starting fresh",
                        store_path,
                    )
            except (json.JSONDecodeError, OSError) as exc:
                logger.warning(
                    "[Memory] Could not load %s: %s — starting fresh", store_path, exc
                )
        else:
            logger.info(
                "[Memory] No existing memory file at %s — starting fresh",
                store_path or "<no path configured>",
            )

        return store

    @staticmethod
    def _resolve_path(log_dir: Optional[Path]) -> Optional[Path]:
        """Return the path where memory.json should live."""
        if log_dir is not None:
            log_dir = Path(log_dir)
            log_dir.mkdir(parents=True, exist_ok=True)
            return log_dir / "covxplore_memory.json"
        # Fallback to ~/.covxplore/
        fallback = Path.home() / ".covxplore"
        try:
            fallback.mkdir(parents=True, exist_ok=True)
            return fallback / "memory.json"
        except OSError:
            return None

    # ------------------------------------------------------------------
    # Migration
    # ------------------------------------------------------------------

    def _migrate_from_v1(self, data: dict) -> None:
        """Migrate schema v1 payload into v2 in-memory representation."""
        raw_type_defs = data.get("type_definitions", {})
        raw_errors = data.get("error_patterns", [])

        migrated: dict[str, dict] = {}
        for raw_path, raw_entry in raw_type_defs.items():
            abs_path = _normalise_path(raw_path)
            source = _strip_tooling_noise(raw_entry.get("source", ""))
            symbol = _extract_symbol(abs_path)
            migrated[abs_path] = {
                "source": source,
                "source_prefix": raw_entry.get("source_prefix")
                or _source_prefix(abs_path),
                "symbol": symbol,
                "stored_at": raw_entry.get("stored_at") or _now_iso(),
                "last_accessed": raw_entry.get("stored_at") or _now_iso(),
                "hit_count": int(raw_entry.get("hit_count", 0)),
                "aliases": [symbol.lower()] if symbol else [],
            }

        cleaned_errors: list[dict] = []
        for raw in raw_errors:
            msg = str(raw.get("message", ""))[:500]
            cleaned_errors.append(
                {
                    "fingerprint": raw.get("fingerprint")
                    or (
                        _normalise_error(msg) + "|" + str(raw.get("status", "unknown"))
                    ),
                    "message": msg,
                    "source_prefix": raw.get("source_prefix", ""),
                    "status": raw.get("status", "unknown"),
                    "stored_at": raw.get("stored_at") or _now_iso(),
                    "hit_count": int(raw.get("hit_count", 1)),
                }
            )

        self._type_defs = migrated
        self._error_patterns = cleaned_errors
        self._dirty = True

    # ------------------------------------------------------------------
    # Type definition cache
    # ------------------------------------------------------------------

    def get_type_definition(self, absolute_path: str) -> Optional[str]:
        """Return cached C++ source for *absolute_path*, or None on cache miss."""
        key = _normalise_path(absolute_path)
        with self._lock:
            entry = self._type_defs.get(key)
            if entry is None:
                return None
            entry["hit_count"] = entry.get("hit_count", 0) + 1
            entry["last_accessed"] = _now_iso()
            self._dirty = True
            logger.debug("[Memory] Type cache HIT: %s", key)
            return entry["source"]

    def put_type_definition(self, absolute_path: str, source: str) -> None:
        """Store C++ source for *absolute_path*."""
        key = _normalise_path(absolute_path)
        clean_source = _strip_tooling_noise(source)
        symbol = _extract_symbol(key)

        with self._lock:
            prefix = _source_prefix(key)
            previous = self._type_defs.get(key, {})
            aliases = set(previous.get("aliases", []))
            if symbol:
                aliases.add(symbol.lower())

            self._type_defs[key] = {
                "source": clean_source,
                "source_prefix": prefix,
                "symbol": symbol,
                "stored_at": _now_iso(),
                "last_accessed": _now_iso(),
                "hit_count": 0,
                "aliases": sorted(aliases),
            }
            self._dirty = True
            logger.debug("[Memory] Type cache STORE: %s (prefix=%s)", key, prefix)
            # Evict LRU entries when cap exceeded
            if len(self._type_defs) > _MAX_TYPE_DEFS:
                self._evict_type_defs()

    def _evict_type_defs(self) -> None:
        """Remove least-recently-used entries beyond the cap."""
        sorted_items = sorted(
            self._type_defs.items(),
            key=lambda kv: (
                kv[1].get("hit_count", 0),
                kv[1].get("last_accessed", kv[1].get("stored_at", "")),
            ),
        )
        excess = len(sorted_items) - _MAX_TYPE_DEFS
        for key, _ in sorted_items[:excess]:
            del self._type_defs[key]

    def relevant_type_definitions(self, target_path: str) -> list[dict]:
        """Return type-definition entries relevant to *target_path*."""
        with self._lock:
            return [
                {
                    "absolute_path": k,
                    "source": v["source"],
                    "source_prefix": v["source_prefix"],
                    "symbol": v.get("symbol", ""),
                    "hit_count": v.get("hit_count", 0),
                }
                for k, v in self._type_defs.items()
                if _is_relevant(v.get("source_prefix", ""), target_path)
            ]

    # ------------------------------------------------------------------
    # Node search cache (runtime only)
    # ------------------------------------------------------------------

    def _search_cache_key(
        self,
        query: str,
        types: Optional[list[str]],
        target_path: str,
    ) -> str:
        typ = ",".join(sorted([t.upper() for t in (types or [])]))
        return f"{_source_prefix(target_path)}|{_canonical_query(query)}|{typ}"

    def get_cached_node_search(
        self,
        query: str,
        types: Optional[list[str]],
        target_path: str,
        max_results: int,
    ) -> Optional[list[dict]]:
        key = self._search_cache_key(query, types, target_path)
        with self._lock:
            cached = self._search_cache.get(key)
            if cached is None:
                self._search_cache_misses += 1
                return None
            self._search_cache_hits += 1
            return cached[:max_results]

    def put_cached_node_search(
        self,
        query: str,
        types: Optional[list[str]],
        target_path: str,
        results: list[dict],
    ) -> None:
        key = self._search_cache_key(query, types, target_path)
        with self._lock:
            self._search_cache[key] = list(results)

    def infer_node_search_from_memory(
        self,
        query: str,
        types: Optional[list[str]],
        target_path: str,
        max_results: int,
    ) -> list[dict]:
        """Synthesize search_nodes-style records from cached type definitions.

        This avoids a network search round-trip when memory already has matching
        symbols/paths.
        """
        allowed = {t.upper() for t in (types or [])}
        if allowed and not (
            {"CLASS", "STRUCT", "ENUM", "TYPEDEF", "FUNCTION"} & allowed
        ):
            return []

        q = _canonical_query(query)
        candidates: list[dict] = []
        with self._lock:
            for abs_path, entry in self._type_defs.items():
                if not _is_relevant(entry.get("source_prefix", ""), target_path):
                    continue
                symbol = (entry.get("symbol") or _extract_symbol(abs_path)).strip()
                hay = f"{abs_path.lower()} {symbol.lower()} {' '.join(entry.get('aliases', []))}"
                if q and q not in hay:
                    continue
                candidates.append(
                    {
                        "name": symbol or Path(abs_path).name,
                        "qualifiedName": symbol or Path(abs_path).name,
                        "absolutePath": abs_path,
                        "type": "UNKNOWN",
                        "line": -1,
                    }
                )

        # deterministic
        candidates.sort(key=lambda r: (r["name"].lower(), r["absolutePath"].lower()))
        return candidates[:max_results]

    # ------------------------------------------------------------------
    # Error pattern store
    # ------------------------------------------------------------------

    def record_error(
        self,
        message: str,
        status: str,
        absolute_path: str,
    ) -> None:
        """Record a compile or runtime error; merges duplicates by fingerprint."""
        fingerprint = _normalise_error(message) + "|" + status
        prefix = _source_prefix(absolute_path)

        with self._lock:
            # Check for existing entry with same fingerprint
            for entry in self._error_patterns:
                if entry.get("fingerprint") == fingerprint:
                    entry["hit_count"] = entry.get("hit_count", 0) + 1
                    entry["stored_at"] = _now_iso()
                    self._dirty = True
                    logger.debug(
                        "[Memory] Error pattern merged (hit=%d): %s",
                        entry["hit_count"],
                        fingerprint[:60],
                    )
                    return

            # New pattern
            self._error_patterns.append(
                {
                    "fingerprint": fingerprint,
                    "message": message[:500],
                    "source_prefix": prefix,
                    "status": status,
                    "stored_at": _now_iso(),
                    "last_accessed": _now_iso(),
                    "hit_count": 1,
                }
            )
            self._dirty = True
            logger.debug("[Memory] Error pattern stored: %s", fingerprint[:60])

            # Cap
            if len(self._error_patterns) > _MAX_ERROR_PATTERNS:
                # Remove oldest low-frequency entries
                self._error_patterns.sort(
                    key=lambda e: (
                        e.get("hit_count", 1),
                        e.get("last_accessed", e.get("stored_at", "")),
                    )
                )
                self._error_patterns = self._error_patterns[-_MAX_ERROR_PATTERNS:]

    def relevant_error_patterns(
        self, target_path: str, max_results: int = 10
    ) -> list[dict]:
        """Return the most frequent error patterns relevant to *target_path*."""
        with self._lock:
            relevant = [
                e
                for e in self._error_patterns
                if _is_relevant(e.get("source_prefix", ""), target_path)
            ]
        # Sort by hit_count descending, then most recent
        relevant.sort(key=lambda e: (-e.get("hit_count", 0), e.get("stored_at", "")))
        return relevant[:max_results]

    # ------------------------------------------------------------------
    # Agent-facing recall
    # ------------------------------------------------------------------

    def recall(
        self,
        query: str,
        target_path: str,
        max_results: int = 5,
    ) -> list[dict]:
        """Return memory entries matching *query* that are relevant to *target_path*.

        Searches type definitions (by key/source) and error patterns (by message).
        Results are sorted by hit count descending.
        """
        query_canon = _canonical_query(query)
        query_lower = query_canon
        if not query_lower:
            return []

        results: list[dict] = []

        def _recency_boost(ts: str) -> float:
            # ISO timestamp lexical ordering is already useful, but add a bounded bonus
            if not ts:
                return 0.0
            return 1.0

        def _score_type(abs_path: str, entry: dict) -> float:
            path_l = abs_path.lower()
            symbol = (entry.get("symbol") or "").lower()
            aliases = [a.lower() for a in entry.get("aliases", [])]
            source_l = entry.get("source", "").lower()

            score = 0.0
            if query_lower == symbol:
                score += 120.0
            if query_lower in aliases:
                score += 100.0
            if query_lower == Path(path_l).name:
                score += 90.0
            if query_lower in symbol:
                score += 45.0
            if query_lower in path_l:
                score += 35.0
            if query_lower in source_l:
                score += 12.0

            score += math.log1p(max(0, int(entry.get("hit_count", 0)))) * 5.0
            score += _recency_boost(entry.get("last_accessed", ""))
            return score

        def _score_error(entry: dict) -> float:
            msg = entry.get("message", "").lower()
            score = 0.0
            if query_lower in msg:
                score += 25.0
            score += math.log1p(max(0, int(entry.get("hit_count", 0)))) * 4.0
            score += _recency_boost(
                entry.get("last_accessed", entry.get("stored_at", ""))
            )
            return score

        with self._lock:
            # Type definitions: match on key (abs path) or source text
            for abs_path, entry in self._type_defs.items():
                if not _is_relevant(entry.get("source_prefix", ""), target_path):
                    continue
                s = _score_type(abs_path, entry)
                if s > 0:
                    results.append(
                        {
                            "kind": "type_definition",
                            "key": abs_path,
                            "content": entry["source"],
                            "hits": entry.get("hit_count", 0),
                            "score": s,
                        }
                    )

            # Error patterns: match on message
            for entry in self._error_patterns:
                if not _is_relevant(entry.get("source_prefix", ""), target_path):
                    continue
                s = _score_error(entry)
                if s > 0:
                    results.append(
                        {
                            "kind": "error_pattern",
                            "key": entry["fingerprint"],
                            "content": entry["message"],
                            "hits": entry.get("hit_count", 0),
                            "score": s,
                        }
                    )

        # Sort by score desc, then hits desc
        results.sort(key=lambda r: (-r.get("score", 0), -r.get("hits", 0)))
        top = results[:max_results]

        # update access metadata for recalled type definitions
        with self._lock:
            now = _now_iso()
            for item in top:
                if item.get("kind") == "type_definition":
                    k = item.get("key")
                    if k in self._type_defs:
                        self._type_defs[k]["hit_count"] = (
                            self._type_defs[k].get("hit_count", 0) + 1
                        )
                        self._type_defs[k]["last_accessed"] = now
                        self._dirty = True
                elif item.get("kind") == "error_pattern":
                    for e in self._error_patterns:
                        if e.get("fingerprint") == item.get("key"):
                            e["hit_count"] = e.get("hit_count", 0) + 1
                            e["last_accessed"] = now
                            self._dirty = True
                            break

        # Keep output shape stable
        for item in top:
            item.pop("score", None)
        return top

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self) -> None:
        """Write memory to disk if any changes were made."""
        if self._path is None:
            logger.debug("[Memory] No path configured — memory not persisted")
            return
        with self._lock:
            if not self._dirty:
                return
            data = {
                "schema_version": _SCHEMA_VERSION,
                "type_definitions": self._type_defs,
                "error_patterns": self._error_patterns,
            }
            try:
                # Atomic write via temp file
                tmp = self._path.with_suffix(".tmp")
                with tmp.open("w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2, ensure_ascii=False)
                tmp.replace(self._path)
                self._dirty = False
                logger.info(
                    "[Memory] Saved %d type defs, %d error patterns to %s",
                    len(self._type_defs),
                    len(self._error_patterns),
                    self._path,
                )
            except OSError as exc:
                logger.warning(
                    "[Memory] Could not save memory to %s: %s", self._path, exc
                )

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    @property
    def type_def_count(self) -> int:
        with self._lock:
            return len(self._type_defs)

    @property
    def error_pattern_count(self) -> int:
        with self._lock:
            return len(self._error_patterns)

    def __repr__(self) -> str:
        return (
            f"MemoryStore(path={self._path}, "
            f"type_defs={self.type_def_count}, "
            f"error_patterns={self.error_pattern_count}, "
            f"search_cache={len(self._search_cache)})"
        )
