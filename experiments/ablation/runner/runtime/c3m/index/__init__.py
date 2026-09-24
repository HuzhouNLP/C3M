"""Shared two-level index representation and bounded query routing."""

from .model import (
    IndexConfig,
    IndexEntry,
    IndexPage,
    IndexSnapshot,
    build_pages,
    make_entry,
    merge_entries,
)
from .routing import EvidenceItem, FetchConfig, RetrievalResult, route_and_fetch

__all__ = [
    "EvidenceItem",
    "FetchConfig",
    "IndexConfig",
    "IndexEntry",
    "IndexPage",
    "IndexSnapshot",
    "RetrievalResult",
    "build_pages",
    "make_entry",
    "merge_entries",
    "route_and_fetch",
]
