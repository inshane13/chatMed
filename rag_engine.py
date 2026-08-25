"""Compatibility shim for the pre-split monolith.

All implementation now lives in the :mod:`rag` package; this module exists so
existing imports (``from rag_engine import RAGEngine``) keep working unchanged.
New code should import from ``rag`` directly.
"""

from rag import *  # noqa: F401,F403
from rag import _merge_spans  # noqa: F401  (star-import skips underscore names)
