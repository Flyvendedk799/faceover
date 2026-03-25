"""Cross-session memory system for FaceVoice.

Provides semantic memory storage, retrieval, and fact extraction so that
the AI assistant can remember information across sessions.

Usage::

    from core.memory import MemoryManager, TextEmbedder, FactExtractor

"""

from core.memory.embedder import TextEmbedder
from core.memory.extractor import FactExtractor
from core.memory.manager import MemoryManager

__all__ = [
    "TextEmbedder",
    "FactExtractor",
    "MemoryManager",
]
