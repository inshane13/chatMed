"""Shared fixtures and mocks for the RAG engine tests.

Heavy third-party packages (llama_index, qdrant_client, docling, flashrank)
are stubbed out at the ``sys.modules`` level so the tests exercise fallback
logic with lightweight doubles instead of real vector stores / LLMs.
"""

import sys
import types


def _make_module(name):
    mod = types.ModuleType(name)
    sys.modules.setdefault(name, mod)
    return sys.modules[name]


for _name in [
    "llama_index",
    "llama_index.core",
    "llama_index.core.vector_stores",
    "llama_index.core.vector_stores.types",
    "llama_index.core.schema",
    "llama_index.node_parser",
    "llama_index.node_parser.docling",
    "llama_index.vector_stores",
    "llama_index.vector_stores.qdrant",
    "llama_index.embeddings",
    "llama_index.embeddings.ollama",
    "llama_index.postprocessor",
    "llama_index.postprocessor.flashrank_rerank",
    "qdrant_client",
    "docling",
    "docling.document_converter",
    "flashrank",
]:
    _make_module(_name)

import docling.document_converter as doc_conv
import flashrank
import llama_index.core as li_core
import llama_index.core.schema as schema
import llama_index.core.vector_stores as vs
import llama_index.core.vector_stores.types as vst
import llama_index.embeddings.ollama as emb
import llama_index.node_parser.docling as docling_parser
import llama_index.postprocessor.flashrank_rerank as rerank
import llama_index.vector_stores.qdrant as qvs
import qdrant_client


class _VectorStoreQueryMode:
    HYBRID = "hybrid"
    DEFAULT = "default"


vst.VectorStoreQueryMode = _VectorStoreQueryMode


def _metadata_filter_init(self, **kwargs):
    """Record constructor kwargs so tests can inspect built filters."""
    self.__dict__.update(kwargs)


def _metadata_filters_init(self, filters=None, **kwargs):
    self.filters = list(filters or [])
    self.__dict__.update(kwargs)


vs.MetadataFilter = type("MetadataFilter", (), {"__init__": _metadata_filter_init})
vs.MetadataFilters = type("MetadataFilters", (), {"__init__": _metadata_filters_init})
vs.FilterOperator = type("FilterOperator", (), {"NE": "ne", "IN": "in", "EQ": "=="})
schema.Document = type(
    "Document", (), {"__init__": lambda self, **kwargs: self.__dict__.update(kwargs)}
)
li_core.Settings = type("Settings", (), {})()
li_core.StorageContext = type("StorageContext", (), {"from_defaults": staticmethod(lambda **k: None)})
li_core.VectorStoreIndex = type(
    "VectorStoreIndex",
    (),
    {
        "__init__": lambda self, **k: None,
        "from_vector_store": staticmethod(lambda **k: None),
    },
)
docling_parser.DoclingNodeParser = type("DoclingNodeParser", (), {})
qvs.QdrantVectorStore = type("QdrantVectorStore", (), {"__init__": lambda self, **k: None})
qdrant_client.QdrantClient = type("QdrantClient", (), {"__init__": lambda self, **k: None})
qdrant_client.models = _make_module("qdrant_client.models")
qdrant_client.models.PayloadSchemaType = type(
    "PayloadSchemaType", (), {"KEYWORD": "keyword", "INTEGER": "integer", "BOOL": "bool"}
)


def _passthrough_init(self, *args, **kwargs):
    pass


class _FieldCondition:
    def __init__(self, key=None, match=None, **kwargs):
        self.key = key
        self.match = match


class _Filter:
    def __init__(self, must=None, should=None, must_not=None, **kwargs):
        self.must = must
        self.should = should
        self.must_not = must_not


class _MatchValue:
    def __init__(self, value=None, **kwargs):
        self.value = value


class _FilterSelector:
    def __init__(self, filter=None, **kwargs):
        self.filter = filter


qdrant_client.models.FieldCondition = _FieldCondition
qdrant_client.models.Filter = _Filter
qdrant_client.models.MatchValue = _MatchValue
qdrant_client.models.FilterSelector = _FilterSelector
emb.OllamaEmbedding = type("OllamaEmbedding", (), {"__init__": lambda self, **k: None})
rerank.FlashRankRerank = type("FlashRankRerank", (), {"__init__": lambda self, **k: None})
doc_conv.DocumentConverter = type("DocumentConverter", (), {"__init__": lambda self, **k: None})


def _ranker_init(self, model="bge-reranker-large", cache_dir="/tmp/", **kwargs):
    pass


flashrank.Ranker = type("Ranker", (), {"__init__": _ranker_init})

from contextlib import nullcontext  # noqa: E402

import pytest  # noqa: E402

from observability import CircuitOpenError  # noqa: E402
from rag import Generator, RAGConfig, Retriever  # noqa: E402


def pass_breaker():
    """Breaker that never trips and always records success."""

    class _Pass:
        def calling(self):
            return nullcontext()

    return _Pass()


def open_breaker():
    """Breaker that is already open and rejects every call."""

    class _Open:
        def calling(self):
            raise CircuitOpenError("circuit open")

    return _Open()


@pytest.fixture
def config():
    return RAGConfig(
        initial_k=10,
        final_k=3,
        generation_timeout=1,
        ollama_max_retries=0,
        ollama_retry_backoff=0.01,
    )


class _Node:
    """Minimal stand-in for a LlamaIndex node."""

    def __init__(self, text, page=1, chunk=0, doc="doc.pdf", section="body_content"):
        self.text = text
        self.metadata = {
            "page_number": page,
            "chunk_index": chunk,
            "document_name": doc,
            "doc_id": doc,
            "section_type": section,
        }
        self.score = 0.5
        self.node_id = f"{doc}:{chunk}"


def make_node(text, **kwargs):
    return _Node(text, **kwargs)


class _FakeRetriever:
    def __init__(self, mode, result=None, error=None):
        self.mode = mode
        self.result = result or []
        self.error = error

    def retrieve(self, query):
        if self.error is not None:
            raise self.error
        return self.result


class FakeIndex:
    """Fake index whose hybrid/dense modes can be toggled to fail."""

    def __init__(self):
        self.calls = []
        self.kwargs_calls = []
        self.hybrid_result = []
        self.hybrid_error = None
        self.dense_result = []
        self.dense_error = None

    def as_retriever(self, **kwargs):
        mode = kwargs.get("vector_store_query_mode")
        self.calls.append(mode)
        self.kwargs_calls.append(kwargs)
        if mode == vst.VectorStoreQueryMode.HYBRID:
            return _FakeRetriever("hybrid", self.hybrid_result, self.hybrid_error)
        return _FakeRetriever("dense", self.dense_result, self.dense_error)


@pytest.fixture
def retriever(config):
    r = Retriever(config)
    r.index = FakeIndex()
    r.reranker = None
    return r


@pytest.fixture
def generator(config):
    return Generator(config)
