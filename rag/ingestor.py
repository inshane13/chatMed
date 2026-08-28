"""Docling-based ingestion: layout parsing, noise filtering, metadata stamping."""

import hashlib
import json
import os
import re
import uuid
from typing import Any, Dict, List, Optional

from docling.document_converter import DocumentConverter
from llama_index.core.schema import Document as LlamaDocument
from llama_index.node_parser.docling import DoclingNodeParser

from observability import get_logger
from rag.config import RAGConfig
from rag.constants import (
    CHUNK_TYPE_KEY,
    CHUNK_TYPE_TABLE,
    CHUNK_TYPE_TEXT,
    HAS_THREAD_ID_KEY,
    OWNER_ID_KEY,
    SECTION_ABSTRACT,
    SECTION_BODY_CONTENT,
    SECTION_DIAGNOSIS,
    SECTION_DISCLAIMER,
    SECTION_LAB_RESULTS,
    SECTION_METHODS,
    SECTION_RESULTS,
    SECTION_TAIL_REFERENCE,
    SECTION_TREATMENT_DOSAGE,
    SECTION_TYPE_KEY,
    SHARED_OWNER_ID,
    THREAD_ID_KEY,
)
from rag.embeddings import embed_model_for
from rag.redaction import get_phi_analyzer, redact_phi, redact_with_presidio

logger = get_logger('rag.ingestor')



class Ingestor:
    """
    Document ingestion with Docling layout-aware parsing and noise filtering.

    Features:
    - Docling DocumentConverter for multi-column layout parsing
    - Noise filtering: drops page-number/barcode chunks and running headers or
      footers (short text repeated across many pages)
    - Content-aware reference-section markers tagging tail_reference nodes
      (excluded from retrieval)
    - Stable content-addressed doc IDs for idempotent re-indexing
    """

    # Strong reference-section markers (content-aware override for tail)
    _TAIL_MARKERS = re.compile(
        r"^\s*(references|bibliography|works cited|appendix|footnotes|endnotes)\b",
        re.IGNORECASE,
    )

    # Native Docling semantic labels -> tail_reference zones
    _TAIL_LABELS = {"reference", "bibliography", "footnote"}

    # Chunks containing only page numbers, barcodes, or similar layout noise
    _PAGE_NOISE_RE = re.compile(r"^[\d\s\-\.,;:()/\\|_~*]+$")

    # Medical-genre section markers -> semantic section types (checked in order)
    _MEDICAL_SECTION_PATTERNS = [
        (SECTION_ABSTRACT, re.compile(r"^\s*abstract\b", re.IGNORECASE)),
        (SECTION_METHODS, re.compile(
            r"^\s*(methods|methodology|materials and methods|patients and methods)\b",
            re.IGNORECASE,
        )),
        (SECTION_LAB_RESULTS, re.compile(
            r"^\s*(laboratory results|lab results|laboratory findings)\b", re.IGNORECASE
        )),
        (SECTION_RESULTS, re.compile(r"^\s*(results|findings)\b", re.IGNORECASE)),
        (SECTION_DIAGNOSIS, re.compile(
            r"^\s*(diagnosis|clinical impression|impression|assessment)\b", re.IGNORECASE
        )),
        (SECTION_TREATMENT_DOSAGE, re.compile(
            r"^\s*(treatment|dosage|dosing|medication|therapy plan|management)\b",
            re.IGNORECASE,
        )),
        (SECTION_DISCLAIMER, re.compile(r"^\s*(disclaimer)\b", re.IGNORECASE)),
    ]

    def __init__(
        self,
        config: RAGConfig,
        converter: Optional[DocumentConverter] = None,
        embed_model: Optional[Any] = None,
    ):
        self.config = config
        self.converter = converter or DocumentConverter()
        self.embed_model = embed_model or embed_model_for(config)
        self.node_parser = self._build_node_parser(self.config)
        logger.info(f"Ingestor initialized with Docling and {config.embedding_model} embeddings")

    @staticmethod
    def _build_node_parser(config: RAGConfig):
        """Build the Docling node parser, applying chunk config when supported."""
        try:
            return DoclingNodeParser(
                chunk_size=config.chunk_size, chunk_overlap=config.chunk_overlap
            )
        except TypeError:
            logger.warning(
                "DoclingNodeParser does not accept chunk_size/chunk_overlap; using defaults"
            )
            return DoclingNodeParser()

    @staticmethod
    def _extract_page_number(node) -> int:
        page_numbers = []
        for item in node.metadata.get("doc_items", []) or []:
            for prov in item.get("prov", []) or []:
                page_no = prov.get("page_no")
                if page_no is not None:
                    page_numbers.append(int(page_no))
        return min(page_numbers) if page_numbers else 1

    @staticmethod
    def _origin_source(node) -> Optional[str]:
        origin = node.metadata.get("origin")
        if isinstance(origin, dict):
            return origin.get("filename")
        return None

    @staticmethod
    def stable_doc_id(file_path: str) -> str:
        """Content-aware stable ID for idempotent re-indexing later."""
        try:
            h = hashlib.sha256()
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(65536), b""):
                    h.update(chunk)
            return h.hexdigest()[:16]
        except Exception:
            return hashlib.sha256(file_path.encode()).hexdigest()[:16]

    @staticmethod
    def _semantic_label(node) -> Optional[str]:
        """Resolve the native Docling layout label for a node, if present."""
        dl_meta = node.metadata.get("dl_meta")
        if isinstance(dl_meta, dict):
            label = dl_meta.get("label")
            if label:
                return str(label).lower()
        label = node.metadata.get("label")
        if label:
            return str(label).lower()
        return None

    def load_pdf(self, file_path: str) -> List[LlamaDocument]:
        logger.info(f"Loading PDF with Docling: {file_path}")
        try:
            result = self.converter.convert(file_path)
            doc_name = os.path.basename(file_path)
            total_pages = len(result.pages) if hasattr(result, "pages") else 1
            dl_doc = result.document
            metadata = {
                "source": file_path,
                "document_name": doc_name,
                "file_name": doc_name,
                "total_pages": total_pages,
                "doc_id": self.stable_doc_id(file_path),
            }
            documents = [
                LlamaDocument(
                    text=json.dumps(dl_doc.export_to_dict(), ensure_ascii=False),
                    metadata=metadata,
                )
            ]
            logger.info(f"Extracted {total_pages} pages from {doc_name} via Docling")
            return documents
        except Exception as e:
            logger.error(f"Docling failed for {file_path}: {e}")
            raise

    def _classify_section(self, node) -> str:
        """Cascade: native label -> tail markers -> medical markers -> body_content."""
        label = self._semantic_label(node)
        if label in self._TAIL_LABELS:
            return SECTION_TAIL_REFERENCE
        text_start = (node.text or "")[:200]
        if self._TAIL_MARKERS.search(text_start):
            return SECTION_TAIL_REFERENCE
        for section, pattern in self._MEDICAL_SECTION_PATTERNS:
            if pattern.search(text_start):
                return section
        return SECTION_BODY_CONTENT

    @staticmethod
    def _chunk_type(node) -> str:
        """Table vs text chunk type from the native Docling layout label."""
        if Ingestor._semantic_label(node) == "table":
            return CHUNK_TYPE_TABLE
        return CHUNK_TYPE_TEXT

    def process_pdf(
        self, file_path: str, doc_type: Optional[str] = None, owner_id: Optional[str] = None,
        thread_id: Optional[str] = None,
    ) -> List:
        documents = self.load_pdf(file_path)
        total_pages = documents[0].metadata.get("total_pages", 1)
        doc_name = documents[0].metadata.get("document_name", "Unknown")
        doc_id = documents[0].metadata.get("doc_id", "")
        effective_doc_type = doc_type or self.config.default_doc_type

        nodes = self.node_parser.get_nodes_from_documents(documents)

        # 1) Drop page-number / barcode-only noise (length-capped so longer
        #    numeric content such as table cells is preserved)
        before = len(nodes)

        def _is_page_noise(node) -> bool:
            text = (node.text or "").strip()
            return bool(text) and len(text) <= 64 and bool(self._PAGE_NOISE_RE.match(text))

        nodes = [n for n in nodes if not _is_page_noise(n)]
        if before != len(nodes):
            logger.info(f"Dropped {before - len(nodes)} page-number/barcode noise chunks")

        # 2) Drop running headers/footers: short text repeated on many pages
        before = len(nodes)
        repeat_threshold = max(
            self.config.header_footer_repeat_pages, (total_pages + 1) // 2
        )
        page_counts: Dict[str, set] = {}
        for n in nodes:
            text = self._normalize_text(n)
            if 0 < len(text) <= self.config.header_footer_max_chars:
                page_counts.setdefault(text, set()).add(self._extract_page_number(n))
        repeated = {
            text
            for text, pages in page_counts.items()
            if len(pages) >= repeat_threshold
        }
        if repeated:
            nodes = [n for n in nodes if self._normalize_text(n) not in repeated]
            logger.info(
                f"Dropped {before - len(nodes)} running header/footer chunks "
                f"(repeat_pages>={repeat_threshold})"
            )

        # 3) Drop near-empty / noise chunks
        before = len(nodes)
        nodes = [n for n in nodes if len((n.text or "").strip()) >= self.config.min_chunk_chars]
        if before != len(nodes):
            logger.info(f"Dropped {before - len(nodes)} near-empty chunks (min_chars={self.config.min_chunk_chars})")

        counts: Dict[str, int] = {}

        for i, node in enumerate(nodes):
            page_number = self._extract_page_number(node)
            section_type = self._classify_section(node)
            counts[section_type] = counts.get(section_type, 0) + 1

            if self.config.phi_redaction:
                node.text = self._redact_text(node.text or "")

            node.node_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}:{i}"))

            node.metadata.update(
                {
                    "page_number": page_number,
                    SECTION_TYPE_KEY: section_type,
                    CHUNK_TYPE_KEY: self._chunk_type(node),
                    "chunk_index": i,
                    "document_name": doc_name,
                    "doc_id": doc_id,
                    "doc_type": effective_doc_type,
                    OWNER_ID_KEY: owner_id or SHARED_OWNER_ID,
                    THREAD_ID_KEY: thread_id,
                    HAS_THREAD_ID_KEY: thread_id is not None,
                    "source": self._origin_source(node) or documents[0].metadata.get("source", file_path),
                }
            )
            # Keep payload lean
            node.metadata.pop("doc_items", None)
            node.metadata.pop("captions", None)

        logger.info(
            f"Created {len(nodes)} nodes from {doc_name} (doc_type={effective_doc_type}, "
            f"owner_id={owner_id or SHARED_OWNER_ID}, phi_redaction={self.config.phi_redaction}) "
            f"| sections={counts}"
        )
        return nodes

    @staticmethod
    def _normalize_text(node) -> str:
        """Collapse whitespace for reliable header/footer repetition matching."""
        return " ".join((node.text or "").split())

    def _redact_text(self, text: str) -> str:
        """PHI redaction preferring Presidio NER when available."""
        analyzer = get_phi_analyzer()
        if analyzer is None:
            return redact_phi(text)
        try:
            return redact_with_presidio(text, analyzer)
        except Exception as e:
            logger.warning(f"Presidio redaction failed ({e}); using regex fallback")
            return redact_phi(text)
