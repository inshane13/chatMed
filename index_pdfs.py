"""
PDF Indexing Script

Uses Docling-based ingestion and indexes the resulting nodes in Qdrant.

Design:
- Idempotent: node IDs are derived from a content checksum (doc_id) + chunk index, so
  re-indexing upserts the same points (no Qdrant duplicates).
- Incremental: a local manifest (index_manifest.json) records doc_id per file, so
  unchanged PDFs are skipped on subsequent runs. Use --force to re-index everything.
- Recursive: discovers ``*.pdf`` (and ``*.PDF``) under the target directory.
"""

import argparse
import glob
import json
import os
import sys
from typing import Any, Dict, List

from observability import get_logger, setup_logging
from rag_engine import SHARED_OWNER_ID, RAGConfig, RAGEngine

setup_logging()
logger = get_logger("index_pdfs")

DEFAULT_PDF_DIR = "./documents"
DEFAULT_MANIFEST_PATH = "data/index_manifest.json"


def discover_pdfs(pdf_dir: str) -> List[str]:
    """Return all PDF files under ``pdf_dir`` (recursive, case-insensitive)."""
    if not os.path.isdir(pdf_dir):
        logger.error(f"PDF directory does not exist: {pdf_dir}")
        return []
    patterns = ["**/*.pdf", "**/*.PDF"]
    seen: Dict[str, str] = {}
    for pattern in patterns:
        for path in glob.glob(os.path.join(pdf_dir, pattern), recursive=True):
            if os.path.isfile(path):
                seen[path] = path
    return sorted(seen)


def load_manifest(manifest_path: str) -> Dict[str, str]:
    """Return {file_path: doc_id} for previously indexed files."""
    if not os.path.exists(manifest_path):
        return {}
    try:
        with open(manifest_path, "r") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError) as e:
        logger.warning(f"Could not read manifest ({e}); starting fresh")
        return {}


def save_manifest(manifest: Dict[str, str], manifest_path: str) -> None:
    """Persist the manifest atomically, creating parent dirs as needed."""
    os.makedirs(os.path.dirname(manifest_path) or ".", exist_ok=True)
    tmp = manifest_path + ".tmp"
    try:
        with open(tmp, "w") as f:
            json.dump(manifest, f, indent=2)
        os.replace(tmp, manifest_path)
    except OSError as e:
        logger.warning(f"Could not write manifest: {e}")


def run_indexing(
    pdf_dir: str = DEFAULT_PDF_DIR,
    collection: str = None,
    force: bool = False,
    manifest_path: str = DEFAULT_MANIFEST_PATH,
    doc_type: str = None,
    owner: str = "shared",
) -> int:
    """Index PDFs into Qdrant. Returns a process exit code (0 = success)."""
    config = RAGConfig.from_env()
    if collection:
        data = config.model_dump()
        data["collection_name"] = collection
        try:
            config = RAGConfig.model_validate(data)
        except ValueError as e:
            logger.error(f"Invalid --collection value: {e}")
            return 2
    effective_doc_type = doc_type or config.default_doc_type
    effective_owner = (owner or "").strip() or SHARED_OWNER_ID

    logger.info("=" * 60)
    logger.info("PDF INDEXING")
    logger.info("=" * 60)
    logger.info(f"PDF directory: {pdf_dir}")
    logger.info(f"Embedding Model: {config.embedding_model}")
    logger.info(f"Qdrant URL: {config.qdrant_url}")
    logger.info(f"Collection: {config.collection_name}")
    logger.info(f"Re-ranker: {config.reranker_model}")
    logger.info(f"Doc type tag: {effective_doc_type}")
    logger.info(f"Owner tag: {effective_owner}")
    logger.info(f"Force re-index: {force}")
    logger.info("=" * 60)

    logger.info("Initializing RAG components...")
    engine = RAGEngine(config)
    ingestor = engine.ingestor
    retriever = engine.retriever

    pdf_files = discover_pdfs(pdf_dir)
    if not pdf_files:
        logger.error(f"No PDFs found under {pdf_dir}")
        return 1

    logger.info(f"Found {len(pdf_files)} document(s) to process")

    old_manifest = load_manifest(manifest_path)
    manifest = {} if force else dict(old_manifest)

    stale_doc_ids: List[str] = []
    for path, doc_id in old_manifest.items():
        if path not in pdf_files:
            stale_doc_ids.append(doc_id)
            manifest.pop(path, None)
            logger.info(f"[prune] Dropped stale manifest entry: {path}")
    if stale_doc_ids:
        logger.info(f"Cleaning {len(stale_doc_ids)} removed document(s) from Qdrant...")
        for doc_id in stale_doc_ids:
            retriever.delete_doc(doc_id)

    pending: List[str] = []
    skipped = 0

    for pdf_path in pdf_files:
        doc_id = ingestor.stable_doc_id(pdf_path)
        if manifest.get(pdf_path) == doc_id:
            skipped += 1
            logger.info(f"[skip] Unchanged: {os.path.basename(pdf_path)}")
        else:
            pending.append(pdf_path)

    logger.info(f"To process: {len(pending)} | skipped (unchanged): {skipped}")

    if not pending:
        logger.info("All documents are already indexed. Nothing to do.")
        return 0

    all_chunks: List[Any] = []
    processed_doc_ids: List[str] = []
    processed_count = 0
    failed = 0

    for i, pdf_path in enumerate(pending, 1):
        filename = os.path.basename(pdf_path)
        logger.info(f"[{i}/{len(pending)}] Processing: {filename}")
        try:
            doc_id = ingestor.stable_doc_id(pdf_path)
            chunks = ingestor.process_pdf(
                pdf_path, doc_type=effective_doc_type, owner_id=effective_owner
            )
            all_chunks.extend(chunks)
            processed_doc_ids.append(doc_id)
            processed_count += 1
            manifest[pdf_path] = doc_id
            logger.info(f"   Extracted {len(chunks)} semantic chunks")
        except Exception as e:
            failed += 1
            logger.warning(f"   Failed: {e}")
            continue

    if not all_chunks:
        logger.error("No text could be extracted from any documents.")
        logger.info("Check if PDFs are scanned images (requires OCR).")
        return 1

    logger.info("=" * 60)
    logger.info("SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Documents processed: {processed_count}")
    logger.info(f"Documents failed: {failed}")
    logger.info(f"Total new chunks: {len(all_chunks)}")

    logger.info("Purging previous versions of re-indexed documents...")
    for doc_id in processed_doc_ids:
        retriever.delete_doc(doc_id)

    logger.info("Indexing into Qdrant...")
    try:
        retriever.build_index(all_chunks)
        logger.info("Successfully indexed!")
    except Exception as e:
        logger.error(f"Indexing failed: {e}")
        return 1

    save_manifest(manifest, manifest_path)

    logger.info("=" * 60)
    logger.info("INDEXING COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Qdrant dashboard: {config.qdrant_url}/dashboard")
    logger.info(f"Collection: {config.collection_name}")
    logger.info("=" * 60)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Index PDFs into Qdrant.")
    parser.add_argument(
        "--dir",
        default=DEFAULT_PDF_DIR,
        help=f"Directory to scan for PDFs (recursive). Default: {DEFAULT_PDF_DIR}",
    )
    parser.add_argument(
        "--collection",
        default=None,
        help="Qdrant collection to index into (overrides QDRANT_COLLECTION_NAME).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-index all documents, ignoring the incremental manifest.",
    )
    parser.add_argument(
        "--manifest",
        default=DEFAULT_MANIFEST_PATH,
        help=f"Path to the incremental index manifest. Default: {DEFAULT_MANIFEST_PATH}",
    )
    parser.add_argument(
        "--doc-type",
        default=None,
        help="doc_type metadata tag for indexed documents "
             "(default: DOC_TYPE env var or 'general').",
    )
    parser.add_argument(
        "--owner",
        default=SHARED_OWNER_ID,
        help="owner_id metadata tag controlling retrieval isolation. "
             f"Default: '{SHARED_OWNER_ID}' (visible to everyone); "
             "set to a user id to keep the corpus private.",
    )
    args = parser.parse_args()
    return run_indexing(
        pdf_dir=args.dir,
        collection=args.collection,
        force=args.force,
        manifest_path=args.manifest,
        doc_type=args.doc_type,
        owner=args.owner,
    )


if __name__ == "__main__":
    sys.exit(main())
