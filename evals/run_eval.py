"""Golden-set evaluation runner for the chatMed RAG pipeline.

Usage:
    uv run python -m evals.run_eval --mock                    # offline smoke, no services
    uv run python -m evals.run_eval --retrieval-only          # live Qdrant + embeddings, no LLM
    uv run python -m evals.run_eval                           # full live run incl. generation
    uv run python -m evals.run_eval --index-corpus            # (live) index evals/corpus.jsonl first

Dataset cases live in evals/dataset.jsonl against the synthetic teaching
corpus in evals/corpus.jsonl (page numbers are ground truth). Metrics are the
pure functions in evals.metrics; this module only orchestrates I/O.
"""

import argparse
import asyncio
import json
import re
import sys
import time
from contextlib import aclosing
from pathlib import Path
from typing import List, Optional, Set

from evals.metrics import (
    abstention_correct,
    citation_precision,
    keyword_coverage,
    mrr,
    recall_at_k,
)
from rag_engine import TASK_QA, RAGConfig, RAGEngine, is_low_confidence

BASE_DIR = Path(__file__).resolve().parent
RECALL_K = 5  # fixed retrieval depth for Recall@K
STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "not", "but", "you", "your", "any", "can", "may", "into",
    "than", "then", "when", "what", "which", "will", "about", "per", "how",
}


# ---------------------------------------------------------------------------
# Dataset / corpus loading
# ---------------------------------------------------------------------------

def load_jsonl(path: Path) -> List[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def expected_pairs(case: dict) -> Set[tuple]:
    return {(p["doc_id"], p["page"]) for p in case.get("expected_pages", [])}


def ranked_pages(nodes) -> List[int]:
    """Pages in relevance order (the order reranking left them in)."""
    return [
        n.metadata.get("page_number")
        for n in nodes
        if isinstance(n.metadata.get("page_number"), int)
    ]


def abstained_decision(nodes, config: RAGConfig, retriever) -> bool:
    """Abstention decision for eval cases.

    Zero hits always counts as abstention here (unlike the chat app, which
    gives zero-hit turns a distinct "no passages" reply); the score rule is
    the shared ``is_low_confidence`` definition.
    """
    if not nodes:
        return True
    return is_low_confidence(
        nodes, config.abstention_score, getattr(retriever, "reranker", None) is not None
    )


# ---------------------------------------------------------------------------
# Mock mode: lexical scorer + canned generator (no external services)
# ---------------------------------------------------------------------------

class MockNode:
    def __init__(self, doc_id: str, title: str, page: int, chunk: int, text: str):
        self.text = text
        self.score = 0.0
        self.node_id = f"{doc_id}:{chunk}"
        self.metadata = {
            "doc_id": doc_id,
            "document_name": title,
            "page_number": page,
            "chunk_index": chunk,
            "section_type": "body_content",
            "chunk_type": "text",
            "owner_id": "shared",
        }


def _tokens(text: str) -> Set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if w not in STOPWORDS and len(w) > 2}


class MockRetriever:
    """Token-overlap scorer over the golden corpus; ranks honestly."""

    def __init__(self, corpus_rows: List[dict]):
        self.nodes: List[MockNode] = []
        for row in corpus_rows:
            for idx, page in enumerate(row["pages"]):
                self.nodes.append(
                    MockNode(row["doc_id"], row["title"], page["page"], idx, page["text"])
                )

    def retrieve(self, query, session_id=None, task=TASK_QA, owner_id=None, extra_doc_ids=None):
        q_tokens = _tokens(query)
        scored = []
        for node in self.nodes:
            hay = _tokens(node.text)
            overlap = len(q_tokens & hay)
            node.score = overlap / max(len(q_tokens), 1)
            if node.score > 0:
                scored.append(node)
        scored.sort(key=lambda n: n.score, reverse=True)

        # Whole-corpus questions ("pediatric sepsis") legitimately match many
        # pages weakly; the abstention label relies on near-zero confidence.
        top = scored[:5]
        return [n for n in top if n.score >= 0.15]


async def evaluate_case(
    case: dict,
    retrieve_fn,
    generate_fn,
    config: RAGConfig,
    retriever_obj,
    generation: bool,
) -> dict:
    nodes = retrieve_fn(case["question"])
    abstained = abstained_decision(nodes, config, retriever_obj)
    exp_pages = sorted({p for _, p in expected_pairs(case)})
    r_pages = ranked_pages(nodes)
    result = {
        "id": case["id"],
        "task": case.get("task", TASK_QA),
        "abstained": abstained,
        "abstention_ok": abstention_correct(
            case.get("expect_abstention", False), abstained
        ),
        "hits": len(r_pages),
    }

    if abstained:
        result.update(recall=1.0 if not exp_pages else 0.0, mrr=1.0 if not exp_pages else 0.0,
                      keywords=None, citations=None)
        return result

    result["recall"] = recall_at_k(exp_pages, r_pages, k=RECALL_K) if exp_pages else 0.0
    result["mrr"] = mrr(exp_pages, r_pages) if exp_pages else 0.0

    answer = ""
    if generation and generate_fn is not None:
        answer = await generate_fn(case["question"], nodes, case.get("task", TASK_QA))
    if answer:
        kws = case.get("answer_keywords", [])
        result["keywords"] = keyword_coverage(kws, answer) if kws else None
        result["citations"] = citation_precision(answer, set(r_pages))
    else:
        result["keywords"] = None
        result["citations"] = None
    return result


def print_report(results: List[dict], elapsed: float) -> bool:
    def fmt(v) -> str:
        return "-" if v is None else f"{v:.2f}"

    print(f"\n{'case':32} {'task':10} {'hits':>4} {'rec':>5} {'mrr':>5} "
          f"{'kw':>5} {'cite':>5} {'abst':>12}")
    all_ok = True
    kw_vals, cite_vals, recalls, mrrs = [], [], [], []
    for r in results:
        ok = r["abstention_ok"] and (
            not any(r[k] is not None and r[k] < 0.5 for k in ("recall", "keywords"))
        )
        all_ok &= ok
        flag = "" if ok else "  << FAIL"
        print(f"{r['id']:32} {r['task']:10} {r['hits']:>4} {fmt(r['recall']):>5} "
              f"{fmt(r['mrr']):>5} {fmt(r['keywords']):>5} {fmt(r['citations']):>5} "
              f"{str(r['abstained']):>12}{flag}")
        recalls.append(r["recall"])
        mrrs.append(r["mrr"])
        if r["keywords"] is not None:
            kw_vals.append(r["keywords"])
        if r["citations"] is not None:
            cite_vals.append(r["citations"])

    def avg(xs):
        return sum(xs) / len(xs) if xs else float("nan")

    print("-" * 92)
    print(f"Recall@expected avg={avg(recalls):.3f}  MRR avg={avg(mrrs):.3f}  "
          f"keyword-cov avg={avg(kw_vals):.3f}  citation-precision avg={avg(cite_vals):.3f}  "
          f"in {elapsed:.1f}s")
    return all_ok


# ---------------------------------------------------------------------------
# Live mode helpers
# ---------------------------------------------------------------------------

def corpus_to_nodes(corpus_rows):
    from llama_index.core.schema import TextNode

    nodes = []
    for row in corpus_rows:
        for idx, page in enumerate(row["pages"]):
            node = TextNode(text=page["text"], metadata={
                "document_name": row["title"],
                "file_name": row["title"],
                "total_pages": len(row["pages"]),
                "doc_id": row["doc_id"],
                "page_number": page["page"],
                "section_type": "body_content",
                "chunk_type": "text",
                "chunk_index": idx,
                "doc_type": "general",
                "owner_id": "shared",
                "source": f"evals://{row['doc_id']}",
            })
            nodes.append(node)
    return nodes


# ---------------------------------------------------------------------------

async def main_async(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mock", action="store_true", help="Offline mode using a lexical mock retriever")
    parser.add_argument("--retrieval-only", action="store_true", help="Skip LLM generation (retrieval metrics only)")
    parser.add_argument("--dataset", default=str(BASE_DIR / "dataset.jsonl"))
    parser.add_argument("--corpus", default=str(BASE_DIR / "corpus.jsonl"))
    parser.add_argument("--index-corpus", action="store_true", help="(live) index the golden corpus into Qdrant first")
    parser.add_argument("--strict", action="store_true", help="Exit 1 when any case fails its expectations")
    args = parser.parse_args(argv)

    cases = load_jsonl(Path(args.dataset))
    corpus_rows = load_jsonl(Path(args.corpus))
    config = RAGConfig.from_env()
    started = time.monotonic()

    if args.mock:
        retriever_obj = MockRetriever(corpus_rows)
        config = config.model_copy(update={"abstention_score": None})
        def retrieve_fn(q):
            return retriever_obj.retrieve(q)
        # Canned answers would make keyword/citation metrics meaningless;
        # mock mode validates retrieval + harness plumbing only.
        results = []
        for case in cases:
            results.append(await evaluate_case(case, retrieve_fn, None, config,
                                               retriever_obj, generation=False))
    else:
        engine = RAGEngine(config=config)
        if args.index_corpus:
            engine.retriever.add_nodes(corpus_to_nodes(corpus_rows))
            print(f"Indexed {len(corpus_to_nodes(corpus_rows))} golden nodes")
        retriever_obj = engine.retriever

        def retrieve_fn(q):
            return engine.retrieve(q, session_id=f"eval-{int(time.time())}")

        async def generate_fn(question, nodes, task):
            parts = []
            # Same teardown convention as the app: close the stream in-task
            # so a mid-eval error/cancel never orphans httpcore cleanup.
            async with aclosing(
                engine.generate_stream(question, nodes=nodes, history=[], task=task)
            ) as events:
                async for event in events:
                    if event.kind == "answer":
                        parts.append(event.text)
            return "".join(parts)

        results = []
        for case in cases:
            results.append(await evaluate_case(case, retrieve_fn, generate_fn, config,
                                               retriever_obj, generation=not args.retrieval_only))

    all_ok = print_report(results, time.monotonic() - started)
    if args.strict and not all_ok:
        print("STRICT: at least one case failed expectations")
        return 1
    return 0


def main() -> None:
    sys.exit(asyncio.run(main_async()))


if __name__ == "__main__":
    main()
