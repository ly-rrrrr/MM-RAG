"""
No-ground-truth RAG evaluation.

This script evaluates only metrics that do not require a reference answer:
  - context_precision: query-context embedding similarity
  - faithfulness: LLM Judge first, embedding fallback
  - answer_relevancy: query-answer embedding similarity
  - latency: retrieval / LLM / total time

Usage:
    python tests/evaluation/retrievalCode/evaluate_rag_no_gt.py --version V3
"""

import argparse
import asyncio
import json
import time
from pathlib import Path

import numpy as np

from evaluate_rag import (
    EVAL_THRESHOLD,
    EVAL_TOP_K,
    REPORT_BASE_DIR,
    VERSION_PRESETS,
    _compute_answer_relevancy,
    _compute_faithfulness,
    _cosine_sim,
    run_rag,
)
from app.core.config import settings
from app.services.embedding import EmbeddingService


DATASET_PATH = Path(__file__).parent / "eval_dataset_no_gt.json"
REPORT_DIR = REPORT_BASE_DIR / "NoGroundTruthReport"
MAX_CONCURRENT = 2


def _context_precision(question: str, contexts: list[str]) -> float:
    if not contexts:
        return 0.0
    q_emb = EmbeddingService.embed_query(question)
    c_embs = EmbeddingService.embed_texts([c for c in contexts if c])
    if not c_embs:
        return 0.0
    sims = [_cosine_sim(q_emb, c_emb) for c_emb in c_embs]
    relevant = sum(1 for sim in sims if sim >= EVAL_THRESHOLD)
    return round(relevant / len(sims), 4)


async def _run_one(item: dict, idx: int, total: int, sem: asyncio.Semaphore) -> dict:
    async with sem:
        question = item["question"]
        result = await run_rag(question, top_k=EVAL_TOP_K)
        faithfulness = await _compute_faithfulness(
            result["answer"],
            result["contexts"],
            question=question,
        )
        record = {
            "id": item["id"],
            "category": item.get("category", ""),
            "question": question,
            "original_question": item.get("original_question"),
            "answer": result["answer"],
            "contexts": result["contexts"],
            "context_precision": _context_precision(question, result["contexts"]),
            "faithfulness": round(faithfulness["score"], 4),
            "answer_relevancy": round(_compute_answer_relevancy(question, result["answer"]), 4),
            "retrieval_ms": result["retrieval_ms"],
            "llm_ms": result["llm_ms"],
            "total_ms": result["total_ms"],
            "faithful_lowest_sentence": faithfulness.get("lowest_sentence", ""),
            "faithful_lowest_score": faithfulness.get("lowest_score", 1.0),
            "faithful_lowest_reason": faithfulness.get("lowest_reason", ""),
        }
        print(
            f"  [{idx}/{total}] context_precision={record['context_precision']:.4f} "
            f"faithfulness={record['faithfulness']:.4f} "
            f"answer_relevancy={record['answer_relevancy']:.4f} "
            f"total={record['total_ms']:.0f}ms | {question[:30]}"
        )
        return record


def _summary(records: list[dict]) -> dict:
    def avg(key: str) -> float:
        vals = [r[key] for r in records]
        return round(float(np.mean(vals)), 4) if vals else 0.0

    return {
        "count": len(records),
        "context_precision": avg("context_precision"),
        "faithfulness": avg("faithfulness"),
        "answer_relevancy": avg("answer_relevancy"),
        "avg_retrieval_ms": round(float(np.mean([r["retrieval_ms"] for r in records])), 1) if records else 0.0,
        "avg_llm_ms": round(float(np.mean([r["llm_ms"] for r in records])), 1) if records else 0.0,
        "avg_total_ms": round(float(np.mean([r["total_ms"] for r in records])), 1) if records else 0.0,
    }


def _save_report(version: str, records: list[dict], summary: dict) -> None:
    out_dir = REPORT_DIR / version
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "version": version,
        "config": {
            "rerank_enabled": settings.RERANK_ENABLED,
            "vector_weight": settings.VECTOR_WEIGHT,
            "bm25_weight": settings.BM25_WEIGHT,
            "score_threshold": settings.RETRIEVAL_SCORE_THRESHOLD,
            "rerank_multiplier": settings.RERANK_MULTIPLIER,
            "top_k": EVAL_TOP_K,
        },
        "summary": summary,
        "detail": records,
    }
    json_path = out_dir / "no_gt_eval_report.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# No-Ground-Truth RAG Evaluation",
        "",
        f"- version: `{version}`",
        f"- time: `{payload['timestamp']}`",
        "",
        "## Summary",
        "",
        "| metric | value |",
        "|---|---:|",
    ]
    for key, value in summary.items():
        lines.append(f"| {key} | {value} |")
    lines.extend(["", "## Detail", "", "| id | category | question | context_precision | faithfulness | answer_relevancy | total_ms |", "|---:|---|---|---:|---:|---:|---:|"])
    for r in records:
        q = r["question"].replace("|", " ")[:60]
        lines.append(
            f"| {r['id']} | {r['category']} | {q} | {r['context_precision']} | "
            f"{r['faithfulness']} | {r['answer_relevancy']} | {round(r['total_ms'], 1)} |"
        )

    md_path = out_dir / "no_gt_eval_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[Report] JSON: {json_path}")
    print(f"[Report] Markdown: {md_path}")


async def main(version: str) -> None:
    preset = VERSION_PRESETS[version]
    settings.RERANK_ENABLED = preset["rerank_enabled"]
    settings.VECTOR_WEIGHT = preset["vector_weight"]
    settings.BM25_WEIGHT = preset["bm25_weight"]
    settings.RETRIEVAL_SCORE_THRESHOLD = preset["score_threshold"]
    settings.RERANK_MULTIPLIER = preset["rerank_multiplier"]

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    print(f"[Dataset] {DATASET_PATH} | {len(dataset)} items")
    print(f"[Version] {version} | {preset['name']}")

    sem = asyncio.Semaphore(MAX_CONCURRENT)
    records = await asyncio.gather(*[
        _run_one(item, idx + 1, len(dataset), sem)
        for idx, item in enumerate(dataset)
    ])
    summary = _summary(records)
    print("\n[Summary]")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    _save_report(version, records, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="No-ground-truth RAG evaluation")
    parser.add_argument("--version", default="V3", choices=list(VERSION_PRESETS.keys()))
    args = parser.parse_args()
    asyncio.run(main(args.version))
