import json
from dataclasses import dataclass
from typing import Callable, List, Tuple

from .chunker import Chunk


@dataclass
class EvalCase:
    query: str
    expected_keywords: List[str]


@dataclass
class EvalMetrics:
    mode: str
    recall_at_k: float
    mrr: float
    k: int
    num_queries: int


def load_eval_set(path: str) -> List[EvalCase]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return [EvalCase(query=item["query"], expected_keywords=item["expected_keywords"]) for item in raw]


def is_relevant(chunk_text: str, expected_keywords: List[str]) -> bool:
    lowered = chunk_text.lower()
    return all(kw.lower() in lowered for kw in expected_keywords)


def compute_metrics(ranked_texts: List[str], expected_keywords: List[str]) -> Tuple[float, float]:
    """Return (hit_at_k, reciprocal_rank) for a single query."""
    for rank, text in enumerate(ranked_texts, start=1):
        if is_relevant(text, expected_keywords):
            return 1.0, 1.0 / rank
    return 0.0, 0.0


def evaluate_retriever(
    mode: str,
    search_fn: Callable[[str, int], List[Tuple[Chunk, float]]],
    eval_cases: List[EvalCase],
    k: int = 3,
) -> EvalMetrics:
    recalls: List[float] = []
    rrs: List[float] = []

    for case in eval_cases:
        results = search_fn(case.query, k)
        texts = [chunk.text for chunk, _ in results]
        hit, rr = compute_metrics(texts, case.expected_keywords)
        recalls.append(hit)
        rrs.append(rr)

    n = len(eval_cases) or 1
    return EvalMetrics(
        mode=mode,
        recall_at_k=sum(recalls) / n,
        mrr=sum(rrs) / n,
        k=k,
        num_queries=len(eval_cases),
    )
