"""Retrieval eval: is an expected subsection in the top 5? Vector vs BM25 vs hybrid. No API calls; runs in CI.
Questions live in evals/questions.json (shared with eval_answers.py). Exits non-zero if hybrid recall regresses."""

import json
import sys

from embed import HERE, vector_search
from search import CHUNKS, bm25_search, hybrid_search

QUESTIONS = json.loads((HERE / "evals" / "questions.json").read_text())
FLOOR = (
    58 / 64
)  # measured baseline (Dec 2026). Below this fails CI. Raise it when retrieval improves; never lower it to pass


def ranks(found, want):
    """1-based rank of the first expected citation in `found`, or None."""
    return next((i for i, cid in enumerate(found, 1) if cid in want), None)


def score(retrieve):
    hits, rr, misses = 0, 0.0, []
    for item in IN_SCOPE:
        r = ranks(retrieve(item["q"]), set(item["cite"]))
        hits += r is not None
        rr += 1 / r if r else 0
        if r is None:
            misses.append(item["id"])
    return hits, rr / len(IN_SCOPE), misses


IN_SCOPE = [x for x in QUESTIONS if x["kind"] != "refuse"]

if __name__ == "__main__":
    missing = {c for x in IN_SCOPE for c in x["cite"]} - set(CHUNKS)
    assert not missing, f"questions.json cites subsections not in the index: {missing}"
    retrievers = {
        "vector": lambda q: [c for c, _ in vector_search(q, 5)],
        "bm25": lambda q: [c for c, _ in bm25_search(q, 5)],
        "hybrid": lambda q: [c["citation"] for c in hybrid_search(q, 5)],
    }
    n = len(IN_SCOPE)
    print(
        f"{n} answerable questions ({sum(x['set'] == 'v1' for x in IN_SCOPE)} v1, "
        f"{sum(x['set'] == 'v2' for x in IN_SCOPE)} v2)\n"
    )
    print(f"{'retriever':8}  {'hit@5':>12}  {'MRR':>5}")
    results = {}
    for name, fn in retrievers.items():
        hits, mrr, misses = score(fn)
        results[name] = hits / n
        print(
            f"{name:8}  {hits:>3}/{n} {hits / n:6.1%}  {mrr:.2f}"
            + (f"   misses: {' '.join(misses)}" if name == "hybrid" else "")
        )
    if results["hybrid"] < FLOOR:
        sys.exit(f"\nFAIL: hybrid hit@5 {results['hybrid']:.1%} is below the {FLOOR:.1%} floor")
    print(f"\nOK: hybrid hit@5 is at or above the {FLOOR:.1%} floor")
