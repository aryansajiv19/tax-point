"""Retrieval eval: is an expected subsection in the top 5? Vector vs BM25 vs hybrid vs hybrid+rerank. No API calls; runs in CI.
Questions live in evals/questions.json (shared with eval_answers.py). Exits non-zero if hybrid recall regresses."""

import json
import sys

from embed import HERE, vector_search
from search import CHUNKS, bm25_search, hybrid_search

QUESTIONS = json.loads((HERE / "evals" / "questions.json").read_text())
# Minimum hits for the production retriever (hybrid+rerank), per split, as measured. Below either fails CI. Raise when retrieval improves; never lower.
FLOOR = {"dev": 59, "held-out": 27}


def ranks(found, want):
    """1-based rank of the first expected citation in `found`, or None."""
    return next((i for i, cid in enumerate(found, 1) if cid in want), None)


def score(retrieve, items=None):
    items = IN_SCOPE if items is None else items
    hits, rr, misses = 0, 0.0, []
    for item in items:
        r = ranks(retrieve(item["q"]), set(item["cite"]))
        hits += r is not None
        rr += 1 / r if r else 0
        if r is None:
            misses.append(item["id"])
    return hits, rr / len(items), misses


IN_SCOPE = [x for x in QUESTIONS if x["kind"] != "refuse"]

if __name__ == "__main__":
    missing = {c for x in IN_SCOPE for c in x["cite"]} - set(CHUNKS)
    assert not missing, f"questions.json cites subsections not in the index: {missing}"
    retrievers = {
        "vector": lambda q: [c for c, _ in vector_search(q, 5)],
        "bm25": lambda q: [c for c, _ in bm25_search(q, 5)],
        "hybrid": lambda q: [c["citation"] for c in hybrid_search(q, 5, rerank=False)],
        "hybrid+rerank": lambda q: [c["citation"] for c in hybrid_search(q, 5)],
    }
    n = len(IN_SCOPE)
    dev = [x for x in IN_SCOPE if x["set"] in ("v1", "v2")]
    held = [x for x in IN_SCOPE if x["set"] == "v3"]  # written before any reranker experiment; never tuned on
    print(f"{n} answerable questions: {len(dev)} dev (v1+v2), {len(held)} held out (v3)\n")
    print(f"{'retriever':14}  {'all hit@5':>9}  {'MRR':>4}  {'dev (MRR)':>12}  {'held-out (MRR)':>14}")
    results = {}
    for name, fn in retrievers.items():
        hits, mrr, misses = score(fn)
        dh, dmrr, _ = score(fn, dev)
        hh, hmrr, _ = score(fn, held)
        results[name] = {"dev": dh, "held-out": hh}
        print(
            f"{name:14}  {hits:>3}/{n} {hits / n:4.0%}  {mrr:.2f}  {dh:>3}/{len(dev)} {dmrr:.2f}  {hh:>4}/{len(held)} {hmrr:.2f}"
            + (f"   misses: {' '.join(misses)}" if name.startswith("hybrid") else "")
        )
    got = results["hybrid+rerank"]
    if any(got[k] < FLOOR[k] for k in FLOOR):
        sys.exit(f"\nFAIL: hybrid+rerank hit@5 {got} is below the floor {FLOOR}")
    print(f"\nOK: hybrid+rerank hit@5 {got} is at or above the floor {FLOOR}")
