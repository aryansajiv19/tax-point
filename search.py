"""Step 3: BM25 keyword search + vector search, merged with reciprocal rank fusion (RRF), then a cross-encoder rerank."""

import json
import re
import sys

from rank_bm25 import BM25Okapi

from embed import HERE, rerank_scores, vector_search

CHUNKS = {c["citation"]: c for c in json.loads((HERE / "chunks.json").read_text())}
IDS = list(CHUNKS)


def tokenize(s):
    return re.findall(r"[a-z0-9]+", s.lower())


BM25 = BM25Okapi([tokenize(f"{c['title']} {c['text']}") for c in CHUNKS.values()])


def bm25_search(query, k=20):
    scores = BM25.get_scores(tokenize(query))
    ranked = sorted(zip(IDS, scores, strict=True), key=lambda x: -x[1])[:k]
    return [(cid, s) for cid, s in ranked if s > 0]  # 0 = no words in common, so not a match


def rrf(*rankings, k=60):
    """Each ranking is a best-first list of ids. score(id) = sum of 1/(k + rank)."""
    score = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, 1):
            score[cid] = score.get(cid, 0) + 1 / (k + rank)
    return sorted(score, key=lambda c: -score[c])


def hybrid_search(query, n=5, candidates=None, rerank=True):
    if not query.strip():
        return []
    # Without rerank, 10 candidates each: with 20, chunks ranked mid-list in BOTH outscore a BM25 #1 (tested).
    # With rerank, 20: the cross-encoder can lift a deep candidate, so a wider pool helps (dev hit@5 59 vs 58).
    candidates = candidates or (20 if rerank else 10)
    vec = [cid for cid, _ in vector_search(query, k=candidates)]
    kw = [cid for cid, _ in bm25_search(query, k=candidates)]
    if not vec or not set(vec) <= set(CHUNKS):
        raise RuntimeError("Search database is missing or out of date. Run: python embed.py")
    # Always keep each retriever's #1: RRF rewards agreement, so a confident hit from only one
    # retriever (e.g. vector #1, absent from BM25) can otherwise fall out of the top n.
    ids = list(dict.fromkeys([vec[0], *kw[:1], *rrf(vec, kw)]))
    if rerank:
        # Fuse the cross-encoder's order with the hybrid order rather than replacing it: pure rerank order lost
        # hits the hybrid had (dev 56 vs 58), the fusion keeps them and lifts MRR 0.66 -> 0.81 (eval.py).
        scores = rerank_scores(query, [f"{CHUNKS[c]['title']}: {CHUNKS[c]['text']}" for c in ids])
        ids = rrf(sorted(ids, key=lambda c: -scores[ids.index(c)]), ids)
    return [CHUNKS[cid] for cid in ids[:n]]


def get_section(citation: str) -> list[dict]:
    """Get exact text by citation, e.g. "s.62" (whole section) or "s.62(2)" (one subsection).
    Returns an empty list if the index does not contain it."""
    # accepts "62", "Section 62(2)", "ITEPA 2003 s.62(2)(a)" (returns s.62(2), which contains (a))
    m = re.fullmatch(
        r"(?:ITEPA\s+)?(?:2003\s+)?(?:s\.?|sections?)?\s*(\d+[A-Z]*)\s*(\(\w+\))?(?:\s*\(\w+\))*"
        r"(?:\s+(?:of\s+)?ITEPA(?:\s+2003)?)?",
        citation.strip(),
        re.I,
    )
    if not m:
        return []
    want = f"ITEPA s.{m[1].upper()}"
    if m[2]:
        want += m[2].upper()
        return [c for cid, c in CHUNKS.items() if cid == want]
    return [c for cid, c in CHUNKS.items() if cid == want or cid.startswith(want + "(")]


if __name__ == "__main__":
    assert rrf(["a", "b"], ["b", "c"])[0] == "b"  # in both lists beats top of one
    q = " ".join(sys.argv[1:]) or "wholly, exclusively and necessarily"
    print(f"query: {q}\n")
    print("vector:", [c for c, _ in vector_search(q)])
    print("bm25:  ", [c for c, _ in bm25_search(q, 5)])
    hyb = [c["citation"] for c in hybrid_search(q)]
    print("hybrid:", hyb)
    if len(sys.argv) == 1:  # default demo: the s.336 test phrase vector search misses
        assert "ITEPA s.336(1)" not in [c for c, _ in vector_search(q)] and "ITEPA s.336(1)" in hyb
        print("\nhybrid finds s.336(1) (the 'wholly, exclusively and necessarily' test); vector alone misses it")
