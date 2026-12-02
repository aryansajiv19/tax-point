"""Step 3: BM25 keyword search + vector search, merged with reciprocal rank fusion (RRF)."""
import json
import re
import sys

from rank_bm25 import BM25Okapi

from embed import HERE, vector_search

CHUNKS = {c["citation"]: c for c in json.load(open(HERE / "chunks.json"))}
IDS = list(CHUNKS)


def tokenize(s):
    return re.findall(r"[a-z0-9]+", s.lower())


BM25 = BM25Okapi([tokenize(f'{c["title"]} {c["text"]}') for c in CHUNKS.values()])


def bm25_search(query, k=20):
    scores = BM25.get_scores(tokenize(query))
    ranked = sorted(zip(IDS, scores), key=lambda x: -x[1])[:k]
    return [(cid, s) for cid, s in ranked if s > 0]  # 0 = no words in common, so not a match


def rrf(*rankings, k=60):
    """Each ranking is a best-first list of ids. score(id) = sum of 1/(k + rank)."""
    score = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, 1):
            score[cid] = score.get(cid, 0) + 1 / (k + rank)
    return sorted(score, key=lambda c: -score[c])


def hybrid_search(query, n=5, candidates=10):
    if not query.strip():
        return []
    # 10 candidates each: with 20, chunks ranked mid-list in BOTH outscore a BM25 #1 (tested).
    vec = [cid for cid, _ in vector_search(query, k=candidates)]
    kw = [cid for cid, _ in bm25_search(query, k=candidates)]
    if not vec or not set(vec) <= set(CHUNKS):
        raise RuntimeError("Search database is missing or out of date. Run: python embed.py")
    # Always keep each retriever's #1: RRF rewards agreement, so a confident hit from only one
    # retriever (e.g. vector #1, absent from BM25) can otherwise fall out of the top n.
    ids = list(dict.fromkeys([vec[0], *kw[:1], *rrf(vec, kw)]))[:n]
    return [CHUNKS[cid] for cid in ids]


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
