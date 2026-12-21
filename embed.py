"""Step 2: embed chunks.json into vectors.npy (all-MiniLM-L6-v2, cosine). Small enough to ship with the web app."""

import json
import os
import sys
import tempfile
from functools import cache
from pathlib import Path

import numpy as np

# On Vercel the home dir is read-only and /tmp is private to the instance, so caches go there. Elsewhere /tmp can be
# shared with other users (who could plant a model file), so keep the normal per-user caches.
TMP_CACHE = Path(tempfile.gettempdir()) if os.environ.get("VERCEL") else None
if TMP_CACHE:
    os.environ.setdefault("HF_HOME", str(TMP_CACHE / "hf"))
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # xet keeps its own cache/logs under $HOME
from fastembed import TextEmbedding  # noqa: E402
from fastembed.rerank.cross_encoder import TextCrossEncoder  # noqa: E402

HERE = Path(__file__).parent  # so it works from any folder (e.g. launched by an MCP client)
VECTORS = HERE / "vectors.npy"
IDS_FILE = HERE / "vectors.json"  # citation of each row, so a stale file is caught instead of misread


@cache
def model():
    # 384-dim, runs locally via ONNX, no API key.
    return TextEmbedding(
        "sentence-transformers/all-MiniLM-L6-v2", cache_dir=str((TMP_CACHE or Path.home() / ".cache") / "fastembed")
    )


@cache
def reranker():
    # Cross-encoder: reads query and passage together, so it scores relevance more sharply than either retriever.
    # ~90 MB ONNX, downloaded on first use like the embedder.
    return TextCrossEncoder(
        "Xenova/ms-marco-MiniLM-L-6-v2", cache_dir=str((TMP_CACHE or Path.home() / ".cache") / "fastembed")
    )


def rerank_scores(query, texts):
    return list(reranker().rerank(query, texts))


def embed(texts):
    v = np.array(list(model().embed(texts)), dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


@cache
def index():
    if not VECTORS.exists() or not IDS_FILE.exists():
        return [], np.zeros((0, 384), dtype=np.float32)
    return json.loads(IDS_FILE.read_text()), np.load(VECTORS)


def vector_search(query, k=5):
    """Return [(chunk_id, distance)] best-first. distance = 1 - cosine similarity."""
    ids, vecs = index()
    if not ids:
        return []
    sims = vecs @ embed([query])[0]
    best = np.argsort(-sims)[:k]
    return [(ids[i], float(1 - sims[i])) for i in best]


if __name__ == "__main__":
    chunks = json.loads((HERE / "chunks.json").read_text())
    np.save(VECTORS, embed([f"{c['title']}: {c['text']}" for c in chunks]))
    IDS_FILE.write_text(json.dumps([c["citation"] for c in chunks]))
    index.cache_clear()
    print(f"embedded {len(chunks)} chunks")
    q = " ".join(sys.argv[1:]) or "is a company car taxable"
    print(f"\nquery: {q}")
    for cid, d in vector_search(q):
        print(f"  {1 - d:.3f}  {cid}")
