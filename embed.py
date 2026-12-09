"""Step 2: embed chunks.json into vectors.npy (all-MiniLM-L6-v2, cosine). Small enough to ship with the web app."""
import json
import os
import sys
import tempfile
from functools import cache
from pathlib import Path

import numpy as np

# Serverless home dirs are read-only; Hugging Face's downloader caches and logs under HF_HOME, so keep it in /tmp.
os.environ.setdefault("HF_HOME", str(Path(tempfile.gettempdir()) / "hf"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # xet keeps its own cache/logs under $HOME; plain HTTP is enough for one model
from fastembed import TextEmbedding  # noqa: E402

HERE = Path(__file__).parent  # so it works from any folder (e.g. launched by an MCP client)
VECTORS = HERE / "vectors.npy"
IDS_FILE = HERE / "vectors.json"  # citation of each row, so a stale file is caught instead of misread


@cache
def model():
    # 384-dim, runs locally via ONNX, no API key. /tmp because serverless file systems are read-only elsewhere.
    return TextEmbedding("sentence-transformers/all-MiniLM-L6-v2",
                         cache_dir=os.environ.get("FASTEMBED_CACHE", str(Path(tempfile.gettempdir()) / "fastembed")))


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
    chunks = json.load(open(HERE / "chunks.json"))
    np.save(VECTORS, embed([f'{c["title"]}: {c["text"]}' for c in chunks]))
    IDS_FILE.write_text(json.dumps([c["citation"] for c in chunks]))
    index.cache_clear()
    print(f"embedded {len(chunks)} chunks")
    q = " ".join(sys.argv[1:]) or "is a company car taxable"
    print(f"\nquery: {q}")
    for cid, d in vector_search(q):
        print(f"  {1 - d:.3f}  {cid}")
