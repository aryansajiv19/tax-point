"""Step 2: embed chunks.json into a persistent Chroma collection (cosine distance)."""
import json
import sys
from pathlib import Path

import chromadb

HERE = Path(__file__).parent  # so it works from any folder (e.g. launched by an MCP client)
client = chromadb.PersistentClient(path=str(HERE / "chroma"))


def collection():
    # Chroma's default embedder: all-MiniLM-L6-v2 (384-dim, runs locally via ONNX, no API key).
    return client.get_or_create_collection("itepa", metadata={"hnsw:space": "cosine"})


def vector_search(query, k=5):
    """Return [(chunk_id, distance)] best-first. distance = 1 - cosine similarity."""
    r = collection().query(query_texts=[query], n_results=k)
    return list(zip(r["ids"][0], r["distances"][0]))


if __name__ == "__main__":
    chunks = json.load(open(HERE / "chunks.json"))
    if "itepa" in [c.name for c in client.list_collections()]:
        client.delete_collection("itepa")  # rebuild from scratch so it always matches chunks.json
    col = collection()
    col.add(ids=[c["citation"] for c in chunks],
            documents=[f'{c["title"]}: {c["text"]}' for c in chunks],
            metadatas=[{k: c[k] for k in ("title", "url", "date")} for c in chunks])
    print(f"embedded {col.count()} chunks")
    q = " ".join(sys.argv[1:]) or "is a company car taxable"
    print(f"\nquery: {q}")
    for cid, d in vector_search(q):
        print(f"  {1 - d:.3f}  {cid}")
