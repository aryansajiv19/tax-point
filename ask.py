"""Step 4: ask(question) -> answer grounded ONLY in retrieved ITEPA chunks, with [n] citations. CLI included."""
import sys

import anthropic

from search import hybrid_search

MODEL = "claude-sonnet-5-5"
SYSTEM = """You are a UK tax research assistant. Answer ONLY from the numbered sources provided.
Rules:
- Cite every claim with the source number in square brackets, e.g. [1] or [2][3].
- Do not use outside knowledge, even if you know the answer.
- If the sources do not contain enough to answer, reply exactly: insufficient evidence
- Be concise."""


def format_sources(chunks):
    return "\n\n".join(f'[{i}] {c["citation"]} ({c["title"]}), in force {c["date"]}\n{c["text"]}'
                       for i, c in enumerate(chunks, 1))


def ask(question, k=5):
    chunks = hybrid_search(question, n=k)
    msg = anthropic.Anthropic().messages.create(
        model=MODEL, max_tokens=1024, system=SYSTEM,
        messages=[{"role": "user", "content": f"Sources:\n\n{format_sources(chunks)}\n\nQuestion: {question}"}])
    return "".join(b.text for b in msg.content if b.type == "text"), chunks  # skip thinking blocks


if __name__ == "__main__":
    questions = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else []
    while True:
        q = questions.pop() if questions else input("\nquestion (blank to quit)> ").strip()
        if not q:
            break
        answer, chunks = ask(q)
        print(f"\n{answer}\n\nSources:")
        for i, c in enumerate(chunks, 1):
            print(f"  [{i}] {c['citation']}  {c['url']}")
        if len(sys.argv) > 1:
            break
