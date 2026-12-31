"""Step 4: ask(question) -> answer grounded ONLY in retrieved ITEPA chunks, with [n] citations. CLI included."""

import re
import sys

import anthropic

from search import hybrid_search
from tracing import claude, span

MODEL = "claude-sonnet-5-5"
NO_ANSWER = "insufficient evidence"
SYSTEM = """You are a UK tax research assistant. Answer ONLY from the numbered sources provided.
Rules:
- Cite every claim with the source number in square brackets, e.g. [1] or [2][3].
- Do not use outside knowledge, even if you know the answer.
- If the sources do not contain enough to answer, reply exactly: insufficient evidence
- Be concise."""


def format_sources(chunks):
    return "\n\n".join(
        f"[{i}] {c['citation']} ({c['title']}), in force {c['date']}\n{c['text']}" for i, c in enumerate(chunks, 1)
    )


def text_of(msg):
    """Text of a reply, without thinking blocks, with [1, 2] and [1-3] written as [1][2] and [1][2][3]."""
    if msg.stop_reason == "max_tokens":
        raise RuntimeError("Claude's reply was cut off. Try a narrower question.")

    def expand(m):
        out = []
        for part in m[1].split(","):
            a, _, b = part.replace("–", "-").partition("-")
            out += range(int(a), int(b or a) + 1)
        return "".join(f"[{n}]" for n in out)

    text = "".join(b.text for b in msg.content if b.type == "text").strip()
    return re.sub(r"\[(\d{1,3}(?:\s*[,–-]\s*\d{1,3})+)\]", expand, text)


def cited_numbers(answer):
    return {int(n) for n in re.findall(r"\[(\d+)\]", answer)}


def check(answer, numbers):
    """Refuse any answer with no citations, or citing a source number that doesn't exist."""
    cited = cited_numbers(answer)
    return answer if answer.lower().startswith(NO_ANSWER) or (cited and cited <= set(numbers)) else NO_ANSWER


def ask(question, k=5):
    with span("search"):
        chunks = hybrid_search(question, n=k)
    if not chunks:
        return NO_ANSWER, []
    msg = claude(
        anthropic.Anthropic(),
        "answer",
        model=MODEL,
        max_tokens=4096,
        system=SYSTEM,
        messages=[{"role": "user", "content": f"Sources:\n\n{format_sources(chunks)}\n\nQuestion: {question}"}],
    )
    return check(text_of(msg), range(1, len(chunks) + 1)), chunks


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
