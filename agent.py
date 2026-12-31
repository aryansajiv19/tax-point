"""Research agent: search in the law's own words, follow references, answer, then check every citation.
Run: .venv/bin/python agent.py "can I deduct travel from home to my permanent workplace" """

import sys

import anthropic

from ask import MODEL, NO_ANSWER, ask, check, cited_numbers, format_sources, text_of
from search import get_section
from search import hybrid_search as search_itepa
from tracing import claude, span

MAX_ROUNDS = 5  # caps cost and time

TOOLS = [
    {
        "name": "search_itepa",
        "description": "Search ITEPA 2003. Returns the 5 best-matching subsections.",
        "input_schema": {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]},
    },
    {
        "name": "get_section",
        "description": 'Get exact text: "s.62" (whole section) or "s.62(2)" (one subsection).',
        "input_schema": {"type": "object", "properties": {"citation": {"type": "string"}}, "required": ["citation"]},
    },
]
RUN = {"search_itepa": lambda a: search_itepa(a["question"]), "get_section": lambda a: get_section(a["citation"])}

RESEARCH = f"""You are a UK tax research assistant with tools over part of ITEPA 2003.
- Search with the user's words, then with words the Act itself is likely to use.
- If a source refers to another subsection, section or defined term that matters, fetch it.
- Answer ONLY from tool results, never from memory. Cite every claim with its source number, e.g. [1] or [2][3].
- If the sources do not answer the question, reply exactly: {NO_ANSWER}
- Be concise. Output only the answer, not your research notes."""

REVIEW = f"""You check a draft tax answer against its sources. For each sentence, check that the cited source numbers
really support it, including conditions and exceptions. Delete or correct anything unsupported or uncited.
Never add facts from outside the sources, and keep the same source numbers.
If nothing that answers the question survives, reply exactly: {NO_ANSWER}
Output only the final answer, with no comments about your review."""


def research(question):
    """Return (answer, {number: chunk} for every source read, list of steps taken)."""
    if not question.strip():
        return NO_ANSWER, {}, []
    client = anthropic.Anthropic()
    sources, steps = {}, []  # sources: citation -> chunk, in the order found, so numbers never change
    messages = [{"role": "user", "content": question}]
    for round_no in range(MAX_ROUNDS + 1):
        last = round_no == MAX_ROUNDS
        msg = claude(
            client,
            f"research round {round_no + 1}",
            model=MODEL,
            max_tokens=4096,
            system=RESEARCH,
            tools=TOOLS,
            messages=messages,
            tool_choice={"type": "none" if last else "auto"},
        )
        calls = [b for b in msg.content if b.type == "tool_use"]
        if not calls:
            break
        messages.append({"role": "assistant", "content": msg.content})
        results = []
        for call in calls:
            with span(call.name):
                found = RUN[call.name](call.input)
            steps.append(f"{call.name}({next(iter(call.input.values()), '')})")
            for c in found:
                sources.setdefault(c["citation"], c)
            order = list(sources)
            text = "\n\n".join(
                f"[{order.index(c['citation']) + 1}] {c['citation']} ({c['title']})\n{c['text']}" for c in found
            )
            results.append({"type": "tool_result", "tool_use_id": call.id, "content": text or "Not in the index."})
        messages.append({"role": "user", "content": results})
    draft, numbered = text_of(msg), dict(enumerate(sources.values(), 1))
    if not numbered or draft.lower().startswith(NO_ANSWER):
        return NO_ANSWER, numbered, steps

    review = claude(
        client,
        "review",
        model=MODEL,
        max_tokens=4096,
        system=REVIEW,
        messages=[
            {
                "role": "user",
                "content": f"Sources:\n\n{format_sources(numbered.values())}\n\nQuestion: {question}\n\nDraft:\n{draft}",
            }
        ],
    )
    answer = text_of(review)
    steps.append("review: " + ("no changes" if answer == draft else "edited the draft"))
    return check(answer, numbered), numbered, steps


def route(question):
    """Quick answer first; the research agent only if that refuses. Same return shape as research().
    The citation guard makes a refusal a reliable signal, so no extra "is this hard?" model call is needed."""
    answer, chunks = ask(question)
    if chunks and answer.strip().lower().startswith(NO_ANSWER):
        answer, sources, steps = research(question)
        return answer, sources, ["quick answer: no support found, escalated to the agent", *steps]
    return answer, dict(enumerate(chunks, 1)), []


if __name__ == "__main__":
    answer, sources, steps = research(
        " ".join(sys.argv[1:]) or "can I deduct travel from home to my permanent workplace"
    )
    print("Steps:", *steps, sep="\n  - ")
    print(f"\n{answer}\n\nSources:")
    for n in sorted(cited_numbers(answer)):
        print(f"  [{n}] {sources[n]['citation']}  {sources[n]['url']}")
