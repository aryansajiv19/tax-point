"""Answer eval (calls Claude, costs money): runs every question in evals/questions.json through the quick answer and the
research agent, then scores refusals, citations, and correctness against a reference answer with a separate Claude grader.
Run: .venv/bin/python eval_answers.py   (writes evals/results.json)"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor

import anthropic

from agent import research
from ask import MODEL, NO_ANSWER, ask, cited_numbers, text_of
from embed import HERE

QUESTIONS = json.loads((HERE / "evals" / "questions.json").read_text())
OUT = HERE / "evals" / "results.json"

GRADER = """You grade answers to UK employment-tax questions against a reference answer taken from the statute.
Verdicts:
- correct: reaches the same conclusion as the reference and states its key condition(s); extra accurate detail is fine.
- partial: right direction, but misses a key condition or point from the reference, or hedges so much the conclusion is unclear.
- incorrect: contradicts the reference, reaches the wrong conclusion, or answers a different question.
Judge only against the reference. Reply with JSON only: {"verdict": "correct|partial|incorrect", "why": "<one sentence>"}"""


def grade(client, item, answer):
    msg = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=GRADER,
        messages=[
            {
                "role": "user",
                "content": f"Question: {item['q']}\n\nReference answer: {item['facts']}\n\nAnswer to grade:\n{answer}",
            }
        ],
    )
    raw = text_of(msg)
    try:
        return json.loads(raw[raw.index("{") : raw.rindex("}") + 1])
    except ValueError:
        return {"verdict": "ungraded", "why": raw[:200]}


def run_one(item, mode, client):
    if mode == "quick":
        answer, chunks = ask(item["q"])
        sources = dict(enumerate(chunks, 1))
    else:
        answer, sources, _ = research(item["q"])
    refused = answer.strip().lower().startswith(NO_ANSWER)
    cited = [sources[n]["citation"] for n in sorted(cited_numbers(answer)) if n in sources]
    row = {
        "id": item["id"],
        "set": item["set"],
        "kind": item["kind"],
        "mode": mode,
        "refused": refused,
        "cited": cited,
        "cites_expected": bool(set(cited) & set(item["cite"])),
        "answer": answer,
    }
    if item["kind"] != "refuse" and not refused:
        row.update(grade(client, item, answer))
    return row


def safe(item, mode, client):
    try:
        return run_one(item, mode, client)
    except Exception as e:  # one failed call shouldn't sink the run; it's reported as an error row
        return {
            "id": item["id"],
            "set": item["set"],
            "kind": item["kind"],
            "mode": mode,
            "error": f"{type(e).__name__}: {e}",
        }


def summary(rows):
    lines = []
    for mode in ("quick", "agent"):
        rs = [r for r in rows if r["mode"] == mode and "error" not in r]
        ans = [r for r in rs if r["kind"] != "refuse"]
        out = [r for r in rs if r["kind"] == "refuse"]
        graded = [r for r in ans if not r["refused"]]
        v = {k: sum(r.get("verdict") == k for r in graded) for k in ("correct", "partial", "incorrect")}
        n = len(ans)
        lines += [
            f"\n{mode}  ({n} answerable, {len(out)} out of scope, {sum('error' in r for r in rows if r['mode'] == mode)} errors)",
            f"  correct              {v['correct']:>3}/{n}  {v['correct'] / n:6.1%}",
            f"  partial              {v['partial']:>3}/{n}  {v['partial'] / n:6.1%}",
            f"  incorrect            {v['incorrect']:>3}/{n}  {v['incorrect'] / n:6.1%}",
            f"  refused (wrongly)    {n - len(graded):>3}/{n}  {(n - len(graded)) / n:6.1%}",
            f"  cites expected subs  {sum(r['cites_expected'] for r in ans):>3}/{n}  {sum(r['cites_expected'] for r in ans) / n:6.1%}",
            f"  out-of-scope refused {sum(r['refused'] for r in out):>3}/{len(out)}",
        ]
        for name, sets in (("dev (v1+v2)", ("v1", "v2")), ("held-out (v3)", ("v3",))):
            part = [r for r in ans if r["set"] in sets]
            ok = sum(r.get("verdict") == "correct" for r in part)
            lines.append(f"  correct, {name:13} {ok:>3}/{len(part)}")
    return "\n".join(lines)


if __name__ == "__main__":
    client = anthropic.Anthropic()
    jobs = [(item, mode) for mode in ("quick", "agent") for item in QUESTIONS]
    with ThreadPoolExecutor(6) as pool:
        rows = list(pool.map(lambda j: safe(*j, client), jobs))
    OUT.write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n")
    print(summary(rows))
    for r in rows:
        if r.get("verdict") == "incorrect" or "error" in r:
            print(f"\n{r['mode']} {r['id']}: {r.get('error') or r.get('why')}")
    if any("error" in r for r in rows):
        sys.exit(1)
