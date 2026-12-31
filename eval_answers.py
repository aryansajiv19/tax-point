"""Answer eval (calls Claude, costs money): runs questions from evals/questions.json through each mode, then scores
refusals, citations, and correctness against a reference answer with a separate Claude grader.

Modes: quick, agent, and plain (the same model with no retrieval: the baseline that shows what the RAG part adds).
Auto routing (quick, then the agent if quick refuses) is worked out from the quick and agent rows, so it costs nothing.

    eval_answers.py                              every question, every mode
    eval_answers.py plain agent --set v3         some modes, one set
    eval_answers.py plain --limit 5              a cheap trial
    eval_answers.py --summary                    print the saved results, no Claude calls

New rows replace the saved row for the same mode and question in evals/results.json; the rest are kept."""

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import anthropic

from agent import research
from ask import MODEL, NO_ANSWER, ask, cited_numbers, text_of
from embed import HERE
from tracing import claude, totals, trace

VERDICTS = ("correct", "partial", "incorrect")
QUESTIONS = json.loads((HERE / "evals" / "questions.json").read_text())
OUT = HERE / "evals" / "results.json"

GRADER = """You grade answers to UK employment-tax questions against a reference answer taken from the statute.
Verdicts:
- correct: reaches the same conclusion as the reference and states its key condition(s); extra accurate detail is fine.
- partial: right direction, but misses a key condition or point from the reference, or hedges so much the conclusion is unclear.
- incorrect: contradicts the reference, reaches the wrong conclusion, or answers a different question.
Judge only against the reference. Reply with JSON only: {"verdict": "correct|partial|incorrect", "why": "<one sentence>"}"""

MODES = ("quick", "agent", "plain")
PLAIN = f"""You are a UK tax research assistant. Answer the question from what you know of ITEPA 2003.
- Cite the subsection behind each claim, written like s.62(2).
- If you do not know the answer, reply exactly: {NO_ANSWER}
- Be concise."""


def plain(question):
    """No retrieval. Returns (answer, subsections it named from memory)."""
    msg = claude(
        anthropic.Anthropic(),
        "plain",
        model=MODEL,
        max_tokens=4096,
        system=PLAIN,
        messages=[{"role": "user", "content": question}],
    )
    answer = text_of(msg)
    found = re.findall(r"\b(?:s|ss|section|sections)\.?\s*(\d+[A-Z]*)\s*(\(\w+\))", answer, re.I)
    return answer, sorted({f"ITEPA s.{num.upper()}{sub.upper()}" for num, sub in found})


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
    sources, cited = {}, []
    with trace() as spans:  # covers the answer only, not the grading below
        if mode == "plain":
            answer, cited = plain(item["q"])
        elif mode == "quick":
            answer, chunks = ask(item["q"])
            sources = dict(enumerate(chunks, 1))
        else:
            answer, sources, _ = research(item["q"])
    refused = answer.strip().lower().startswith(NO_ANSWER)
    if mode != "plain":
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
        **totals(spans),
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


def auto_rows(rows):
    """What auto routing gives: the quick row, or the agent's row (plus the cost of the failed quick try) if it refused.
    If that agent row is missing the result is unknown. It stays in, marked pending: dropping it would remove exactly the
    questions quick mode failed, and flatter the score."""
    by = {(r["mode"], r["id"]): r for r in rows if "error" not in r}
    out = []
    for (mode, qid), quick in by.items():
        if mode != "quick":
            continue
        final = by.get(("agent", qid)) if quick["refused"] else quick
        if final is None:
            out.append({**quick, "mode": "auto", "escalated": True, "pending": True, "refused": False})
            out[-1].pop("cost_usd", None)
            continue
        row = {**final, "mode": "auto", "escalated": quick["refused"]}
        if quick["refused"]:
            for k in ("secs", "cost_usd"):
                row.pop(k, None)
                if k in quick and k in final:
                    row[k] = quick[k] + final[k]
        out.append(row)
    return out


def summary(rows):
    lines = []
    rows = [*rows, *auto_rows(rows)]
    for mode in ("plain", "quick", "auto", "agent"):
        done = [r for r in rows if r["mode"] == mode and "error" not in r]
        for name, sets in (("dev", ("v1", "v2")), ("held-out", ("v3",))):
            rs = [r for r in done if r["set"] in sets]
            ans = [r for r in rs if r["kind"] != "refuse"]
            out = [r for r in rs if r["kind"] == "refuse"]
            n = len(ans)
            if not n:
                continue
            counts = {k: sum(not r["refused"] and r.get("verdict") == k for r in ans) for k in VERDICTS}
            counts["refused (wrongly)"] = sum(r["refused"] for r in ans)
            counts["cites expected subs"] = sum(r["cites_expected"] for r in ans)
            if mode == "auto":
                counts["sent to the agent"] = sum(r["escalated"] for r in ans)
                counts["unknown (agent not run)"] = sum(r.get("pending", False) for r in ans)
            lines.append(f"\n{mode}, {name}  ({n} answerable, {len(out)} out of scope)")
            lines += [f"  {k:23} {v:>3}/{n}  {v / n:6.1%}" for k, v in counts.items()]
            if mode != "plain":  # with no index, knowing the answer to a VAT question isn't a mistake
                lines.append(f"  {'out-of-scope refused':23} {sum(r['refused'] for r in out):>3}/{len(out)}")
            timed = [r for r in rs if "cost_usd" in r]
            if timed:
                secs = sorted(r["secs"] for r in timed)
                cost = sum(r["cost_usd"] for r in timed) / len(timed)
                p50, p95 = secs[len(secs) // 2], secs[min(len(secs) - 1, int(len(secs) * 0.95))]
                lines.append(
                    f"  per question            ${cost:.4f}, p50 {p50:.1f}s, p95 {p95:.1f}s  ({len(timed)} timed)"
                )
    return "\n".join(lines)


def merge(old, new):
    """New rows win, except that a failed call never replaces a good saved row."""
    by = {(r["mode"], r["id"]): r for r in old}
    for r in new:
        if "error" not in r:
            by[r["mode"], r["id"]] = r
    return list(by.values())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Answer eval. Calls Claude and costs money, except with --summary.")
    p.add_argument("modes", nargs="*", help=f"any of: {', '.join(MODES)} (default: all)")
    p.add_argument("--set", choices=sorted({x["set"] for x in QUESTIONS}), help="only this question set")
    p.add_argument("--limit", type=int, help="only the first N questions")
    p.add_argument("--summary", action="store_true", help="print saved results and exit")
    args = p.parse_args()
    if bad := set(args.modes) - set(MODES):
        p.error(f"unknown mode: {', '.join(sorted(bad))}")
    saved = json.loads(OUT.read_text()) if OUT.exists() else []
    if args.summary:
        print(summary(saved))
        sys.exit()
    items = [x for x in QUESTIONS if args.set in (None, x["set"])][: args.limit]
    client = anthropic.Anthropic()
    jobs = [(item, mode) for mode in args.modes or MODES for item in items]
    with ThreadPoolExecutor(6) as pool:
        rows = list(pool.map(lambda j: safe(*j, client), jobs))
    merged = merge(saved, rows)
    OUT.write_text(json.dumps(merged, indent=1, ensure_ascii=False) + "\n")
    print(summary(merged))
    for r in rows:
        if r.get("verdict") == "incorrect" or "error" in r:
            print(f"\n{r['mode']} {r['id']}: {r.get('error') or r.get('why')}")
    if any("error" in r for r in rows):
        sys.exit(1)
