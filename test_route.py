"""Offline checks for routing, tracing and eval bookkeeping (no Claude calls). Run: .venv/bin/python test_route.py"""

import io
import json
from contextlib import redirect_stdout
from types import SimpleNamespace as N
from unittest.mock import patch

import agent
import eval_answers
from api.ask import answer, handler
from ask import NO_ANSWER
from tracing import claude, totals, trace


class Fake:
    """Stands in for anthropic.Anthropic: plays back replies, and counts calls."""

    def __init__(self, *replies):
        self.replies, self.calls, self.messages = list(replies), 0, self

    def create(self, **request):
        self.calls += 1
        content = self.replies.pop(0)
        if isinstance(content, str):
            content = [N(type="text", text=content)]
        return N(stop_reason="end_turn", content=content, usage=N(input_tokens=1000, output_tokens=100))


def run(mode, question, *replies):
    fake = Fake(*replies)
    with patch("anthropic.Anthropic", lambda: fake), redirect_stdout(io.StringIO()) as log:
        out = answer(question, mode)
    return out, fake.calls, json.loads(log.getvalue())


SEARCH = [N(type="tool_use", name="get_section", input={"citation": "s.62(2)"}, id="t1")]
CALL_COST = (1000 * 2 + 100 * 10) / 1e6

# supported quick answer: one Claude call, no agent
out, calls, log = run("auto", "q1", "Earnings are salary [1].")
assert out["answered"] and calls == 1 and out["steps"] == [] and not log["escalated"]
assert out["trace"]["cost_usd"] == round(CALL_COST, 6) and out["trace"]["claude_calls"] == 1

# quick refuses (or cites nothing, which the guard turns into a refusal): the agent takes over
for i, first in enumerate([NO_ANSWER, "An uncited claim."]):
    out, calls, log = run("auto", f"q2-{i}", first, SEARCH, "A tip counts [1].", "A tip counts [1].")
    assert out["answered"] and calls == 4 and log["escalated"] and "escalated" in out["steps"][0]
    assert [s["citation"] for s in out["sources"]] == ["ITEPA s.62(2)"]
    assert out["trace"]["cost_usd"] == round(4 * CALL_COST, 6)  # includes the failed quick try
    assert [s["name"] for s in out["trace"]["spans"]][:3] == ["search", "answer", "research round 1"]

# quick mode never escalates; both refusing is still a refusal; an empty question calls nothing
assert run("quick", "q3", NO_ANSWER)[1] == 1
assert not run("auto", "q4", NO_ANSWER, NO_ANSWER)[0]["answered"]
assert agent.route("  ") == (NO_ANSWER, {}, [])

# tracing: failed calls propagate and are still timed; nothing leaks between traces
with trace() as spans:
    try:
        claude(Fake(), "x", model="claude-sonnet-5-5")
        raise SystemExit("error swallowed")
    except IndexError:
        pass
assert [s["name"] for s in spans] == ["x"] and totals(spans)["claude_calls"] == 0
with trace() as spans:
    pass
assert spans == []


# API: mode names, and the original {"agent": true}
def post(body):
    raw, got = json.dumps(body).encode(), {}
    h = handler.__new__(handler)
    h.headers, h.rfile, h.client_address = {"Content-Length": str(len(raw))}, io.BytesIO(raw), ("ip", 0)
    h.reply = lambda status, data: got.update(status=status, data=data)
    with patch("api.ask.answer", lambda q, m: m), patch("api.ask.limited", lambda *a: False):
        h.do_POST()
    return got["status"], got["data"]


assert post({"question": "x"}) == (200, "quick")
assert post({"question": "x", "agent": True}) == (200, "agent")
assert post({"question": "x", "mode": "auto"}) == (200, "auto")
for bad in ("nope", ["auto"], None, 1):
    assert post({"question": "x", "mode": bad})[0] == 400

# eval: auto rows come from quick + agent; a missing agent row stays in the denominator as unknown
row = dict(set="v1", kind="plain", cites_expected=True, secs=1.0, cost_usd=0.1)
rows = [
    {**row, "mode": "quick", "id": "a", "refused": False, "verdict": "correct"},
    {**row, "mode": "quick", "id": "b", "refused": True},
    {**row, "mode": "agent", "id": "b", "refused": False, "verdict": "correct"},
    {**row, "mode": "quick", "id": "c", "refused": True},
]
auto = {r["id"]: r for r in eval_answers.auto_rows(rows)}
assert set(auto) == {"a", "b", "c"} and auto["c"]["pending"] and not auto["a"]["escalated"] and auto["b"]["escalated"]
assert auto["a"]["cost_usd"] == 0.1 and auto["b"]["cost_usd"] == 0.2
assert "auto, dev  (3 answerable" in eval_answers.summary(rows)
kept = eval_answers.merge(rows, [{"mode": "quick", "id": "a", "error": "x"}])
assert len(kept) == 4 and "error" not in kept[0]  # a failed rerun doesn't wipe a good result
with patch("anthropic.Anthropic", lambda: Fake("Yes, section 62(2) and s.7(2)(a) say so.")):
    assert eval_answers.plain("q")[1] == ["ITEPA s.62(2)", "ITEPA s.7(2)"]

print("all routing and tracing checks passed")
