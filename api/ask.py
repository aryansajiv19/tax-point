"""POST /api/ask {"question": str, "mode": "auto"|"quick"|"agent"} -> {"answer", "answered", "sources", "steps", "trace"}. Vercel Python function."""

import json
import sys
import time
from functools import lru_cache
from http.server import BaseHTTPRequestHandler
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import research, route  # noqa: E402
from ask import NO_ANSWER, ask, cited_numbers  # noqa: E402
from tracing import totals, trace  # noqa: E402

MAX_QUESTION = 400
PER_MINUTE = 6
MODES = ("auto", "quick", "agent")
hits = {}  # ip -> recent request times. ponytail: per-instance only; use Vercel firewall rate rules if abused


@lru_cache(maxsize=256)  # the same question twice must not pay for Claude twice
def answer(question, mode):
    with trace() as spans:
        if mode == "quick":
            text, chunks = ask(question)
            sources, steps = dict(enumerate(chunks, 1)), []
        else:
            text, sources, steps = (research if mode == "agent" else route)(question)
    if steps:  # the agent ran
        cited = cited_numbers(text)  # the agent reads a lot; show what it cited, or everything if it found no answer
        sources = {n: c for n, c in sources.items() if n in cited or not cited}
    trace_out = {**totals(spans), "spans": spans}
    print(json.dumps({"event": "ask", "mode": mode, "escalated": mode == "auto" and bool(steps), **trace_out}))
    return {
        "answer": text,
        "answered": not text.strip().lower().startswith(NO_ANSWER),
        "sources": [{"n": n, **c} for n, c in sources.items()],
        "steps": steps,
        "trace": trace_out,
    }


def limited(ip, now):
    recent = [t for t in hits.get(ip, []) if now - t < 60]
    hits[ip] = recent + [now]
    return len(recent) >= PER_MINUTE


class handler(BaseHTTPRequestHandler):
    def reply(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        try:
            size = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(min(size, 10_000)) or b"{}")
            question = " ".join(str(body.get("question", "")).split())
            # "agent": true is the original API, still accepted
            mode = body.get("mode", "agent" if body.get("agent") is True else "quick")
        except (ValueError, AttributeError):
            return self.reply(400, {"error": 'Send JSON like {"question": "..."}.'})
        if not question:
            return self.reply(400, {"error": "Type a question first."})
        if mode not in MODES:
            return self.reply(400, {"error": f"mode must be one of: {', '.join(MODES)}."})
        if len(question) > MAX_QUESTION:
            return self.reply(400, {"error": f"Keep questions under {MAX_QUESTION} characters."})
        ip = (self.headers.get("x-forwarded-for") or self.client_address[0]).split(",")[0].strip()
        if limited(ip, time.time()):
            return self.reply(429, {"error": "Too many questions in a minute. Wait a moment and try again."})
        try:
            return self.reply(200, answer(question, mode))
        except Exception as e:  # no key, Claude down, reply cut off: say so plainly, no traceback
            print(f"ask failed: {type(e).__name__}: {e}", file=sys.stderr)
            msg = (
                str(e)
                if isinstance(e, RuntimeError)
                else "The answer service is unavailable right now. Try again shortly."
            )
            return self.reply(502, {"error": msg})
