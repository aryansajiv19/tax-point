"""POST /api/ask {"question": str, "agent": bool} -> {"answer", "answered", "sources", "steps"}. Vercel Python function."""

import json
import sys
import time
from functools import lru_cache
from http.server import BaseHTTPRequestHandler
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import research  # noqa: E402
from ask import NO_ANSWER, ask, cited_numbers  # noqa: E402

MAX_QUESTION = 400
PER_MINUTE = 6
hits = {}  # ip -> recent request times. ponytail: per-instance only; use Vercel firewall rate rules if abused


@lru_cache(maxsize=256)  # the same question twice must not pay for Claude twice
def answer(question, use_agent):
    if use_agent:
        text, sources, steps = research(question)
        cited = cited_numbers(text)  # the agent reads a lot; show what it cited, or everything if it found no answer
        sources = {n: c for n, c in sources.items() if n in cited or not cited}
    else:
        text, chunks = ask(question)
        sources, steps = dict(enumerate(chunks, 1)), []
    return {
        "answer": text,
        "answered": not text.strip().lower().startswith(NO_ANSWER),
        "sources": [{"n": n, **c} for n, c in sources.items()],
        "steps": steps,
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
            use_agent = body.get("agent") is True
        except (ValueError, AttributeError):
            return self.reply(400, {"error": 'Send JSON like {"question": "..."}.'})
        if not question:
            return self.reply(400, {"error": "Type a question first."})
        if len(question) > MAX_QUESTION:
            return self.reply(400, {"error": f"Keep questions under {MAX_QUESTION} characters."})
        ip = (self.headers.get("x-forwarded-for") or self.client_address[0]).split(",")[0].strip()
        if limited(ip, time.time()):
            return self.reply(429, {"error": "Too many questions in a minute. Wait a moment and try again."})
        try:
            return self.reply(200, answer(question, use_agent))
        except Exception as e:  # no key, Claude down, reply cut off: say so plainly, no traceback
            print(f"ask failed: {type(e).__name__}: {e}", file=sys.stderr)
            msg = (
                str(e)
                if isinstance(e, RuntimeError)
                else "The answer service is unavailable right now. Try again shortly."
            )
            return self.reply(502, {"error": msg})
