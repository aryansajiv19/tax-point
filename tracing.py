"""Per-request tracing: how long each step took, and what each Claude call cost. No dependencies.

with trace() as spans:
    ask(question)
totals(spans)  # {"secs", "cost_usd", "claude_calls", "input_tokens", "output_tokens"}
"""

import time
from contextlib import contextmanager
from contextvars import ContextVar

# USD per million tokens (input, output). A model missing here fails loudly rather than reporting a wrong cost.
# ponytail: ignores prompt-cache pricing because nothing here uses caching; add the cache_* usage fields if it does.
PRICES = {"claude-sonnet-5-5": (2.00, 10.00)}

_spans: ContextVar[list | None] = ContextVar(
    "spans", default=None
)  # per thread/context, so parallel requests never mix


@contextmanager
def trace():
    spans = []
    token = _spans.set(spans)
    try:
        yield spans
    finally:
        _spans.reset(token)


@contextmanager
def span(name):
    """Time a step. Does nothing extra when no trace is open. Failed steps are recorded too."""
    record, start = {"name": name}, time.perf_counter()
    try:
        yield record
    finally:
        record["secs"] = round(time.perf_counter() - start, 3)
        if (spans := _spans.get()) is not None:
            spans.append(record)


def claude(client, name, **request):
    """client.messages.create, recorded as a span with tokens and cost."""
    with span(name) as record:
        msg = client.messages.create(**request)
        tokens_in, tokens_out = msg.usage.input_tokens, msg.usage.output_tokens
        price_in, price_out = PRICES[request["model"]]
        record["input_tokens"], record["output_tokens"] = tokens_in, tokens_out
        record["cost_usd"] = round((tokens_in * price_in + tokens_out * price_out) / 1e6, 6)
    return msg


def totals(spans):
    calls = [s for s in spans if "cost_usd" in s]
    return {
        "secs": round(sum(s["secs"] for s in spans), 3),
        "cost_usd": round(sum(s["cost_usd"] for s in calls), 6),
        "claude_calls": len(calls),
        "input_tokens": sum(s["input_tokens"] for s in calls),
        "output_tokens": sum(s["output_tokens"] for s in calls),
    }
