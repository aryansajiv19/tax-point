"""Offline edge-case checks (no Claude calls). Run: .venv/bin/python test_edge.py"""

from types import SimpleNamespace as N
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

import ask
import search
from search import get_section

# search: odd input
assert search.hybrid_search("") == search.hybrid_search("   ") == []
assert search.bm25_search("asdfqwer") == []
for q in ["???", "税金", "<script>", "car " * 5000]:
    assert search.hybrid_search(q)
for bad in ([], [("ITEPA s.999", 0.1)]):  # database empty / out of date
    with patch("search.vector_search", lambda *a, bad=bad, **k: bad):
        try:
            search.hybrid_search("car")
            raise SystemExit("should have failed")
        except RuntimeError as e:
            assert "embed.py" in str(e)

# rerank: same shape and deterministic; off-switch still gives the old hybrid order
a, b = search.hybrid_search("company car"), search.hybrid_search("company car")
assert [c["citation"] for c in a] == [c["citation"] for c in b] and len(a) == 5
assert len(search.hybrid_search("company car", rerank=False)) == 5
assert "ITEPA s.336(1)" in [c["citation"] for c in search.hybrid_search("wholly, exclusively and necessarily")]

# exact lookup
for c in ["s.62(2)", "Section 62(2)", "s.62 (2)", "s.62(2)(a)", "ITEPA 2003 s.62(2)", "section 62(2) of ITEPA 2003"]:
    assert [x["citation"] for x in get_section(c)] == ["ITEPA s.62(2)"], c
assert len(get_section("62")) == 4 and not any("s.62" in x["citation"] for x in get_section("s.6"))
assert get_section("") == get_section("x" * 9999) == get_section("s.9999") == []


# citations
def reply(text, stop="end_turn"):
    return N(stop_reason=stop, content=[N(type="thinking"), N(type="text", text=text)])


assert ask.text_of(reply("a [1, 2] [3-5]")) == "a [1][2] [3][4][5]"
assert ask.check("a [1]", [1]) == "a [1]"
for bad in ["a [9]", "no citation", ""]:
    assert ask.check(bad, [1]) == ask.NO_ANSWER
try:
    ask.text_of(reply("half an ans", "max_tokens"))
    raise SystemExit("cut-off reply accepted")
except RuntimeError:
    pass

# app
C = [dict(citation="ITEPA s.1(1)", title="T", text="x", url="https://e", date="d")]


def app(q, fake, agent=False):
    calls = []

    def f(*a):
        calls.append(1)
        return fake()

    with patch("agent.research" if agent else "ask.ask", f):
        at = AppTest.from_file("app.py", default_timeout=30).run()
        at.toggle[0].set_value(agent).run()
        at.text_input[0].set_value(q).run()
        at.run()
    assert not at.exception
    return len(calls), " ".join(m.value for m in at.markdown[2:]), " ".join(e.value for e in at.error)


def boom():
    raise RuntimeError("401")


assert app("one", lambda: ("a [1]", C))[0] == 1  # page refresh does not call Claude twice
assert app("   ", lambda: ("a [1]", C))[0] == 0
assert "401" in app("two", boom)[2]
assert "<img" not in app("three", lambda: ("<img src=x> [1]", C))[1]
out = app("four", lambda: ("Insufficient evidence.", C))[1]
assert "No answer found" in out and "Sections checked" in out
D = {1: C[0], 7: {**C[0], "citation": "ITEPA s.7(7)"}}
n, out, _ = app("five", lambda: ("a [7]", D, ["search_itepa(x)"]), agent=True)
assert n == 1 and "s.7(7)" in out and 'id="src-7"' in out and "s.1(1)" not in out  # only cited sources, same numbers
assert "Sections checked" in app("six", lambda: (ask.NO_ANSWER, D, []), agent=True)[1]
assert "401" in app("seven", boom, agent=True)[2]
assert app("five", lambda: ("plain [1]", C))[0] == 1  # switching mode does not reuse the other mode's answer
print("all edge checks passed")
