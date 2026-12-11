"""Streamlit UI over ask(). Run: .venv/bin/streamlit run app.py"""

import html
import re

import streamlit as st

from agent import research
from ask import NO_ANSWER, ask, cited_numbers


@st.cache_data(ttl=3600, show_spinner=False)  # refreshing the page must not pay for the same answer again
def get_answer(question, use_agent):
    """Return (answer, {number: chunk} to show, steps taken)."""
    if not use_agent:
        answer, chunks = ask(question)
        return answer, dict(enumerate(chunks, 1)), []
    answer, sources, steps = research(question)
    cited = cited_numbers(answer)  # the agent reads a lot; show what it cited, or everything if it found no answer
    return answer, {n: c for n, c in sources.items() if n in cited or not cited}, steps


st.set_page_config(page_title="Tax Point", page_icon="§", layout="centered")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Libre+Franklin:wght@400;500;600&family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&display=swap');
:root { --ink:#16213A; --green:#00703C; --rule:#DDE2E8; --muted:#5C6675; --paper:#FBFCFD; }
.stApp { background: var(--paper); }
.stApp, .stApp p, .stApp input, .stApp button { font-family: 'Libre Franklin', sans-serif; color: var(--ink); }
.block-container { max-width: 760px; padding-top: 4rem; }

.stApp h1.tp-title { font-family: 'Source Serif 4', serif !important; font-weight: 600; font-size: 2.6rem;
            letter-spacing: -0.01em; margin: 0; padding: 0; line-height: 1.1; color: var(--ink) !important; }
.stApp .tp-mark { color: var(--green); margin-right: .35rem; }
.stApp p.tp-sub { color: var(--muted); font-size: 1rem; margin: .5rem 0 1.75rem; }

.stTextInput input { font-size: 1.05rem; padding: .8rem 1rem; border-radius: 6px; background: #fff; }
.stTextInput input:focus { border-color: var(--green) !important; box-shadow: 0 0 0 2px rgba(0,112,60,.18); }
.stButton button { border-radius: 999px; border: 1px solid var(--rule); background: #fff; font-size: .85rem;
                   padding: .25rem .9rem; color: var(--ink); }
.stButton button:hover { border-color: var(--green); color: var(--green); }
.stButton button:focus-visible { outline: 2px solid var(--green); outline-offset: 2px; }

.tp-answer { font-family: 'Source Serif 4', serif; font-size: 1.12rem; line-height: 1.7; margin-top: 2rem; }
.tp-answer p, .tp-answer li { font-family: inherit; }
.stApp a.tp-cite { color:#fff !important; } .tp-cite { display:inline-block; min-width:1.25em; padding:0 .3em; margin-left:.12em; border-radius:3px;
           background: var(--green); color:#fff; font: 600 .68rem/1.5 'Libre Franklin', sans-serif;
           text-align:center; vertical-align: .35em; text-decoration:none; }
.stApp .tp-none { margin-top: 2rem; border-left: 3px solid var(--muted); padding: .2rem 0 .2rem 1rem; color: var(--muted); }
.tp-none b { color: var(--ink); }

.tp-sources { margin-top: 2.5rem; border-top: 1px solid var(--rule); padding-top: 1.25rem; }
.tp-sources h3 { font-family:'Libre Franklin',sans-serif; font-size: .95rem; font-weight: 600; margin: 0 0 1rem; }
.tp-src { display: grid; grid-template-columns: 7.5rem 1fr; gap: 1.25rem; padding: .9rem 0;
          border-bottom: 1px solid var(--rule); }
.tp-margin { font-family:'Source Serif 4',serif; font-weight:600; color: var(--green); font-size: 1rem; }
.tp-margin small { display:block; color: var(--muted); font: 400 .75rem 'Libre Franklin',sans-serif; margin-top:.2rem; }
.tp-src-title { font-weight: 600; font-size: .9rem; margin-bottom: .25rem; }
.tp-src-text { font-family:'Source Serif 4',serif; font-size: .95rem; line-height: 1.6; }
.tp-src a { font-size: .8rem; color: var(--green); }
@media (max-width: 600px) { .tp-src { grid-template-columns: 1fr; gap: .4rem; } .stApp h1.tp-title { font-size: 2rem; } }
#MainMenu, footer, header [data-testid="stToolbar"] { visibility: hidden; }
</style>
""",
    unsafe_allow_html=True,
)

EXAMPLES = ["Is a company car taxable?", "Is commuting deductible?", "What counts as earnings?"]

st.markdown(
    '<h1 class="tp-title"><span class="tp-mark">§</span>Tax Point</h1>'
    '<p class="tp-sub">Answers drawn only from the Income Tax (Earnings and Pensions) Act 2003, '
    "cited to the subsection.</p>",
    unsafe_allow_html=True,
)

if "q" not in st.session_state:
    st.session_state.q = ""
q = st.text_input(
    "Question", key="q", placeholder="Ask about employment income, benefits or expenses", label_visibility="collapsed"
)
cols = st.columns([1, 1, 1, 0.4])
for col, ex in zip(cols, EXAMPLES, strict=False):
    # on_click runs before the rerun, so it can set the input's value (direct assignment after the widget errors)
    col.button(ex, use_container_width=True, on_click=lambda ex=ex: st.session_state.update(q=ex))

use_agent = st.toggle(
    "Research agent",
    help="Searches several times in the Act's own words, looks up related sections and checks its citations. Slower.",
)


def render_answer(text):
    # Escape model output before allowing HTML, then turn [n] into citation markers.
    safe = html.escape(text, quote=False)
    return re.sub(r"\[(\d+)\]", r'<a class="tp-cite" href="#src-\1">\1</a>', safe)


q = q.strip()
if q:
    with st.spinner("Researching, this can take a minute" if use_agent else "Searching the Act"):
        try:
            answer, sources, steps = get_answer(q, use_agent)
        except Exception as e:  # sign-in expired, no network, database not built: say so, don't show a traceback
            st.error(f"Could not get an answer. {type(e).__name__}: {e}")
            st.stop()
    answered = not answer.strip().lower().startswith(NO_ANSWER)
    if not answered:
        rest = html.escape(answer.strip()[len(NO_ANSWER) :].strip(" .\n"), quote=False)
        st.markdown(
            f'<div class="tp-none"><b>No answer found.</b> None of the sections checked '
            f"cover this question. Try naming the provision or using the Act's wording."
            f"{'<br><br>' + rest if rest else ''}</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(f'<div class="tp-answer">\n\n{render_answer(answer)}\n\n</div>', unsafe_allow_html=True)

    if steps:
        with st.expander(f"How the agent got here ({len(steps)} steps)"):
            for n, step in enumerate(steps, 1):
                st.text(f"{n}. {step}")

    rows = "".join(
        f'<div class="tp-src" id="src-{i}">'
        f'<div class="tp-margin">[{i}] {html.escape(c["citation"].removeprefix("ITEPA "))}'
        f"<small>in force {html.escape(c['date'])}</small></div>"
        f'<div><div class="tp-src-title">{html.escape(c["title"])}</div>'
        f'<div class="tp-src-text">{html.escape(c["text"])}</div>'
        f'<a href="{html.escape(c["url"])}" target="_blank">Read on legislation.gov.uk</a></div></div>'
        for i, c in sources.items()
    )
    st.markdown(
        f'<div class="tp-sources"><h3>{"Sources" if answered else "Sections checked"}</h3>{rows}</div>',
        unsafe_allow_html=True,
    )
