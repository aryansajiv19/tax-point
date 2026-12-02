"""Streamlit UI over ask(). Run: .venv/bin/streamlit run app.py"""
import streamlit as st

from ask import ask

st.set_page_config(page_title="Tax Point", page_icon="§", layout="centered")

EXAMPLES = ["Is a company car taxable?", "Is commuting deductible?", "What counts as earnings?"]

st.title("§ Tax Point")
st.caption("Cited answers from the Income Tax (Earnings and Pensions) Act 2003")

if "q" not in st.session_state:
    st.session_state.q = ""
cols = st.columns(len(EXAMPLES))
for col, ex in zip(cols, EXAMPLES):
    if col.button(ex, use_container_width=True):
        st.session_state.q = ex

q = st.text_input("Ask a question", key="q", placeholder="e.g. Are termination payments taxable?",
                  label_visibility="collapsed")

if q:
    with st.spinner("Searching the legislation..."):
        answer, chunks = ask(q)
    with st.container(border=True):
        if answer.strip().lower().startswith("insufficient evidence"):
            st.warning("**Insufficient evidence.** The retrieved sources don't answer this question.")
            rest = answer.strip()[len("insufficient evidence"):].strip()
            if rest:
                st.markdown(rest)
        else:
            st.markdown(answer)
    st.markdown("#### Sources")
    for i, c in enumerate(chunks, 1):
        with st.expander(f"**[{i}]  {c['citation']}**  ·  {c['title']}"):
            st.write(c["text"])
            st.caption(f"[View on legislation.gov.uk]({c['url']})  ·  in force {c['date']}")
