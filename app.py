"""Step 5: Streamlit UI over ask(). Run: .venv/bin/streamlit run app.py"""
import streamlit as st

from ask import ask

st.title("mini-Tallia")
st.caption("Cited answers from ITEPA 2003 (employment income)")
q = st.text_input("Question", placeholder="Is a company car taxable?")
if q:
    with st.spinner("Searching legislation..."):
        answer, chunks = ask(q)
    st.markdown(answer)
    st.subheader("Sources")
    for i, c in enumerate(chunks, 1):
        with st.expander(f"[{i}] {c['citation']} — {c['title']}"):
            st.write(c["text"])
            st.markdown(f"[{c['url']}]({c['url']}) · in force {c['date']}")
