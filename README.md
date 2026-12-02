# Tax Point

A small retrieval-augmented generation (RAG) system that answers UK employment-tax questions **only** from the text of the Income Tax (Earnings and Pensions) Act 2003 (ITEPA), citing each source, for example `[1] ITEPA s.62(2)`. If the retrieved sources don't cover a question, it replies `insufficient evidence` instead of guessing.

```
legislation.gov.uk XML ──ingest.py──▶ chunks.json (143 subsections: citation, text, url, date)
                                          │
                       embed.py ──────────┼─────────▶ Chroma (all-MiniLM-L6-v2, cosine)
                                          │                    │
                       search.py:  BM25 (rank_bm25) ── RRF ── vector
                                          │
                       ask.py:  top 5 ──▶ Claude ("answer ONLY from sources, cite [n]") ──▶ CLI / app.py (Streamlit)
```

| File | What it does |
|---|---|
| `ingest.py` | Fetches 36 ITEPA sections (charge, earnings, benefits code, cars, expenses, travel, termination payments) and splits them at **subsection** boundaries, so each chunk carries a real legal citation. |
| `embed.py` | Embeds each chunk (title + text) into a persistent Chroma collection, using cosine distance. |
| `search.py` | BM25 keyword search and vector search, 10 candidates each, merged with reciprocal rank fusion (`score = Σ 1/(60 + rank)`), always keeping each retriever's #1 result. |
| `ask.py` | `ask(question)`: hybrid top 5 → Claude with a grounding prompt → answer with `[n]` citations or `insufficient evidence`. Also an interactive CLI. |
| `app.py` | Streamlit UI with cited sources and a switch for the research agent. |
| `mcp_server.py` | MCP server exposing `search_itepa(question)` and `get_section(citation)`, so any MCP client can search the index. Returns sources only; the client writes the answer. |
| `test_mcp.py` | Starts the server and calls both tools over MCP. |
| `agent.py` | Research agent: searches in the Act's own words, follows references, answers, then a second Claude call reviews the citations. |
| `eval_agent.py` | Plain search vs agent on 10 new questions, the known miss and 2 refusals (calls Claude). |
| `test_edge.py` | Offline edge-case checks. |
| `eval.py` | Retrieval evaluation on 11 question → expected-citation pairs (hit@5), comparing vector-only with hybrid. |

## Run

```bash
uv venv -p 3.13 .venv && uv pip install -p .venv -r requirements.txt
.venv/bin/python ingest.py      # fetch + chunk  -> chunks.json
.venv/bin/python embed.py       # embed          -> ./chroma
.venv/bin/python search.py      # hybrid vs vector demo
.venv/bin/python eval.py        # retrieval hit@5
.venv/bin/python ask.py "is a company car taxable"
.venv/bin/python agent.py "can I deduct travel from home to my permanent workplace"
.venv/bin/python test_edge.py
.venv/bin/streamlit run app.py
```

MCP (needs `embed.py` to have run; no API key): `.venv/bin/python test_mcp.py` to check, then from the repo folder
`claude mcp add tax-point -- "$PWD/.venv/bin/python" "$PWD/mcp_server.py"` to use it in Claude Code.

Auth for Claude: either `export ANTHROPIC_API_KEY=...` or `ant auth login` (the SDK picks up the CLI profile).

## Results

`eval.py` hit@5: **vector 9/11, hybrid 10/11**.

- **Hybrid wins on exact legal phrases.** For "wholly, exclusively and necessarily", s.336(1) isn't in the vector top 20, but BM25 ranks it #1.
- **RRF rewards agreement, and that can hurt.** For "what counts as earnings", vector ranks s.62(2) **#1** but BM25 doesn't find it, so plain RRF pushed it to 6th (out of the top 5), and Claude said "insufficient evidence". Fix: always keep each retriever's #1 result, then fill the remaining places by RRF.
- **Candidate depth matters too.** With 20 candidates per retriever, s.336(1) fell to 8th; with 10 it ranks 3rd.

`eval_agent.py`, on 10 questions written before the agent first ran: expected citation in the top 5 of plain search **9/10**; cited in the agent's final answer **10/10**. It also answers the known miss below and refuses both out-of-scope questions. The set is small, the question writer had read the Act's text, the agent reads more sources than plain search, and this checks citations rather than full correctness.

## Known limitations (and what would fix them)

- **Vocabulary gap:** "travel from home to my permanent workplace" misses s.338(2) in plain search (the agent finds it), because that subsection says "ordinary commuting" and the definition linking the two lives in another subsection. The agent rewrites the query; plain search still needs this, or definition context in each chunk.
- **Subsections out of context:** "Subsection (1) does not apply to…" means little on its own. Fix: contextual chunking (prepend the section heading or a summary of the parent section).
- **Only 36 sections of one Act.** No HMRC manuals and no case law yet, so there's no way to cite how a tribunal has read a provision.
- **Point in time:** each chunk stores the version date the API returned for it, but there's no history. A real tax tool needs the law *as at* the tax year in question.
- **Limited answer-level evaluation.** Plain answers are only checked for missing or non-existent citation numbers. The agent also has Claude review whether sources support the claims, but that review has not itself been measured.
