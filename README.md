# Tax Point

**UK employment tax, answered from the statute.** Ask a question in plain English and Tax Point answers **only** from the text of the Income Tax (Earnings and Pensions) Act 2003 (ITEPA), citing every claim to the subsection, for example `[1] ITEPA s.62(2)`. If the Act doesn't cover the question, it says so instead of guessing.

**Live:** [tax-point.vercel.app](https://tax-point.vercel.app) · Python · Claude · hybrid search (BM25 + vectors) · MCP server · Vercel

![Tax Point answering "Is commuting deductible?" with numbered citations to ITEPA s.338(2) and s.337(1)](docs/ask.png)

## What's in it

- **Ask:** a quick answer (one hybrid search → Claude, about 3 s) or the **research agent** (searches in the Act's own words, follows cross-references, then a second Claude pass checks each sentence against its sources). Click a citation to jump to the exact subsection text.
- **Browse the Act:** all 35 indexed sections and 143 subsections, filterable, each linked to legislation.gov.uk.
- **Refuses rather than invents:** an answer with no citation, or one citing a source that doesn't exist, is replaced with "no answer found".
- **MCP server:** the same index as `search_itepa` and `get_section` tools for Claude Code or any MCP client.

```
legislation.gov.uk XML ──ingest.py──▶ chunks.json (143 subsections: citation, text, url, date)
                                          │
                       embed.py ──────────┼─────────▶ vectors.npy (all-MiniLM-L6-v2 via ONNX, cosine)
                                          │                    │
                       search.py:  BM25 (rank_bm25) ── RRF ── vector
                                          │
                       ask.py / agent.py: top 5 ──▶ Claude ("answer ONLY from sources, cite [n]")
                                          │
                     api/ask.py (Vercel function) ──▶ public/ (Home · Ask · Browse)
```

| File | What it does |
|---|---|
| `ingest.py` | Fetches 36 ITEPA sections (charge, earnings, benefits code, cars, expenses, travel, termination payments; s.65 is repealed, so 35 have text) and splits them at **subsection** boundaries, so each chunk carries a real legal citation. |
| `embed.py` | Embeds each chunk (title + text) with all-MiniLM-L6-v2 (fastembed, ONNX) into `vectors.npy`, small enough to ship with the serverless function. |
| `search.py` | BM25 keyword search and vector search, 10 candidates each, merged with reciprocal rank fusion (`score = Σ 1/(60 + rank)`), always keeping each retriever's #1 result. Also `get_section(citation)` for exact lookup. |
| `ask.py` | `ask(question)`: hybrid top 5 → Claude with a grounding prompt → answer with `[n]` citations or `insufficient evidence`. Also an interactive CLI. |
| `agent.py` | Research agent: searches in the Act's own words, follows references, answers, then a second Claude call reviews the citations. |
| `api/ask.py`, `api/sections.py` | Vercel Python functions: answers (with input limits, a per-IP rate limit and an answer cache) and the Browse index. |
| `public/` | The web app: home, Ask workspace and Browse pages. Plain HTML, CSS and JavaScript. |
| `mcp_server.py` | MCP server exposing `search_itepa(question)` and `get_section(citation)`. Returns sources only; the client writes the answer. |
| `app.py` | The original Streamlit UI, kept for local use. |
| `eval.py` | Retrieval evaluation on 11 question → expected-citation pairs (hit@5), comparing vector-only with hybrid. |
| `eval_agent.py` | Plain search vs agent on 10 new questions, the known miss and 2 refusals (calls Claude). |
| `test_edge.py`, `test_mcp.py` | Offline edge-case checks; MCP round trip. |

## Run locally

```bash
uv venv -p 3.13 .venv && uv pip install -p .venv -r requirements-dev.txt
.venv/bin/python ingest.py      # fetch + chunk  -> chunks.json
.venv/bin/python embed.py       # embed          -> vectors.npy
.venv/bin/python eval.py        # retrieval hit@5
.venv/bin/python ask.py "is a company car taxable"
.venv/bin/python agent.py "can I deduct travel from home to my permanent workplace"
.venv/bin/python test_edge.py && .venv/bin/python test_mcp.py
vercel dev                      # web app at http://localhost:3000 (or: .venv/bin/streamlit run app.py)
```

MCP (no API key): from the repo folder, `claude mcp add tax-point -- "$PWD/.venv/bin/python" "$PWD/mcp_server.py"`.

Auth for Claude: either `export ANTHROPIC_API_KEY=...` or `ant auth login` (the SDK picks up the CLI profile).

## Deploy

`vercel deploy --prod`. `requirements.txt` holds only what the functions need; set `ANTHROPIC_API_KEY` in the project's environment variables. The embedding model downloads to `/tmp` on a cold start.

## Results

`eval.py` hit@5: **vector 9/11, hybrid 10/11**.

- **Hybrid wins on exact legal phrases.** For "wholly, exclusively and necessarily", s.336(1) isn't in the vector top 20, but BM25 ranks it #1.
- **RRF rewards agreement, and that can hurt.** For "what counts as earnings", vector ranks s.62(2) **#1** but BM25 doesn't find it, so plain RRF pushed it to 6th (out of the top 5), and Claude said "insufficient evidence". Fix: always keep each retriever's #1 result, then fill the remaining places by RRF.
- **Candidate depth matters too.** With 20 candidates per retriever, s.336(1) fell to 8th; with 10 it ranks 3rd.

`eval_agent.py`, on 10 questions written before the agent first ran: expected citation in the top 5 of plain search **9/10**; cited in the agent's final answer **10/10**. It also answers the known miss below and refuses both out-of-scope questions. The set is small, the question writer had read the Act's text, the agent reads more sources than plain search, and this checks citations rather than full correctness.

## Known limitations (and what would fix them)

- **Vocabulary gap:** "travel from home to my permanent workplace" misses s.338(2) in plain search (the agent finds it), because that subsection says "ordinary commuting" and the definition linking the two lives in another subsection. The agent rewrites the query; plain search still needs this, or definition context in each chunk.
- **Subsections out of context:** "Subsection (1) does not apply to…" means little on its own. Fix: contextual chunking (prepend the section heading or a summary of the parent section).
- **Only 35 sections of one Act.** No HMRC manuals and no case law yet, so there's no way to cite how a tribunal has read a provision.
- **Point in time:** each chunk stores the version date the API returned for it, but there's no history. A real tax tool needs the law *as at* the tax year in question.
- **Limited answer-level evaluation.** Plain answers are only checked for missing or non-existent citation numbers. The agent also has Claude review whether sources support the claims, but that review has not itself been measured.
