<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.png">
    <img src="docs/logo-light.png" alt="Tax Point" width="360">
  </picture>
</p>

<p align="center">
  <b>UK employment tax, answered from the statute.</b><br>
  Every claim is cited to the subsection of ITEPA 2003 it came from. If the Act doesn't cover a question, Tax Point says so instead of guessing.
</p>

<p align="center">
  <a href="https://tax-point.vercel.app"><img alt="Live demo" src="https://img.shields.io/badge/demo-tax--point.vercel.app-00703c?style=flat-square"></a>
  <img alt="Python 3.12+" src="https://img.shields.io/badge/python-3.12%2B-16213a?style=flat-square">
  <img alt="Claude" src="https://img.shields.io/badge/LLM-Claude-16213a?style=flat-square">
  <img alt="Retrieval hit@5" src="https://img.shields.io/badge/retrieval%20hit%405-10%2F11-00703c?style=flat-square">
  <img alt="MCP server" src="https://img.shields.io/badge/MCP-server-16213a?style=flat-square">
  <img alt="Deployed on Vercel" src="https://img.shields.io/badge/deploy-Vercel-16213a?style=flat-square">
  <a href="LICENSE"><img alt="MIT licence" src="https://img.shields.io/badge/licence-MIT-16213a?style=flat-square"></a>
</p>

<p align="center">
  <a href="https://tax-point.vercel.app"><b>Try it live</b></a> ·
  <a href="https://aryansajiv.vercel.app/videos/tax-point.mp4"><b>Watch the 57-second film</b></a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="#getting-started">Run it locally</a>
</p>

<p align="center">
  <a href="https://aryansajiv.vercel.app/videos/tax-point.mp4">
    <img src="docs/film-poster.jpg" alt="Tax Point demo film: click to play (57 s)" width="720">
  </a>
  <br>
  <sub>▶ <a href="https://aryansajiv.vercel.app/videos/tax-point.mp4">Play the demo film</a> (57 s, with sound)</sub>
</p>

---

## Why

Ask a general chatbot a tax question and you get a fluent paragraph with nothing to check it against. For tax, an answer you can't trace back to the law is close to useless, and a confident wrong one is worse than none.

Tax Point inverts the usual chatbot contract:

- **It may only say what the Act says.** Answers are generated from retrieved statute text, never from model memory.
- **Every claim carries a citation** like `[1] ITEPA s.62(2)` that links to the exact subsection text.
- **Uncited answers are refused.** An answer with no citation, or one citing a source that doesn't exist, is replaced with *no answer found*.

<p align="center">
  <img src="docs/demo.gif" alt="Asking 'Is commuting deductible?', clicking a citation to reveal the statute text, then an out-of-scope question answered with 'No answer found'" width="720">
</p>

## Features

| | |
|---|---|
| **Quick answer** | One hybrid search, then a grounded Claude answer from the top 5 subsections. A few seconds. |
| **Research agent** | Rewrites the question in the Act's own wording, follows cross-references with tools, then a second Claude pass checks every sentence against its sources. |
| **Click-through citations** | Each `[n]` marker jumps to the cited subsection, with its in-force date and a link to legislation.gov.uk. |
| **Browse the Act** | All 35 indexed sections (143 subsections), filterable, so you can see exactly what the system can and can't answer from. |
| **MCP server** | The same index exposed as `search_itepa` and `get_section` tools for Claude Code or any MCP client. |
| **Shareable answers** | Every question has its own URL (`/ask?q=…&agent=1`), and recent questions are kept in the browser. |

## How it works

```mermaid
flowchart LR
    X["legislation.gov.uk<br/>XML API"] -->|ingest.py| C["chunks.json<br/>143 subsections"]
    C -->|embed.py| V["vectors.npy<br/>MiniLM-L6 · 384-d"]
    Q(["Question"]) --> H{"Hybrid search<br/>search.py"}
    C --> B["BM25"] --> H
    V --> E["Cosine"] --> H
    H -->|top 5| L["Claude<br/>grounding prompt"]
    L --> G["Citation guard"]
    G --> W["Web app · CLI · MCP"]
```

### 1. Ingestion: chunks that carry real citations

`ingest.py` fetches 36 sections of ITEPA 2003 from the legislation.gov.uk XML API, covering the charge to tax, earnings, the benefits code, company cars, expenses and travel, and termination payments. Section 65 is repealed, so 35 have text in force. They are split at **subsection** boundaries rather than at a fixed token count, so every chunk maps to a citation a tax adviser would recognise (`ITEPA s.338(2)`) and keeps its source URL and version date.

### 2. Hybrid retrieval with rank fusion

Legal questions arrive in two very different forms: exact statutory phrases ("wholly, exclusively and necessarily") and plain English ("can I claim my commute?"). Neither retriever handles both.

- **BM25** (`rank_bm25`) for exact terms.
- **Dense vectors** (all-MiniLM-L6-v2 via ONNX, cosine similarity) for meaning.
- **Reciprocal rank fusion** merges the two lists (`score = Σ 1/(60 + rank)`), with one fix described under [Evaluation](#evaluation): each retriever's #1 result is always kept.

```python
ids = list(dict.fromkeys([vec[0], *kw[:1], *rrf(vec, kw)]))[:n]
```

### 3. Grounded generation and the citation guard

Claude receives only the numbered sources and a system prompt that forbids outside knowledge. The reply then passes a deterministic check (`ask.check`): if it cites nothing, or cites a source number that wasn't provided, it is replaced with `insufficient evidence`. The guarantee doesn't depend on the model following instructions.

### 4. Research agent

`agent.py` runs a tool-use loop (`search_itepa`, `get_section`) capped at 5 rounds. It searches in the user's words, then in the Act's vocabulary, and fetches any section a source refers to. A separate review call then checks each sentence against its cited sources, deleting or correcting anything unsupported, and the citation guard runs again on the result.

### 5. Serving

The web app is plain HTML, CSS and JavaScript in `public/`, with two Vercel Python functions behind it:

- `api/ask.py`: validates input (non-empty, at most 400 characters), applies a per-IP rate limit, caches answers in memory, and returns JSON. Errors are reported without stack traces.
- `api/sections.py`: serves the index for the Browse page, CDN-cached.

The vector index is a precomputed 215 KB `vectors.npy` rather than a vector database. For 143 vectors a brute-force dot product takes well under a millisecond and needs no infrastructure.

## Evaluation

All numbers come from scripts in this repo and can be re-run.

**Retrieval** (`eval.py`, no API calls): is the expected subsection in the top 5?

| Retriever | hit@5 |
|---|---|
| Vector only | 9 / 11 |
| **Hybrid (BM25 + vector, RRF, top-1 kept)** | **10 / 11** |

**Answers** (`eval_agent.py`): 10 questions written *before* the agent first ran, plus the known retrieval miss and 2 out-of-scope questions.

| | Result |
|---|---|
| Expected subsection in plain-search top 5 | 9 / 10 |
| Expected subsection cited in the agent's final answer | **10 / 10** |
| Known miss ("travel from home to my permanent workplace") | Answered by the agent |
| Out-of-scope questions (corporation tax, National Insurance) | **2 / 2 refused** |

**What the evals taught me**

- **Hybrid wins on exact legal phrases.** For "wholly, exclusively and necessarily", s.336(1) isn't in the vector top 20, but BM25 ranks it #1.
- **RRF rewards agreement, and that can hurt.** For "what counts as earnings", vector search ranks s.62(2) #1 but BM25 doesn't find it, so plain RRF pushed it to 6th, out of the top 5, and Claude answered "insufficient evidence". Always keeping each retriever's #1 fixed it.
- **More candidates isn't always better.** With 20 candidates per retriever, s.336(1) fell to 8th; with 10 it ranks 3rd.

**Caveats.** The sets are small and written by someone who had read the Act. The agent reads more sources than plain search, and these evals measure citations, not full legal correctness.

## Engineering decisions

| Decision | Why | Trade-off |
|---|---|---|
| Chunk by subsection, not by token count | Every retrieved unit is citable, and answers point at real legal references | Subsections like "Subsection (1) does not apply…" lose context on their own |
| Hybrid retrieval with a top-1 guard | Covers both statutory phrasing and plain English, measured as 10/11 against 9/11 | Two indexes to keep in sync, which `embed.py` rebuilds from `chunks.json` |
| Deterministic citation guard after generation | Refusal shouldn't depend on the model obeying a prompt | Some correct but uncited answers get refused |
| A second review pass in the agent | Catches claims that cite a real source which doesn't actually support them | Roughly doubles the agent's cost per question |
| NumPy over a vector database | 143 vectors, sub-millisecond search, fits a serverless function | Would need an ANN index at tens of thousands of chunks |
| Stdlib HTTP handlers and plain HTML, no frameworks | No build step, fast cold starts, small attack surface | More hand-written UI code |
| In-memory rate limit and answer cache | Zero infrastructure for a demo | Per instance only; a shared store (or Vercel firewall rules) for real traffic |

Moving from the original Streamlit prototype to Vercel meant replacing Chroma with precomputed ONNX embeddings of the same model. Retrieval scores were unchanged (9/11 and 10/11) after the swap.

## API

`POST /api/ask`

```json
{ "question": "Is commuting deductible?", "agent": false }
```

```json
{
  "answer": "No. Section 338(2) says the travel deduction does not apply to ... [2].",
  "answered": true,
  "sources": [{ "n": 2, "citation": "ITEPA s.338(2)", "title": "Travel for necessary attendance",
                "text": "...", "url": "https://www.legislation.gov.uk/ukpga/2003/1/section/338/2", "date": "..." }],
  "steps": []
}
```

| Status | Meaning |
|---|---|
| `400` | Empty, malformed or over-long question |
| `429` | More than 6 questions a minute from one IP |
| `502` | Upstream failure (Claude unavailable or misconfigured), with a plain-English message |

`GET /api/sections` returns every indexed subsection (`citation`, `title`, `text`, `url`, `date`).

## Getting started

**Requirements:** Python 3.12+, [uv](https://docs.astral.sh/uv/), and an Anthropic API key (or `ant auth login`).

```bash
git clone https://github.com/aryansajiv19/tax-point && cd tax-point
uv venv -p 3.13 .venv && uv pip install -p .venv -r requirements-dev.txt
export ANTHROPIC_API_KEY=sk-ant-...

.venv/bin/python ingest.py        # fetch + chunk the Act   -> chunks.json  (already committed)
.venv/bin/python embed.py         # embed the chunks        -> vectors.npy  (already committed)
.venv/bin/python ask.py "is a company car taxable"
.venv/bin/python agent.py "can I deduct travel from home to my permanent workplace"
vercel dev                        # web app at http://localhost:3000
```

**Tests and evals**

```bash
.venv/bin/python test_edge.py     # offline edge cases: odd input, stale index, citation parsing, lookups
.venv/bin/python test_mcp.py      # starts the MCP server and calls both tools over stdio
.venv/bin/python eval.py          # retrieval hit@5, no API calls
.venv/bin/python eval_agent.py    # end-to-end agent eval (calls Claude)
```

**Use it from Claude Code (MCP, no API key needed):**

```bash
claude mcp add tax-point -- "$PWD/.venv/bin/python" "$PWD/mcp_server.py"
```

**Deploy:** `vercel deploy --prod`, with `ANTHROPIC_API_KEY` set in the project's environment variables. `requirements.txt` holds only what the functions need; Streamlit and MCP live in `requirements-dev.txt`.

## Project structure

```
├── ingest.py          fetch ITEPA sections, split at subsection boundaries -> chunks.json
├── embed.py           MiniLM-L6 embeddings (fastembed / ONNX) -> vectors.npy
├── search.py          BM25 + vector search, RRF with top-1 guard, get_section lookup
├── ask.py             grounded answer + citation guard (also a CLI)
├── agent.py           tool-use research agent with a review pass
├── mcp_server.py      MCP tools: search_itepa, get_section
├── api/
│   ├── ask.py         POST /api/ask: validation, rate limit, cache
│   └── sections.py    GET /api/sections
├── public/            web app: Home, Ask, Browse (plain HTML/CSS/JS)
├── app.py             original Streamlit prototype, kept for local use
├── eval.py · eval_agent.py · test_edge.py · test_mcp.py
└── docs/              logo, screenshots, demo film poster and GIF
```

## Limitations and roadmap

- **Vocabulary gap in plain search.** "Travel from home to my permanent workplace" misses s.338(2), because the Act says "ordinary commuting" and the definition sits in another subsection. The agent bridges it; plain search would need query rewriting or definition context in each chunk.
- **Subsections out of context.** Next step: contextual chunking, prepending the section heading or a short parent summary to each chunk.
- **Coverage.** 35 sections of one Act. No HMRC manuals or case law yet, so there's no way to cite how a tribunal has read a provision.
- **Point in time.** Each chunk stores its version date, but there's no history. A real tax tool needs the law as it stood in the tax year in question.
- **Answer-level evaluation.** The agent's review pass hasn't itself been measured. A labelled set of supported and unsupported claims would do it.

Tax Point is a research tool, not tax advice.

---

<p align="center">
  Built by <a href="https://aryansajiv.vercel.app">Aryan Sajiv</a> · Code under the <a href="LICENSE">MIT licence</a> ·
  Legislation text © Crown copyright, from <a href="https://www.legislation.gov.uk">legislation.gov.uk</a> under the <a href="https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/">Open Government Licence v3.0</a>
</p>
