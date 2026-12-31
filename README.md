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
  <a href="https://github.com/aryansajiv19/tax-point/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/aryansajiv19/tax-point/ci.yml?branch=main&style=flat-square&label=CI"></a>
  <a href="https://tax-point.vercel.app"><img alt="Live demo" src="https://img.shields.io/badge/demo-tax--point.vercel.app-00703c?style=flat-square"></a>
  <img alt="Python 3.12+" src="https://img.shields.io/badge/python-3.12%2B-16213a?style=flat-square">
  <img alt="Claude" src="https://img.shields.io/badge/LLM-Claude-16213a?style=flat-square">
  <img alt="Retrieval hit@5" src="https://img.shields.io/badge/retrieval%20hit%405-86%2F94-00703c?style=flat-square">
  <img alt="MCP server" src="https://img.shields.io/badge/MCP-server-16213a?style=flat-square">
  <img alt="Deployed on Vercel" src="https://img.shields.io/badge/deploy-Vercel-16213a?style=flat-square">
  <img alt="Quick answers graded incorrect" src="https://img.shields.io/badge/quick%20answers%20incorrect-0%2F94-00703c?style=flat-square">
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
| **Auto mode** | Tries the quick answer first and sends the research agent only when that finds no support. On the dev set it gets 59/64 right against 52/64 for quick alone, using the agent on 8 of the 64. |
| **Quick answer** | One hybrid search plus a cross-encoder rerank, then a grounded Claude answer from the top 5 subsections. A few seconds. |
| **Research agent** | Rewrites the question in the Act's own wording, follows cross-references with tools, then a second Claude pass checks every sentence against its sources. |
| **Tracing** | Every answer reports its time, tokens and cost per step, in the API response and as one JSON log line. |
| **Verifiable citations** | Hover or tab to any `[n]` marker to read the cited passage in place; click it to jump to the full subsection, with its in-force date and a link to legislation.gov.uk. |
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
    H -->|~20 candidates| R["Cross-encoder rerank<br/>MiniLM · fused by RRF"]
    R -->|top 5| L["Claude<br/>grounding prompt"]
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

### 3. Second-stage reranking

The retrievers above score the question and each passage separately. A cross-encoder (`Xenova/ms-marco-MiniLM-L-6-v2`, ~90 MB ONNX via fastembed, CPU only) reads the question and the passage *together*, so it can tell "is a company car taxable" apart from a subsection that only mentions cars. It re-scores the ~20 hybrid candidates (20 per retriever, de-duplicated).

The cross-encoder's order is not used on its own. It is fused with the hybrid order by RRF:

```python
scores = rerank_scores(query, [f"{title}: {text}" for c in ids])
ids = rrf(sorted(ids, key=score), ids)
```

Pure rerank order lost questions the hybrid already had right: it was trained on web search queries (MS MARCO), not statute. The fusion keeps those and still moves the right subsection up. It adds about 0.2 s per query on a laptop CPU, and `hybrid_search(..., rerank=False)` turns it off.

### 4. Grounded generation and the citation guard

Claude receives only the numbered sources and a system prompt that forbids outside knowledge. The reply then passes a deterministic check (`ask.check`): if it cites nothing, or cites a source number that wasn't provided, it is replaced with `insufficient evidence`. The guarantee doesn't depend on the model following instructions.

### 5. Research agent

`agent.py` runs a tool-use loop (`search_itepa`, `get_section`) capped at 5 rounds. It searches in the user's words, then in the Act's vocabulary, and fetches any section a source refers to. A separate review call then checks each sentence against its cited sources, deleting or correcting anything unsupported, and the citation guard runs again on the result.

### 6. Adaptive routing and tracing

`agent.route` runs the quick answer and escalates to the agent only if the result is a refusal. The citation guard already turns unsupported answers into refusals, so the router needs no extra classifier call. The cost is that genuinely out-of-scope questions get escalated too, and the agent then refuses them.

`tracing.py` records each search, tool call and Claude call as a span with its duration, tokens and cost. It uses only the standard library.

### 7. Serving

The web app is plain HTML, CSS and JavaScript in `public/`, with two Vercel Python functions behind it:

- `api/ask.py`: validates input (non-empty, at most 400 characters), applies a per-IP rate limit, caches answers in memory, and returns JSON. Errors are reported without stack traces.
- `api/sections.py`: serves the index for the Browse page, CDN-cached.

The vector index is a precomputed 215 KB `vectors.npy` rather than a vector database. For 143 vectors a brute-force dot product takes well under a millisecond and needs no infrastructure.

## Evaluation

108 questions in [`evals/questions.json`](evals/questions.json): 94 the Act answers and 14 it doesn't (VAT, capital gains, inheritance tax, NI, dividends, student loans and so on). They cover plain-English questions, exact statutory phrases, and questions that need two or more sections. Each answerable question lists the subsection(s) that answer it and a reference answer taken from the statute text. Raw per-question results are in [`evals/results.json`](evals/results.json).

The set is split in two:

- **Dev (v1 + v2, 73 questions).** Used to make retrieval decisions: the top-1 guard, the candidate count, the choice of reranker model and how to fuse it.
- **Held out (v3, 35 questions).** Written and committed (`c477f60`) before the first reranker experiment, mostly about subsections the dev set never asks about, and measured once after every choice was made. Nothing was tuned on it.

**Retrieval** (`eval.py`, no API calls, runs in CI): is an expected subsection in the top 5, and how high (MRR)?

| Retriever | Dev hit@5 | Dev MRR | Held-out hit@5 | Held-out MRR | All (94) |
|---|---|---|---|---|---|
| BM25 only | 47 / 64 | 0.62 | 18 / 30 | 0.46 | 65 (69%) |
| Vector only | 52 / 64 | 0.61 | 24 / 30 | 0.63 | 76 (81%) |
| Hybrid (BM25 + vector, RRF, top-1 kept) | 58 / 64 | 0.66 | 26 / 30 | 0.66 | 84 (89%) |
| **Hybrid + cross-encoder rerank** | **59 / 64** | **0.81** | **27 / 30** | **0.71** | **86 (91%), MRR 0.78** |

The reranker's bigger effect is on rank rather than recall: the right subsection is more often first, which is where Claude reads first. CI fails if hybrid + rerank drops below 59 dev or 27 held-out.

Choosing the reranker (dev set only):

| Reranker (20 candidates per retriever) | Pure rerank order | Fused with hybrid by RRF |
|---|---|---|
| ms-marco-MiniLM-L-6 (chosen) | 56 / 64, MRR 0.77 | **59 / 64, MRR 0.81** |
| ms-marco-MiniLM-L-12 (2× slower) | 57 / 64, MRR 0.78 | 58 / 64, MRR 0.80 |
| jina-reranker-v1-turbo | 51 / 64, MRR 0.64 | 57 / 64, MRR 0.75 |

**Answers** (`eval_answers.py`, calls Claude): every question through both modes. A separate Claude grader compares each answer with the reference and marks it correct, partial or incorrect. Hedging that never reaches the reference's conclusion counts as partial.

Quick answer, before and after the reranker (same grader, same prompt):

| Quick answer | Dev, before rerank | Dev, with rerank | Held-out, with rerank |
|---|---|---|---|
| Graded correct | 50 / 64 (78%) | **52 / 64 (81%)** | 24 / 30 (80%) |
| Partial | 2 | 4 | 3 |
| **Incorrect** | **0** | **0** | **0** |
| Answerable but refused ("no answer found") | 12 | **8** | 3 |
| Cites an expected subsection | 52 / 64 | **55 / 64** | 27 / 30 |
| Out-of-scope questions refused | 9 / 9 | 9 / 9 | 5 / 5 |

Research agent:

| Research agent | Dev, before rerank | Dev, with rerank (61 of 64 run) |
|---|---|---|
| Graded correct | **63 / 64 (98%)** | **60 / 61 (98%)** |
| Partial | 1 | 1 |
| **Incorrect** | **0** | **0** |
| Answerable but refused | 0 | 0 |
| Cites an expected subsection | 64 / 64 | 61 / 61 |
| Out-of-scope questions refused | 9 / 9 | 7 / 7 |

The with-rerank agent run stopped partway when the API account ran out of credit, so the agent hasn't been run on the held-out set yet. The table only counts questions it finished, and `evals/results.json` holds only completed rows. Each column is a single run, so a difference of one or two questions is within run-to-run noise. The fall in quick-mode refusals from 12 to 8 is the clearest effect.

Auto routing (quick, then the agent if quick refuses), worked out from the with-rerank rows above rather than a separate run:

| Dev, 64 answerable questions | Quick | Auto |
|---|---|---|
| Graded correct | 52 (81%) | **59 (92%)** |
| Partial | 4 | 5 |
| **Incorrect** | **0** | **0** |
| Refused | 8 | **0** |
| Sent to the agent | n/a | 8 (12.5%) |

There is no held-out figure for auto yet: 3 of the 30 held-out questions would escalate, and the agent hasn't been run on them. `eval_answers.py` also has a `plain` mode, the same model with no retrieval, as a baseline. It hasn't been run yet.

No mode gave a wrong answer in any run: when the quick answer couldn't find support, it refused instead. Its remaining refusals are mostly vocabulary gaps ("tip" when the Act says "gratuity", "motorbike" when it says "motor cycle") and questions that need two sections. The agent closes both by searching again in the Act's wording.

**What the evals taught me**

- **Hybrid wins on exact legal phrases.** For "wholly, exclusively and necessarily", s.336(1) isn't in the vector top 20, but BM25 ranks it #1.
- **RRF rewards agreement, and that can hurt.** For "what counts as earnings", vector search ranks s.62(2) #1 but BM25 doesn't find it, so plain RRF pushed it to 6th, out of the top 5, and Claude answered "insufficient evidence". Always keeping each retriever's #1 fixed it.
- **More candidates isn't always better.** With 20 candidates per retriever, s.336(1) fell to 8th; with 10 it ranks 3rd.
- **A reranker shouldn't overrule the retrievers.** A cross-encoder used on its own lost 2 dev questions the hybrid had right; fused with the hybrid order it lost none and lifted MRR from 0.66 to 0.81. The bigger 12-layer model did no better.
- **Held-out questions are harder.** BM25 drops to 18/30 on the v3 set, which leans on subsections and wordings the dev set never asked about, so dev numbers alone overstate it.
- **The cheap mode fails safe.** Quick answers trade coverage for caution: 0 incorrect, at the cost of 12 refusals the agent would have answered.

**Caveats.** The questions and reference answers were written from the statute text during development, not by a tax professional. The `v1` questions were written before the agent first ran; the `v2` questions came later but weren't used to tune anything; the `v3` questions were committed before any reranker experiment and used only for the final measurement. The grader is the same model family as the system it grades, so its verdicts are a strong signal, not ground truth. I read the partial verdicts and a sample of the correct ones, and they hold up. None of this is a measure of tax advice quality.

## Engineering decisions

| Decision | Why | Trade-off |
|---|---|---|
| Chunk by subsection, not by token count | Every retrieved unit is citable, and answers point at real legal references | Subsections like "Subsection (1) does not apply…" lose context on their own |
| Hybrid retrieval with a top-1 guard | Covers both statutory phrasing and plain English: 58/64 against 52/64 for vectors alone | Two indexes to keep in sync, which `embed.py` rebuilds from `chunks.json` |
| Local cross-encoder rerank, fused by RRF | MRR 0.66 → 0.78 with no API call, so search stays free and runs offline (CI, MCP) | ~0.2 s per query and a ~90 MB model download on a cold start |
| A held-out eval split | Retrieval choices are made on dev; v3 shows whether they generalise | Fewer questions to tune on |
| Deterministic citation guard after generation | Refusal shouldn't depend on the model obeying a prompt | Some correct but uncited answers get refused |
| A second review pass in the agent | Catches claims that cite a real source which doesn't actually support them | Roughly doubles the agent's cost per question |
| NumPy over a vector database | 143 vectors, sub-millisecond search, fits a serverless function | Would need an ANN index at tens of thousands of chunks |
| Stdlib HTTP handlers and plain HTML, no frameworks | No build step, fast cold starts, small attack surface | More hand-written UI code |
| In-memory rate limit and answer cache | Zero infrastructure for a demo | Per instance only; a shared store (or Vercel firewall rules) for real traffic |

Moving from the original Streamlit prototype to Vercel meant replacing Chroma with precomputed ONNX embeddings of the same model. Retrieval scores on the original 11-question set were unchanged (9/11 and 10/11) after the swap.

## API

`POST /api/ask`

```json
{ "question": "Is commuting deductible?", "mode": "auto" }
```

```json
{
  "answer": "No. Section 338(2) says the travel deduction does not apply to ... [2].",
  "answered": true,
  "sources": [{ "n": 2, "citation": "ITEPA s.338(2)", "title": "Travel for necessary attendance",
                "text": "...", "url": "https://www.legislation.gov.uk/ukpga/2003/1/section/338/2", "date": "..." }],
  "steps": [],
  "trace": { "secs": 4.1, "cost_usd": 0.0031, "claude_calls": 1, "input_tokens": 940, "output_tokens": 122, "spans": [ ... ] }
}
```

`mode` is `quick` (default), `auto` or `agent`. The older `"agent": true` still works. The numbers above are illustrative.

| Status | Meaning |
|---|---|
| `400` | Empty, malformed or over-long question, or an unknown mode |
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

**Tests and evals.** CI runs lint, both test suites and the retrieval eval on every push and pull request.

```bash
.venv/bin/ruff check . && .venv/bin/ruff format --check .   # lint + formatting
.venv/bin/python test_edge.py     # offline edge cases: odd input, stale index, rerank, citation parsing, lookups
.venv/bin/python test_route.py    # offline: routing, tracing, API modes, eval bookkeeping
.venv/bin/python test_mcp.py      # starts the MCP server and calls both tools over stdio
.venv/bin/python eval.py          # retrieval hit@5 + MRR on 94 questions, dev vs held-out, no API calls (fails below the floor)
.venv/bin/python eval_answers.py  # all modes on 108 questions + Claude grader (calls Claude, costs money)
.venv/bin/python eval_answers.py --summary   # print the saved results, no API calls
```

**Use it from Claude Code (MCP, no API key needed):**

```bash
claude mcp add tax-point -- "$PWD/.venv/bin/python" "$PWD/mcp_server.py"
```

**Deploy:** `vercel deploy --prod`, with `ANTHROPIC_API_KEY` set in the project's environment variables. `requirements.txt` holds only what the functions need; Streamlit and MCP live in `requirements-dev.txt`.

## Project structure

```
├── ingest.py          fetch ITEPA sections, split at subsection boundaries -> chunks.json
├── embed.py           MiniLM-L6 embeddings (fastembed / ONNX) -> vectors.npy; loads the reranker
├── search.py          BM25 + vector search, RRF with top-1 guard, cross-encoder rerank, get_section lookup
├── ask.py             grounded answer + citation guard (also a CLI)
├── agent.py           tool-use research agent with a review pass; auto routing
├── tracing.py         time, tokens and cost per step
├── mcp_server.py      MCP tools: search_itepa, get_section
├── api/
│   ├── ask.py         POST /api/ask: validation, rate limit, cache
│   └── sections.py    GET /api/sections
├── public/            web app: Home, Ask, Browse (plain HTML/CSS/JS)
├── app.py             original Streamlit prototype, kept for local use
├── evals/             108 questions (dev v1+v2, held-out v3) with expected citations and reference answers; latest results
├── eval.py · eval_answers.py · test_edge.py · test_route.py · test_mcp.py
├── .github/workflows/ CI: ruff, tests, retrieval eval
└── docs/              logo, screenshots, demo film poster and GIF
```

## Limitations and roadmap

- **Remaining retrieval misses.** 8 of 94 still miss the top 5, including vocabulary gaps ("tip" vs "gratuity", "motorbike" vs "motor cycle"). A reranker can only reorder candidates the retrievers found; query rewriting (which the agent already does) or definition-aware chunks would widen the pool.
- **Vocabulary gap in plain search.** "Travel from home to my permanent workplace" misses s.338(2), because the Act says "ordinary commuting" and the definition sits in another subsection. The agent bridges it; plain search would need query rewriting or definition context in each chunk.
- **Subsections out of context.** Next step: contextual chunking, prepending the section heading or a short parent summary to each chunk.
- **Coverage.** 35 sections of one Act. No HMRC manuals or case law yet, so there's no way to cite how a tribunal has read a provision.
- **Point in time.** Each chunk stores its version date, but there's no history. A real tax tool needs the law as it stood in the tax year in question.
- **Evaluation depth.** 108 questions written by one person, graded by an LLM. Next steps: questions from real users, a tax professional's labels on a sample to calibrate the grader, and measuring the agent's review pass on its own.

Tax Point is a research tool, not tax advice.

---

<p align="center">
  Built by <a href="https://aryansajiv.vercel.app">Aryan Sajiv</a> · Code under the <a href="LICENSE">MIT licence</a> ·
  Legislation text © Crown copyright, from <a href="https://www.legislation.gov.uk">legislation.gov.uk</a> under the <a href="https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/">Open Government Licence v3.0</a>
</p>
