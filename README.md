# YouTube Chat · Retrieval-Augmented Q&A on Video Transcripts

**YouTube Chat** is a production-minded Retrieval-Augmented Generation (RAG) application that ingests any public YouTube video, converts its transcript into a local vector knowledge base, and answers grounded questions about it — while continuously measuring retrieval and answer quality instead of trusting "it feels like it works."

This project demonstrates end-to-end engineering of an LLM product: data ingestion, chunking strategies, vector search, prompt design, evaluation methodology, and a polished UI.

---

## Highlights

- **Parallel ingestion** — transcript and metadata are fetched concurrently with LangChain's `RunnableParallel`.
- **Retrieval-Augmented Q&A** — answers are generated strictly from retrieved transcript chunks, with the model instructed to abstain when the evidence is absent.
- **Grounded answers with citations** — every answer surfaces supporting transcript snippets with timestamps.
- **Two chunking strategies** — `recursive` (context-preserving) and `fixed` (overlapping windows) are configurable and comparable.
- **Plug-and-play vector stores** — FAISS and Chroma, with on-disk caching so rebuilt videos reuse existing indexes.
- **Quantitative evaluation** — a bundled 24-question benchmark measures accuracy, hallucination rate, and retrieval `Precision@K` / `Recall@K`, enabling data-driven comparisons of chunking strategies.
- **Structured logging** — per-query chat traces record the query, retrieved chunks, and final answer for auditability.
- **Polished Streamlit UI** — dark glassmorphism theme with a violet accent, entrance animations, source cards, and a debug retrieval trace.

---

## Skills demonstrated

| Area | Details |
| --- | --- |
| **LLM / RAG engineering** | LangChain chains, embeddings, context-grounded prompting, abstention guardrails |
| **Information retrieval** | Chunking, vector similarity search, `Precision@K` / `Recall@K` retrieval scoring |
| **Vector databases** | FAISS & Chroma local indexing and persistence |
| **Evaluation & testing** | Benchmark datasets, hallucination-rate measurement, empirical strategy comparison |
| **System design** | Parallel pipelines, caching, layered service abstraction, structured logging |
| **Python architecture** | Dataclass models, service layer, config management, CLI + web entry points, type hints |
| **Frontend (UI)** | Custom theming and CSS animations on top of Streamlit |

---

## Tech stack

- **Python 3.13** · **Streamlit** · **LangChain** (`langchain`, `langchain-huggingface`, `langchain-chroma`, `langchain-text-splitters`)
- **PeerS / vector search**: FAISS, Chroma, `sentence-transformers` (Hugging Face embeddings)
- **LLM serving**: Groq (OpenAI-compatible GPT OSS models)
- **Media ingestion**: `youtube-transcript-api`, `yt-dlp`
- **Packaging**: `uv` / `pyproject.toml` with pinned lockfile

---

## Project structure

```text
youtube-chat/
|-- app.py                       # Streamlit web entry point
|-- main.py                      # CLI entry point for evaluation experiments
|-- .env.example                 # Environment variable template
|-- requirements.txt
|-- README.md
|-- .streamlit/
|   `-- config.toml              # Theme + app configuration
|-- data/
|   |-- indexes/                 # Serialized FAISS/Chroma index + transcripts
|   `-- transcripts/             # Raw cached transcripts
`-- youtube_chatbot/
    |-- config.py                # App configuration + environment resolution
    |-- models.py                # Shared dataclasses (metadata, bundle, KB, answers)
    |-- prompts.py               # System/human prompt templates + guardrails
    |-- ui.py                    # Streamlit theming + rendering helpers
    `-- services/
        |-- chat_service.py      # RAG chain orchestration + answer generation
        |-- evaluation_service.py# Benchmark runner + quality metrics
        |-- logging_service.py   # Structured chat trace logging
        |-- vector_store.py      # Knowledge base construction + persistence
        `-- youtube_service.py   # Transcript + metadata ingestion
```

---

## Getting started

### Prerequisites
- Python 3.12+
- A Groq API key (or any OpenAI-compatible LLM endpoint)

### 1. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Configure environment variables

```powershell
Copy-Item .env.example .env
```

Open `.env` and set your `GROQ_API_KEY`. If your Groq project exposes specific model IDs, update `GROQ_MODELS` to match (default: `openai/gpt-oss-20b,openai/gpt-oss-120b`).

### 4. Run the web app

```powershell
streamlit run app.py
```

or, if the `streamlit` command is unavailable:

```powershell
python -m streamlit run app.py
```

---

## Usage

1. Paste a public YouTube video URL.
2. Click **Build** — the transcript is fetched, chunked, and embedded into a knowledge base.
3. Ask questions about the video in the chat box.
4. Review timestamped transcript snippets under each answer.
5. Open the debug retrieval trace to inspect exactly which chunks were used.

---

## Evaluation

The app ships with a 24-question labeled benchmark for a cached transcript. Each example includes a reference answer, required keywords, gold evidence substrings, and optional abstention checks.

Metrics computed per run:

- **accuracy** — fraction of examples judged correct via keyword recall + token overlap
- **hallucination_rate** — fraction of examples where the model answered unsupported content or failed to abstain
- **precision@k** — fraction of retrieved chunks containing gold evidence
- **recall@k** — fraction of gold evidence covered by the retrieved set

### Commands

List bundled evaluation datasets:

```powershell
python main.py datasets
```

Run one benchmark configuration:

```powershell
python main.py evaluate --dataset data/evaluations/sc2eSujzrUY_benchmark.json --chunking-strategy recursive
```

Compare `fixed` vs `recursive` chunking head-to-head:

```powershell
python main.py compare --dataset data/evaluations/sc2eSujzrUY_benchmark.json
```

Reports and chat traces are written to `data/logs/`.

---

## How the pipeline works

1. **Ingestion** — validate the URL; fetch transcript and metadata **in parallel** via `RunnableParallel`.
2. **Normalization** — transcript lines are normalized into a timestamped text block.
3. **Chunking** — split into overlapping chunks using either `recursive` (boundary-preserving) or `fixed` (fixed-width experimental) splitting.
4. **Embedding** — Hugging Face embeddings are computed per chunk.
5. **Indexing** — chunks are stored in a local **FAISS** or **Chroma** index and cached by a deterministic key.
6. **Retrieval** — the most relevant chunks are fetched using vector similarity.
7. **Generation** — the LLM (Groq GPT OSS) receives only the retrieved context and the user question; the system prompt enforces answering strictly from context and abstaining otherwise.
8. **Answer + Evaluation** — the answer returns with transcript citations; structural evaluation measures quality.

---

## Implementation notes

- Videos without captions cannot be processed.
- Rebuilding the same video with identical settings reuses the stored local index instead of re-embedding.
- Changing the chunking strategy, embedding model, or vector backend changes the cache key, so transcripts are re-indexed accordingly.
- The bundled benchmark is heuristic and is a complement to, not a replacement for, human evaluation.

---

## Possible next steps

- Additional labeled benchmark datasets for other cached transcripts
- Human-reviewed labels for partially correct answers
- CSV export of evaluation runs for reporting
- Unit tests around chunking, abstention detection, and retrieval scoring