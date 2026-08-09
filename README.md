# YouTube Intelligence Chatbot

A Streamlit-based retrieval system that turns a YouTube transcript into a local knowledge base, answers questions with grounded context, and evaluates retrieval quality instead of stopping at "it feels like it works."

## What is included

- Parallel transcript and metadata ingestion with `RunnableParallel`
- Retrieval-augmented answering over local transcript chunks
- Prompt guardrails that force the model to answer only from provided context
- Structured chat logs with query, retrieved chunks, and final answer
- Evaluation metrics for:
  - Answer accuracy
  - Hallucination rate
  - Retrieval `Precision@K`
  - Retrieval `Recall@K`
- Chunking experiments comparing `fixed` vs `recursive`
- A bundled 24-question benchmark dataset for one cached transcript
- Streamlit controls for running benchmarks and comparing chunking strategies

## Project structure

```text
youtube-chat/
|-- app.py
|-- .env.example
|-- requirements.txt
|-- README.md
|-- .streamlit/
|   `-- config.toml
|-- data/
|   |-- indexes/
|   `-- transcripts/
`-- youtube_chatbot/
    |-- config.py
    |-- models.py
    |-- prompts.py
    |-- ui.py
    `-- services/
        |-- chat_service.py
        |-- evaluation_service.py
        |-- logging_service.py
        |-- vector_store.py
        `-- youtube_service.py
```

## Setup

### 1. Create and activate a virtual environment

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Create your environment file

```powershell
Copy-Item .env.example .env
```

Open `.env` and add your `GROQ_API_KEY`.

The sample `.env.example` uses Groq GPT OSS model ids. If your Groq project exposes a different preferred model, replace the `GROQ_MODELS` value with the exact id available in your account.

## Run the app

```powershell
streamlit run app.py
```

If the `streamlit` command is not available directly, use:

```powershell
python -m streamlit run app.py
```

## How to use it

1. Paste a YouTube video link into the input field.
2. Click **Build**.
3. Wait while the app fetches transcript and metadata in parallel.
4. Ask questions in the chat box.
5. Review the transcript snippets shown under each answer.
6. Open the debug trace to inspect which chunks were retrieved.
7. Run the benchmark from the sidebar to evaluate the active setup.

## How the pipeline works

### Ingestion

- The app validates the YouTube URL.
- `RunnableParallel` launches transcript extraction and metadata extraction at the same time.

### Processing

- Transcript lines are normalized into a timestamped text block.
- The app can split the transcript with either:
  - `recursive` chunking, which tries to preserve sentence and paragraph boundaries
  - `fixed` chunking, which uses regular overlapping windows for experiments

### Vectorization and Storage

- Hugging Face embeddings are generated for each chunk.
- The chunks are saved locally in `data/indexes/` using FAISS or Chroma.
- Raw transcript JSON is cached in `data/transcripts/`.

### Answering

- The retriever pulls the most relevant transcript chunks.
- Groq GPT OSS receives only the retrieved transcript context and the user question.
- The system prompt explicitly tells the model to abstain when the answer is not present in the transcript.
- The answer is returned with supporting transcript snippets.

### Evaluation

- `data/evaluations/sc2eSujzrUY_benchmark.json` contains 24 labeled questions.
- Each example includes:
  - A reference answer
  - Required answer keywords
  - Gold evidence substrings for retrieval evaluation
  - Optional abstention checks for hallucination measurement
- The evaluator computes:
  - `accuracy`: fraction of examples judged correct by keyword recall plus token overlap
  - `hallucination_rate`: fraction of examples where the model answered unsupported or failed to abstain
  - `precision@k`: fraction of retrieved chunks containing gold evidence
  - `recall@k`: fraction of gold evidence covered by the retrieved set

## Run evaluation experiments

List bundled datasets:

```powershell
python main.py datasets
```

Run one benchmark with the current prompt and one chunking strategy:

```powershell
python main.py evaluate --dataset data/evaluations/sc2eSujzrUY_benchmark.json --chunking-strategy recursive
```

Compare fixed and recursive chunking:

```powershell
python main.py compare --dataset data/evaluations/sc2eSujzrUY_benchmark.json
```

Evaluation reports and chat traces are written to `data/logs/`.

## Notes

- The first run can take longer because the embedding model may need to download.
- Videos without captions cannot be processed.
- Rebuilding the same video with the same settings reuses the stored local index.
- Session chat history is preserved for the current video until you switch to another one.
- Changing chunking strategy changes the cache key because the transcript is re-indexed differently.
- The bundled benchmark is heuristic, not a replacement for human evaluation.

## Suggested next upgrades

- Add more benchmark datasets for the other cached transcripts
- Add human-reviewed labels for partially correct answers
- Export evaluation runs as CSV for reports
- Add unit tests around chunking, abstention detection, and retrieval scoring
