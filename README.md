# YouTube Intelligence Chatbot

A Streamlit-based RAG application that turns a YouTube video transcript into a local, searchable knowledge base. The app follows the roadmap you shared: it validates the URL, fetches transcript and metadata in parallel with LCEL, chunks the transcript, stores embeddings locally, and answers questions strictly from transcript evidence.

## What is included

- Parallel ingestion with `RunnableParallel`
- Transcript extraction with `youtube-transcript-api`
- Metadata extraction with `yt-dlp`
- Embeddings with Hugging Face sentence transformers
- Local vector store support for `FAISS` and `Chroma`
- Chat answering through Groq's OpenAI-compatible GPT OSS API
- Streamlit UI with session-based chat history and source attribution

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

## How the pipeline works

### Ingestion

- The app validates the YouTube URL.
- `RunnableParallel` launches transcript extraction and metadata extraction at the same time.

### Processing

- Transcript lines are normalized into a timestamped text block.
- `RecursiveCharacterTextSplitter` splits the text into overlapping chunks.

### Vectorization and Storage

- Hugging Face embeddings are generated for each chunk.
- The chunks are saved locally in `data/indexes/` using FAISS or Chroma.
- Raw transcript JSON is cached in `data/transcripts/`.

### Answering

- The retriever pulls the most relevant transcript chunks.
- Groq GPT OSS receives only the retrieved transcript context and the user question.
- The answer is returned with supporting transcript snippets.

## Notes

- The first run can take longer because the embedding model may need to download.
- Videos without captions cannot be processed.
- Rebuilding the same video with the same settings reuses the stored local index.
- Session chat history is preserved for the current video until you switch to another one.

## Suggested next upgrades

- Add per-video persistent chat history
- Support multiple transcript languages from the UI
- Export answers and transcript citations as notes
- Add unit tests for URL parsing and transcript chunking
