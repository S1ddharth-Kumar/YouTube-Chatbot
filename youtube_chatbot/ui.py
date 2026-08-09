"""UI helpers for the VidChat Streamlit app, styled after Landing_page.html."""

from __future__ import annotations

from html import escape

import streamlit as st

from youtube_chatbot.config import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNKING_STRATEGY,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_LLM_MODELS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEFAULT_VECTOR_STORE,
)
from youtube_chatbot.models import RetrievedChunk, SourceSnippet

PROMPT_PRESETS = [
    ("Summarize", "Summarize this video key takeaways"),
    ("Key points", "Extract the key bullet points from this video"),
    ("Explain simply", "Explain this video simply for a beginner"),
    ("Action items", "What are the actionable takeaways from this video?"),
]

GLASS_CARD_OPEN = """
<div class="vc-glass" style="padding: 26px 28px; margin-bottom: 20px;">
"""

GLASS_CARD_CLOSE = "</div>"


def truncate_text(value: str, limit: int = 72) -> str:
    """Keep long values compact in cards."""
    clean_value = (value or "").strip()
    if len(clean_value) <= limit:
        return clean_value
    return clean_value[: max(limit - 3, 0)].rstrip() + "..."


def build_default_settings() -> dict:
    """Return the fixed app settings sourced from secrets/config defaults."""
    models = DEFAULT_LLM_MODELS or ["openai/gpt-oss-20b"]
    return {
        "llm_model": models[0],
        "vector_store_kind": DEFAULT_VECTOR_STORE,
        "embedding_model": DEFAULT_EMBEDDING_MODEL,
        "temperature": DEFAULT_TEMPERATURE,
        "chunking_strategy": DEFAULT_CHUNKING_STRATEGY,
        "chunk_size": DEFAULT_CHUNK_SIZE,
        "chunk_overlap": DEFAULT_CHUNK_OVERLAP,
        "top_k": DEFAULT_TOP_K,
    }


def inject_app_styles() -> None:
    """Apply the dark glassmorphism theme from the landmark landing page."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');
        @import url('https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.0/css/all.min.css');

        :root {
            --vc-accent: #ff0033;
        }

        .stApp, [data-testid="stApp"], [data-testid="stHeader"] {
            background-color: transparent !important;
            background: none !important;
        }

        body, .stApp, [data-testid="stApp"], .main, .block-container {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }

        [data-testid="stAppViewContainer"] {
            background:
                linear-gradient(180deg, rgba(0,0,0,0.4), rgba(0,0,0,0.2) 40%, rgba(0,0,0,0.6)),
                url('wallpaper4.jpg') center/cover fixed no-repeat;
        }

        [data-testid="stHeader"] { background: transparent !important; }
        [data-testid="toolbar"] { display: none; }

        .block-container {
            max-width: 640px;
            padding-top: 3.5rem;
            padding-bottom: 6rem;
        }

        #MainMenu, footer { visibility: hidden; }

        .vc-badge {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 4px 12px;
            border-radius: 999px;
            background: rgba(255,255,255,0.10);
            border: 1px solid rgba(255,255,255,0.15);
            backdrop-filter: blur(12px);
            color: rgba(255,255,255,0.80);
            font-size: 12px;
            font-weight: 500;
            letter-spacing: 0.04em;
            margin-bottom: 16px;
        }
        .vc-dot {
            width: 6px; height: 6px; border-radius: 999px;
            background: #34d399; animation: vc-pulse 1.6s infinite;
        }
        @keyframes vc-pulse {
            0%, 100% { opacity: 1; } 50% { opacity: 0.3; }
        }

        .vc-header { text-align: center; margin-bottom: 26px; }
        .vc-header .vc-badge-wrap { display: flex; justify-content: center; }
        .vc-title {
            font-size: clamp(2rem, 5vw, 2.6rem);
            font-weight: 700;
            color: #fff;
            letter-spacing: -0.02em;
            line-height: 1.1;
        }
        .vc-subtitle { color: rgba(255,255,255,0.60); margin-top: 6px; font-weight: 400; }

        .vc-glass {
            background: rgba(18, 18, 20, 0.45);
            backdrop-filter: blur(24px);
            -webkit-backdrop-filter: blur(24px);
            border: 1px solid rgba(255,255,255,0.12);
            border-radius: 18px;
            box-shadow: 0 20px 50px rgba(0,0,0,0.35);
        }

        .vc-label {
            display: block;
            font-size: 11px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: rgba(255,255,255,0.50);
            margin-bottom: 6px;
        }

        [data-testid="stTextInput"] input,
        [data-testid="stTextArea"] textarea {
            background: rgba(0,0,0,0.25) !important;
            border: 1px solid rgba(255,255,255,0.10) !important;
            border-radius: 12px !important;
            color: #fff !important;
            font-size: 14px !important;
            font-family: 'Plus Jakarta Sans', sans-serif !important;
        }
        [data-testid="stTextInput"] input::placeholder,
        [data-testid="stTextArea"] textarea::placeholder { color: rgba(255,255,255,0.30) !important; }
        [data-testid="stTextInput"] input:focus,
        [data-testid="stTextArea"] textarea:focus {
            border-color: rgba(255,255,255,0.30) !important;
            background: rgba(0,0,0,0.35) !important;
            box-shadow: none !important;
        }
        [data-testid="stTextInput"] button,
        [data-testid="stTextArea"] button { color: rgba(255,255,255,0.5) !important; }

        .vc-pills { display: flex; gap: 8px; flex-wrap: wrap; }
        [data-testid="column"] [data-testid="stButton"] button {
            min-height: 34px;
            border-radius: 10px !important;
            border: 1px solid rgba(255,255,255,0.10) !important;
            background: rgba(255,255,255,0.05) !important;
            color: rgba(255,255,255,0.80) !important;
            font-weight: 500;
            font-size: 12px;
            padding: 8px 14px;
            transition: all 0.2s ease;
        }
        [data-testid="column"] [data-testid="stButton"] button:hover {
            background: rgba(255,255,255,0.15) !important;
            color: #fff !important;
        }
        [data-testid="column"] [data-testid="stButton"] button:disabled { opacity: 0.4 !important; }

        [data-testid="stButton"] button {
            width: 100%;
            min-height: 50px;
            border-radius: 12px !important;
            border: none !important;
            background: #ffffff !important;
            color: #18181b !important;
            font-weight: 600;
            font-size: 14px;
            box-shadow: 0 12px 30px rgba(0,0,0,0.4) !important;
            transition: all 0.2s ease;
        }
        [data-testid="stButton"] button:hover {
            background: #f4f4f5 !important;
            transform: translateY(-1px);
        }

        .vc-status-card { padding: 18px 20px; margin-bottom: 18px; }
        .vc-status-title { margin: 6px 0 4px; font-size: 1.1rem; font-weight: 700; color: #fff; }
        .vc-status-meta { color: rgba(255,255,255,0.55); font-size: 13px; }
        .vc-badges { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 10px; }
        .vc-badge {
            border-radius: 999px;
            padding: 4px 12px;
            font-size: 11px;
            font-weight: 600;
            color: rgba(255,255,255,0.75);
            background: rgba(255,255,255,0.08);
            border: 1px solid rgba(255,255,255,0.10);
        }

        .vc-em-label { color: rgba(255,255,255,0.40); font-size: 12px; margin-bottom: 2px; }
        .vc-em-title { color: #fff; font-size: 1.05rem; font-weight: 700; }
        .vc-em-copy { color: rgba(255,255,255,0.60); font-size: 13px; margin-top: 4px; }
        .vc-note { text-align: center; color: rgba(255,255,255,0.40); font-size: 12px; margin-top: 22px; }
        .vc-note i { margin-right: 6px; }

        [data-testid="stChatMessage"] {
            background: rgba(18,18,20,0.55);
            backdrop-filter: blur(20px);
            border: 1px solid rgba(255,255,255,0.12);
            border-radius: 14px;
            padding: 12px 14px;
            margin-bottom: 8px;
            color: #fff;
        }
        [data-testid="stChatMessage"] [data-testid="chatAvatarIcon"] {
            border-radius: 999px;
            background: var(--vc-accent) !important;
        }

        [data-testid="stChatInput"] {
            background: rgba(18,18,20,0.55);
            backdrop-filter: blur(20px);
            border: 1px solid rgba(255,255,255,0.12);
            border-radius: 14px;
            max-width: 640px;
            margin: 0 auto;
            box-shadow: 0 12px 30px rgba(0,0,0,0.35);
        }
        [data-testid="stChatInput"] textarea { color: #fff !important; }
        [data-testid="stChatInput"] textarea::placeholder { color: rgba(255,255,255,0.30) !important; }
        [data-testid="stChatInput"] button {
            border-radius: 999px !important;
            border: none !important;
            background: var(--vc-accent) !important;
            color: #fff !important;
        }

        .vc-source-card {
            margin-top: 8px;
            padding: 10px 12px;
            background: rgba(255,0,51,0.10);
            border: 1px solid rgba(255,0,51,0.35);
            border-radius: 10px;
        }
        .vc-source-time {
            color: #ff5c7a;
            font-size: 11px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            margin-bottom: 2px;
        }
        .vc-source-copy { font-size: 13px; line-height: 1.5; color: rgba(255,255,255,0.85); }
        .vc-source-label { color: rgba(255,255,255,0.45); font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.1em; margin: 10px 0 4px; }

        [data-testid="stForm"] { background: transparent; border: none; }
        .stSpinner > div { border-top-color: var(--vc-accent) !important; }

        [data-testid="stAlert"] { border-radius: 12px; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_landing_header(active_entry) -> None:
    """Render the pulsing badge, VidChat title, and subtitle."""
    subtitle = (
        "Extract insights, summaries, and answers from YouTube"
        if not active_entry
        else (
            f"Active video: {escape(truncate_text(active_entry['knowledge_base'].metadata.title, 60))}."
            " Ask anything about the transcript below."
        )
    )
    st.markdown(
        f"""
        <div class="vc-header">
            <div class="vc-badge-wrap">
                <span class="vc-badge"><span class="vc-dot"></span> AI-Powered Video Assistant</span>
            </div>
            <h1 class="vc-title">VidChat</h1>
            <div class="vc-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_active_video_card(active_entry) -> None:
    """Show the active video summary inside a glass card."""
    if not active_entry:
        return
    knowledge_base = active_entry["knowledge_base"]
    metadata = knowledge_base.metadata
    st.markdown(
        f"""
        {GLASS_CARD_OPEN}
            <div class="vc-label">Current video</div>
            <div class="vc-status-title">{escape(truncate_text(metadata.title, 90))}</div>
            <div class="vc-status-meta">
                {escape(metadata.author)} | {escape(metadata.length_label)} | {escape(knowledge_base.transcript_language)}
            </div>
            <div class="vc-badges">
                <span class="vc-badge">{escape(knowledge_base.vector_store_kind.upper())}</span>
                <span class="vc-badge">{escape(knowledge_base.chunking_strategy.title())} chunks</span>
                <span class="vc-badge">{knowledge_base.chunk_count} chunks</span>
            </div>
        {GLASS_CARD_CLOSE}
        """,
        unsafe_allow_html=True,
    )


def render_empty_state() -> None:
    """Show a minimal getting-started block before any video is built."""
    st.markdown(
        f"""
        {GLASS_CARD_OPEN}
            <div class="vc-em-label">Get started</div>
            <div class="vc-em-title">Build a video workspace first</div>
            <div class="vc-em-copy">
                Paste a YouTube link below, click Start Conversation, then ask questions about the transcript.
            </div>
        {GLASS_CARD_CLOSE}
        """,
        unsafe_allow_html=True,
    )


def render_prompt_pills(key_prefix: str, is_ready: bool = True) -> str | None:
    """Render the four suggested prompts; return the clicked prompt text."""
    st.markdown(
        '<div class="vc-label" style="margin-bottom:10px;">Suggested prompts</div>',
        unsafe_allow_html=True,
    )
    selected = None
    columns = st.columns(len(PROMPT_PRESETS), gap="small")
    for index, ((label, prompt), column) in enumerate(zip(PROMPT_PRESETS, columns)):
        if column.button(
            label,
            key=f"{key_prefix}-pill-{index}",
            use_container_width=True,
            disabled=not is_ready,
        ):
            selected = prompt
    return selected


def render_assistant_message(
    content: str,
    sources: list[SourceSnippet],
    retrieved_chunks: list[RetrievedChunk] | None = None,
    log_path: str | None = None,
) -> None:
    """Display the assistant response followed by compact source cards."""
    st.markdown(content)
    if not sources:
        sources = []

    if sources:
        st.markdown('<div class="vc-source-label">Sources</div>', unsafe_allow_html=True)
        for source in sources:
            st.markdown(
                f"""
                <div class="vc-source-card">
                    <div class="vc-source-time">{escape(source.timestamp)}</div>
                    <div class="vc-source-copy">{escape(source.preview)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if retrieved_chunks or log_path:
        with st.expander("Debug retrieval trace"):
            if log_path:
                st.caption(f"Saved to {log_path}")
            for chunk in retrieved_chunks or []:
                st.markdown(
                    f"**Chunk {chunk.chunk_index} | {chunk.timestamp}**\n\n{chunk.content}"
                )