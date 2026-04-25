"""Focused UI helpers for the Streamlit app."""

from __future__ import annotations

from html import escape

import streamlit as st

from youtube_chatbot.config import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_LLM_MODELS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEFAULT_VECTOR_STORE,
    SUPPORTED_VECTOR_STORES,
)
from youtube_chatbot.models import SourceSnippet

PROMPT_PRESETS = [
    ("Summarize", "Give me a concise summary of this video."),
    ("Key points", "What are the biggest takeaways from this video?"),
    ("Explain simply", "Explain the most important ideas from this video in simple words."),
    ("Action items", "List practical action items mentioned in this video."),
]


def truncate_text(value: str, limit: int = 72) -> str:
    """Keep long values compact in the compact layout."""
    clean_value = (value or "").strip()
    if len(clean_value) <= limit:
        return clean_value
    return clean_value[: max(limit - 3, 0)].rstrip() + "..."


def inject_app_styles() -> None:
    """Apply a clean YouTube-inspired theme focused on the main workflow."""
    st.markdown(
        """
        <style>
        :root {
            --yc-bg: #f9f9f9;
            --yc-surface: #ffffff;
            --yc-surface-soft: #f1f1f1;
            --yc-border: #e5e5e5;
            --yc-text: #0f0f0f;
            --yc-muted: #606060;
            --yc-red: #ff0033;
            --yc-red-deep: #cc0029;
            --yc-shadow: 0 10px 28px rgba(15, 15, 15, 0.06);
        }

        html, body, [class*="css"] {
            font-family: "Segoe UI", Arial, sans-serif;
        }

        .stApp {
            background:
                linear-gradient(180deg, rgba(255, 0, 51, 0.04), rgba(255, 255, 255, 0) 140px),
                var(--yc-bg);
            color: var(--yc-text);
        }

        [data-testid="stHeader"] {
            background: rgba(249, 249, 249, 0.96);
            border-bottom: 1px solid var(--yc-border);
        }

        footer {
            background: transparent;
            color: var(--yc-muted) !important;
        }

        .block-container {
            max-width: 1080px;
            padding-top: 1.35rem;
            padding-bottom: 3rem;
        }

        [data-testid="stSidebar"] {
            background: #ffffff;
            border-right: 1px solid var(--yc-border);
        }

        [data-testid="collapsedControl"] {
            background: #ffffff;
            border-radius: 999px;
            border: 1px solid var(--yc-border);
            box-shadow: var(--yc-shadow);
            margin-left: 0.75rem;
            margin-top: 0.75rem;
        }

        .yc-header {
            background: var(--yc-surface);
            border: 1px solid var(--yc-border);
            border-radius: 24px;
            padding: 1.5rem 1.5rem 1.3rem;
            box-shadow: var(--yc-shadow);
            margin-bottom: 1.1rem;
        }

        .yc-brand {
            display: inline-flex;
            align-items: center;
            gap: 0.7rem;
            margin-bottom: 0.8rem;
            font-size: 0.9rem;
            font-weight: 700;
            color: var(--yc-text);
        }

        .yc-brand-mark {
            width: 2rem;
            height: 2rem;
            border-radius: 999px;
            background: var(--yc-red);
            color: #ffffff;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-weight: 700;
        }

        .yc-title {
            margin: 0;
            font-size: clamp(2rem, 4vw, 3rem);
            line-height: 1.05;
            color: var(--yc-text);
            letter-spacing: -0.03em;
        }

        .yc-subtitle {
            margin-top: 0.65rem;
            max-width: 700px;
            color: var(--yc-muted);
            line-height: 1.65;
            font-size: 1rem;
        }

        .yc-status-card,
        .yc-empty-card {
            background: var(--yc-surface);
            border: 1px solid var(--yc-border);
            border-radius: 20px;
            padding: 1rem 1.1rem;
            box-shadow: var(--yc-shadow);
            margin-bottom: 1rem;
        }

        .yc-status-label,
        .yc-section-label,
        .yc-source-label {
            font-size: 0.75rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--yc-red-deep);
        }

        .yc-status-title,
        .yc-section-title {
            margin: 0.3rem 0 0.35rem;
            color: var(--yc-text);
            font-size: 1.35rem;
            line-height: 1.15;
        }

        .yc-status-meta,
        .yc-section-copy,
        .yc-source-copy {
            color: var(--yc-muted);
            line-height: 1.6;
            font-size: 0.94rem;
        }

        .yc-badges {
            display: flex;
            gap: 0.5rem;
            flex-wrap: wrap;
            margin-top: 0.85rem;
        }

        .yc-badge {
            display: inline-flex;
            align-items: center;
            border-radius: 999px;
            padding: 0.45rem 0.75rem;
            background: var(--yc-surface-soft);
            border: 1px solid var(--yc-border);
            color: var(--yc-text);
            font-size: 0.82rem;
            font-weight: 600;
        }

        .stTextInput > div > div > input {
            min-height: 62px;
            border-radius: 16px !important;
            border: 1px solid var(--yc-border) !important;
            background: #ffffff !important;
            color: var(--yc-text) !important;
            padding-left: 1rem !important;
            box-shadow: none !important;
        }

        .stTextInput > div > div > input:focus {
            border-color: rgba(255, 0, 51, 0.45) !important;
            box-shadow: 0 0 0 3px rgba(255, 0, 51, 0.08) !important;
        }

        .stButton button,
        .stDownloadButton button {
            min-height: 48px;
            border-radius: 999px;
            border: 1px solid var(--yc-red) !important;
            background: var(--yc-red) !important;
            color: #ffffff !important;
            font-weight: 700;
            box-shadow: none !important;
        }

        .stButton button:hover,
        .stDownloadButton button:hover {
            background: var(--yc-red-deep) !important;
            border-color: var(--yc-red-deep) !important;
        }

        .stButton button:disabled {
            background: #d9d9d9 !important;
            border-color: #d9d9d9 !important;
            color: #777777 !important;
        }

        .stChatMessage {
            background: var(--yc-surface);
            border: 1px solid var(--yc-border);
            border-radius: 20px;
            box-shadow: none;
        }

        [data-testid="stBottomBlockContainer"] {
            background:
                linear-gradient(180deg, rgba(249, 249, 249, 0), rgba(249, 249, 249, 0.94) 28%, rgba(249, 249, 249, 1) 100%);
            padding-top: 0.75rem;
        }

        [data-testid="stChatInput"] {
            background: var(--yc-surface);
            border: 1px solid var(--yc-border);
            border-radius: 16px;
            box-shadow: var(--yc-shadow);
            padding: 0.15rem 0.3rem 0.15rem 0.8rem;
        }

        [data-testid="stChatInput"] textarea {
            background: #ffffff !important;
            color: var(--yc-text) !important;
            min-height: 24px !important;
            line-height: 1.45 !important;
            padding-top: 0.72rem !important;
            padding-bottom: 0.72rem !important;
        }

        [data-testid="stChatInput"]:focus-within {
            border-color: rgba(255, 0, 51, 0.45);
            box-shadow: 0 0 0 3px rgba(255, 0, 51, 0.08);
        }

        [data-testid="stChatInput"] button {
            width: 40px;
            height: 40px;
            min-height: 40px;
            border-radius: 999px;
            border: 1px solid var(--yc-red) !important;
            background: var(--yc-red) !important;
            color: #ffffff !important;
        }

        [data-testid="stChatInput"] button:hover {
            background: var(--yc-red-deep) !important;
            border-color: var(--yc-red-deep) !important;
        }

        .yc-chat-section {
            margin-top: 1.2rem;
            margin-bottom: 0.75rem;
        }

        .yc-source-card {
            margin-top: 0.55rem;
            padding: 0.8rem 0.9rem;
            background: #fff7f8;
            border: 1px solid #ffd3db;
            border-radius: 16px;
        }

        .yc-source-time {
            color: var(--yc-red-deep);
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin-bottom: 0.22rem;
        }

        @media (max-width: 900px) {
            .block-container {
                padding-top: 1rem;
            }

            .yc-title {
                font-size: 2rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> dict:
    """Collect the app settings in the sidebar."""
    st.sidebar.markdown("### Settings")
    model_preset = st.sidebar.selectbox("Groq GPT OSS preset", DEFAULT_LLM_MODELS, index=0)
    llm_model = st.sidebar.text_input("Groq model id", value=model_preset)
    vector_store_kind = st.sidebar.selectbox(
        "Vector store",
        options=SUPPORTED_VECTOR_STORES,
        index=SUPPORTED_VECTOR_STORES.index(DEFAULT_VECTOR_STORE)
        if DEFAULT_VECTOR_STORE in SUPPORTED_VECTOR_STORES
        else 0,
    )
    embedding_model = st.sidebar.text_input("Embedding model", value=DEFAULT_EMBEDDING_MODEL)
    temperature = st.sidebar.slider("Temperature", 0.0, 1.0, DEFAULT_TEMPERATURE, 0.05)
    chunk_size = st.sidebar.slider("Chunk size", 400, 1600, DEFAULT_CHUNK_SIZE, 50)
    chunk_overlap = st.sidebar.slider("Chunk overlap", 50, 300, DEFAULT_CHUNK_OVERLAP, 25)
    top_k = st.sidebar.slider("Retrieved chunks", 2, 8, DEFAULT_TOP_K, 1)

    return {
        "llm_model": llm_model.strip(),
        "vector_store_kind": vector_store_kind,
        "embedding_model": embedding_model.strip(),
        "temperature": temperature,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "top_k": top_k,
    }


def render_main_header(active_entry) -> None:
    """Render the simplified top section."""
    subtitle = (
        "Paste a YouTube link, build the transcript workspace, and ask questions with source-backed answers."
    )
    if active_entry:
        metadata = active_entry["knowledge_base"].metadata
        subtitle = (
            f"Active video: {metadata.title} by {metadata.author}. "
            "Ask anything about the transcript below."
        )

    st.markdown(
        f"""
        <div class="yc-header">
            <div class="yc-brand">
                <span class="yc-brand-mark">YT</span>
                <span>YouTube Chat</span>
            </div>
            <h1 class="yc-title">Ask questions about a YouTube video.</h1>
            <div class="yc-subtitle">{escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_active_video_card(active_entry) -> None:
    """Show only the core active video details."""
    if not active_entry:
        return

    knowledge_base = active_entry["knowledge_base"]
    metadata = knowledge_base.metadata

    st.markdown(
        f"""
        <div class="yc-status-card">
            <div class="yc-status-label">Current video</div>
            <div class="yc-status-title">{escape(truncate_text(metadata.title, 90))}</div>
            <div class="yc-status-meta">
                {escape(metadata.author)} | {escape(metadata.length_label)} | {escape(knowledge_base.transcript_language)}
            </div>
            <div class="yc-badges">
                <span class="yc-badge">{escape(knowledge_base.vector_store_kind.upper())}</span>
                <span class="yc-badge">{knowledge_base.chunk_count} chunks</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_prompt_pills(is_ready: bool) -> str | None:
    """Render a few compact suggested prompts."""
    st.markdown(
        """
        <div class="yc-chat-section">
            <div class="yc-section-label">Quick prompts</div>
            <div class="yc-section-copy">Pick one to start faster.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    columns = st.columns(len(PROMPT_PRESETS), gap="small")
    selected_prompt = None
    for index, ((label, prompt), column) in enumerate(zip(PROMPT_PRESETS, columns)):
        if column.button(
            label,
            key=f"prompt-pill-{index}",
            use_container_width=True,
            disabled=not is_ready,
        ):
            selected_prompt = prompt
    return selected_prompt


def render_empty_chat_state() -> None:
    """Show a minimal empty state before a link is processed."""
    st.markdown(
        """
        <div class="yc-empty-card">
            <div class="yc-section-label">Get started</div>
            <div class="yc-section-title">Build a video workspace first</div>
            <div class="yc-section-copy">
                Paste a YouTube link above, click build, then ask questions about the transcript.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_assistant_message(content: str, sources: list[SourceSnippet]) -> None:
    """Display the assistant response followed by compact source cards."""
    st.markdown(content)
    if not sources:
        return

    st.markdown("<div class='yc-source-label'>Sources</div>", unsafe_allow_html=True)
    for source in sources:
        st.markdown(
            f"""
            <div class="yc-source-card">
                <div class="yc-source-time">{escape(source.timestamp)}</div>
                <div class="yc-source-copy">{escape(source.preview)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
