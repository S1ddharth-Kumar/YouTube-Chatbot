"""UI helpers for the VidChat Streamlit app.

A cohesive, refined dark theme built around a violet signature accent.
Keeps the same public function signatures so app.py remains unchanged.
"""

from __future__ import annotations

import functools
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
    ("Summarize", "Summarize this video's key takeaways"),
    ("Key points", "Extract the key bullet points from this video"),
    ("Explain simply", "Explain this video simply for a beginner"),
    ("Action items", "What are the actionable takeaways from this video?"),
]

GLASS_CARD_OPEN = '<div class="vc-glass">'
GLASS_CARD_CLOSE = "</div>"

BRAND_ACCENT = "#7c6cff"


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


@functools.cache
def brand_gradient_svg() -> str:
    """Return a small inline SVG gradient so colors stay in one place."""
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="0" height="0">'
        '<linearGradient id="vc-grad" x1="0%" y1="0%" x2="100%" y2="100%">'
        f'<stop offset="0%" stop-color="{BRAND_ACCENT}"/>'
        '<stop offset="100%" stop-color="#a78bfa"/>'
        "</linearGradient></svg>"
    )


def inject_app_styles() -> None:
    """Apply the editorial dark theme across the whole app."""
    svg = brand_gradient_svg()
    st.markdown(svg, unsafe_allow_html=True)
    css = """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');
        @import url('https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.0/css/all.min.css');

        :root {
            --vc-accent: #7c6cff;
            --vc-accent-2: #a78bfa;
            --vc-bg-0: #0b0c14;
            --vc-bg-1: #12141f;
            --vc-ink: #f3f2f8;
            --vc-mute: rgba(233,232,244,0.55);
            --vc-faint: rgba(233,232,244,0.32);
            --vc-line: rgba(255,255,255,0.08);
            --vc-glass: rgba(23,25,40,0.62);
            /* spacing scale */
            --vc-space-xs: 6px;
            --vc-space-sm: 12px;
            --vc-space-md: 18px;
            --vc-space-lg: 24px;
            --vc-space-xl: 32px;
            --vc-radius-sm: 10px;
            --vc-radius-md: 14px;
            --vc-radius-lg: 20px;
        }

        .stApp, [data-testid="stApp"], [data-testid="stHeader"] {
            background: transparent !important;
            background: none !important;
        }

        html, body, .stApp,
        [data-testid="stAppViewContainer"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            background:
                radial-gradient(1200px 600px at 15% -5%, rgba(124,108,255,0.18), transparent 60%),
                radial-gradient(900px 500px at 95% 10%, rgba(167,139,250,0.12), transparent 55%),
                linear-gradient(180deg, var(--vc-bg-0), var(--vc-bg-1)) !important;
        }

        [data-testid="stHeader"] { background: transparent !important; }
        [data-testid="toolbar"] { display: none; }

        .block-container {
            max-width: 720px;
            padding-top: 3rem;
            padding-bottom: 7rem;
        }

        #MainMenu, footer { visibility: hidden; }

        /* -------- readable text ---------- */
        .stMarkdown, [data-testid="stMarkdownContainer"],
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li,
        [data-testid="stMarkdownContainer"] strong,
        [data-testid="stMarkdownContainer"] em,
        [data-testid="stMarkdownContainer"] blockquote,
        [data-testid="stMarkdownContainer"] code {
            color: var(--vc-ink) !important;
        }
        [data-testid="stMarkdownContainer"] a { color: var(--vc-accent-2) !important; }
        [data-testid="stMarkdownContainer"] code {
            background: rgba(124,108,255,0.16);
            border: 1px solid rgba(124,108,255,0.25);
            border-radius: 6px;
            padding: 1px 6px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.85em;
        }

        /* -------- header ---------- */
        .vc-header { text-align: center; margin-bottom: 30px; animation: vc-rise 0.7s ease both; }
        .vc-title {
            font-size: clamp(2.2rem, 6vw, 3.2rem);
            font-weight: 800;
            letter-spacing: -0.03em;
            line-height: 1.05;
            color: #fff;
            margin: 0;
            background: linear-gradient(180deg, #fff 20%, rgba(255,255,255,0.6));
            -webkit-background-clip: text;
            background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .vc-title em {
            font-style: normal;
            background: linear-gradient(90deg, var(--vc-accent), var(--vc-accent-2));
            -webkit-background-clip: text;
            background-clip: text;
            -webkit-text-fill-color: transparent;
            filter: drop-shadow(0 0 18px rgba(124,108,255,0.5));
        }
        .vc-subtitle {
            color: var(--vc-mute);
            margin-top: 14px;
            font-weight: 400;
            font-size: 0.98rem;
            max-width: 520px;
            margin-left: auto; margin-right: auto;
            animation: vc-rise 0.7s ease 0.15s both;
        }

        @keyframes vc-rise {
            from { opacity: 0; transform: translateY(14px); }
            to { opacity: 1; transform: translateY(0); }
        }

        /* -------- glass card ---------- */
        .vc-glass {
            background: var(--vc-glass);
            backdrop-filter: blur(22px);
            -webkit-backdrop-filter: blur(22px);
            border: 1px solid var(--vc-line);
            border-radius: 20px;
            padding: 22px 24px;
            margin-bottom: 22px;
            box-shadow: 0 24px 60px rgba(0,0,0,0.35);
            animation: vc-rise 0.6s ease 0.05s both;
        }

        .vc-label {
            display: block;
            font-size: 11px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.12em;
            color: var(--vc-faint);
            margin-bottom: 10px;
        }

        /* ---------- form row (input + button side by side) ---------- */
        .vc-form-row {
            display: flex;
            gap: 12px;
            align-items: flex-end;
        }
        .vc-form-row > div:first-child { flex: 1; min-width: 0; }
        .vc-form-row > div:last-child { width: 160px; flex-shrink: 0; }
        .vc-form-row [data-testid="stTextInput"] { margin-bottom: 0 !important; }
        .vc-form-row [data-testid="stFormSubmitButton"] { margin-bottom: 0 !important; }

        /* ---------- inputs ---------- */
        [data-testid="stTextInput"] input,
        [data-testid="stTextArea"] textarea {
            background: rgba(10,11,18,0.6) !important;
            border: 1px solid var(--vc-line) !important;
            border-radius: 14px !important;
            color: var(--vc-ink) !important;
            font-size: 14.5px !important;
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            padding: 12px 16px !important;
            transition: border-color 0.2s ease;
        }
        [data-testid="stTextInput"] input::placeholder,
        [data-testid="stTextArea"] textarea::placeholder { color: var(--vc-faint) !important; }
        [data-testid="stTextInput"] input:focus,
        [data-testid="stTextArea"] textarea:focus {
            border-color: rgba(124,108,255,0.6) !important;
            box-shadow: 0 0 0 3px rgba(124,108,255,0.15) !important;
        }

        /* ---------- primary button (Build) ---------- */
        [data-testid="stButton"] button {
            width: 100%;
            min-height: 52px;
            border-radius: 14px !important;
            border: none !important;
            background: linear-gradient(135deg, var(--vc-accent), var(--vc-accent-2)) !important;
            color: #fff !important;
            font-weight: 600;
            font-size: 15px;
            box-shadow: 0 14px 34px rgba(124,108,255,0.35);
            transition: transform 0.15s ease, box-shadow 0.15s ease, filter 0.15s ease;
        }
        [data-testid="stButton"] button:hover {
            filter: brightness(1.08);
            transform: translateY(-1px);
            box-shadow: 0 18px 40px rgba(124,108,255,0.45);
        }
        [data-testid="stButton"] button:disabled { opacity: 0.45 !important; }

        /* ---------- prompt pills ---------- */
        .vc-pills-container { margin-bottom: 18px; }
        .vc-pills-container .vc-label { margin-bottom: 12px; }
        [data-testid="column"]:has([data-testid^="stButton"]) {
            min-width: 140px;
            flex: 1 1 140px;
        }
        [data-testid="column"] [data-testid="stButton"] button {
            min-height: 40px;
            border-radius: 12px !important;
            border: 1px solid var(--vc-line) !important;
            background: rgba(255,255,255,0.04) !important;
            color: var(--vc-ink) !important;
            font-weight: 500;
            font-size: 13px;
            padding: 10px 16px;
            animation: vc-rise 0.5s ease both;
            animation-delay: 0.2s;
            transition: all 0.2s ease;
            white-space: nowrap;
        }
        [data-testid="column"] [data-testid="stButton"] button:nth-child(1) { animation-delay: 0.2s; }
        [data-testid="column"] [data-testid="stButton"] button:nth-child(2) { animation-delay: 0.28s; }
        [data-testid="column"] [data-testid="stButton"] button:nth-child(3) { animation-delay: 0.36s; }
        [data-testid="column"] [data-testid="stButton"] button:nth-child(4) { animation-delay: 0.44s; }
        [data-testid="column"] [data-testid="stButton"] button:hover {
            background: rgba(124,108,255,0.16) !important;
            border-color: rgba(124,108,255,0.45) !important;
            color: #fff !important;
        }
        [data-testid="column"] [data-testid="stButton"] button:disabled { opacity: 0.35 !important; }

        /* ---------- active video card ---------- */
        .vc-status-title { margin: 4px 0 6px; font-size: 1.15rem; font-weight: 700; color: #fff; line-height: 1.3; }
        .vc-status-meta { color: var(--vc-mute); font-size: 13px; }
        .vc-badges { display: flex; gap: 7px; flex-wrap: wrap; margin-top: 14px; }
        .vc-badge-chip {
            border-radius: 999px;
            padding: 4px 12px;
            font-size: 11px;
            font-weight: 600;
            color: var(--vc-accent-2);
            background: rgba(124,108,255,0.10);
            border: 1px solid rgba(124,108,255,0.28);
        }

        /* ---------- empty state ---------- */
        .vc-em-icon {
            width: 46px; height: 46px; border-radius: 14px;
            display: flex; align-items: center; justify-content: center;
            background: linear-gradient(135deg, var(--vc-accent), var(--vc-accent-2));
            color: #fff; font-size: 18px; margin-bottom: 16px;
        }
        .vc-em-title { color: #fff; font-size: 1.1rem; font-weight: 700; margin: 0 0 6px; }
        .vc-em-copy { color: var(--vc-mute); font-size: 13.5px; margin: 0; line-height: 1.55; }
        .vc-note { text-align: center; color: var(--vc-faint); font-size: 12.5px; margin-top: 26px; }
        .vc-note i { margin-right: 7px; color: var(--vc-accent-2); }

        /* ---------- chat ---------- */
        [data-testid="stChatMessage"] {
            background: rgba(20,22,38,0.6);
            backdrop-filter: blur(18px);
            border: 1px solid var(--vc-line);
            border-radius: 16px;
            padding: 13px 16px;
            margin-bottom: 12px;
            color: var(--vc-ink);
            animation: vc-rise 0.4s ease both;
        }
        [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-st-user"]) {
            background: rgba(124,108,255,0.08);
            border-color: rgba(124,108,255,0.20);
        }
        [data-testid="stChatMessage"] [data-testid="chatAvatarIcon"] {
            border-radius: 10px;
            background: linear-gradient(135deg, var(--vc-accent), var(--vc-accent-2)) !important;
        }

        [data-testid="stChatInput"] {
            background: rgba(20,22,38,0.75);
            backdrop-filter: blur(22px);
            border: 1px solid var(--vc-line);
            border-radius: 16px;
            max-width: 720px;
            margin: 0 auto;
            box-shadow: 0 18px 44px rgba(0,0,0,0.45);
        }
        [data-testid="stChatInput"] textarea { color: var(--vc-ink) !important; }
        [data-testid="stChatInput"] textarea::placeholder { color: var(--vc-faint) !important; }
        [data-testid="stChatInput"] button {
            border-radius: 999px !important;
            border: none !important;
            background: linear-gradient(135deg, var(--vc-accent), var(--vc-accent-2)) !important;
            color: #fff !important;
        }

        /* ---------- sources ---------- */
        .vc-source-label {
            color: var(--vc-faint);
            font-size: 11px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.14em;
            margin: 16px 0 8px;
            display: flex; align-items: center; gap: 8px;
        }
        .vc-source-label::after {
            content: ""; height: 1px; flex: 1;
            background: var(--vc-line);
        }
        .vc-source-card {
            margin-bottom: 10px;
            padding: 11px 14px 11px 18px;
            background: rgba(124,108,255,0.06);
            border: 1px solid rgba(124,108,255,0.22);
            border-left: 3px solid var(--vc-accent);
            border-radius: 12px;
        }
        .vc-source-time {
            color: var(--vc-accent-2);
            font-family: 'JetBrains Mono', monospace;
            font-size: 10.5px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin-bottom: 3px;
        }
        .vc-source-copy {
            font-size: 13px; line-height: 1.6;
            color: rgba(233,235,244,0.86);
        }

        [data-testid="stForm"] { background: transparent; border: none; }
        .stSpinner > div { border-top-color: var(--vc-accent) !important; }
        [data-testid="stAlert"] { border-radius: 14px; background: rgba(124,108,255,0.08); }
        [data-testid="stStatusWidget"] {
            background: rgba(20,22,38,0.6);
            border: 1px solid var(--vc-line);
            border-radius: 14px;
        }
        </style>
        """
    st.markdown(css, unsafe_allow_html=True)


def render_landing_header(active_entry) -> None:
    """Render the YouTube Chat wordmark and contextual subtitle."""
    subtitle = (
        "Turn any YouTube video into an answerable, grounded knowledge base"
        if not active_entry
        else (
            f"Active video: <b>{escape(truncate_text(active_entry['knowledge_base'].metadata.title, 58))}</b>"
            " — ask anything about the transcript below."
        )
    )
    st.markdown(
        f"""
        <div class="vc-header">
            <h1 class="vc-title">YouTube <em>Chat</em></h1>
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
            <div class="vc-status-title">{escape(truncate_text(metadata.title, 96))}</div>
            <div class="vc-status-meta">
                {escape(metadata.author)} &nbsp;·&nbsp; {escape(metadata.length_label)}
                &nbsp;·&nbsp; {escape(knowledge_base.transcript_language)}
            </div>
            <div class="vc-badges">
                <span class="vc-badge-chip">{escape(knowledge_base.vector_store_kind.upper())}</span>
                <span class="vc-badge-chip">{escape(knowledge_base.chunking_strategy.title())} chunks</span>
                <span class="vc-badge-chip">{knowledge_base.chunk_count} chunks</span>
            </div>
        {GLASS_CARD_CLOSE}
        """,
        unsafe_allow_html=True,
    )


def render_empty_state() -> None:
    """Show a friendly getting-started block before any video is built."""
    st.markdown(
        f"""
        {GLASS_CARD_OPEN}
            <div class="vc-em-icon"><i class="fa-solid fa-play"></i></div>
            <div class="vc-em-title">Build a video workspace first</div>
            <div class="vc-em-copy">
                Paste a YouTube link above, click <b>Build</b>, then ask anything
                about the transcript.
            </div>
        {GLASS_CARD_CLOSE}
        """,
        unsafe_allow_html=True,
    )


def render_prompt_pills(key_prefix: str, is_ready: bool = True) -> str | None:
    """Render the suggested prompts; return the clicked prompt text.

    Uses a flex container with wrapping for responsive layout.
    """
    st.markdown(
        '<div class="vc-pills-container"><div class="vc-label" style="margin-bottom:12px;">Suggested prompts</div></div>',
        unsafe_allow_html=True,
    )
    selected = None
    # Use 2 rows of 2 for better responsiveness on narrow screens
    row1 = st.columns(2, gap="small")
    row2 = st.columns(2, gap="small")
    all_cols = list(row1) + list(row2)
    for index, ((label, prompt), column) in enumerate(zip(PROMPT_PRESETS, all_cols)):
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
        st.markdown(
            '<div class="vc-source-label">Sources</div>',
            unsafe_allow_html=True,
        )
        for source in sources:
            st.markdown(
                f"""
                <div class="vc-source-card">
                    <div class="vc-source-time"><i class="fa-regular fa-clock"></i> {escape(source.timestamp)}</div>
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