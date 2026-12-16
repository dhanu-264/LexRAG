
import sys
import logging
import re
import html
from pathlib import Path
from typing import Any

# =====================================================
# 1. PROJECT PATH
# =====================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st

from src.config import load_config
from src.generation.answer import answer
from src.logging_setup import setup_logging
from src.retrieval import bm25
from src.retrieval.hybrid import retrieve
from src.schemas import NOT_FOUND


# =====================================================
# 2. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="LexRAG | RBI Regulatory Intelligence",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 3. CUSTOM CSS
# =====================================================

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
    background: #f5f7fb;
    color: #172b42;
}

.block-container {
    max-width: 1100px;
    padding-top: 2rem;
    padding-bottom: 5rem;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #071526, #0c223d);
}

[data-testid="stSidebar"] * {
    color: #e2e8f0;
}

[data-testid="stSidebar"] hr {
    border-color: rgba(255,255,255,0.15);
}

.sidebar-brand {
    font-size: 1.55rem;
    font-weight: 800;
    color: white;
}

.sidebar-sub {
    font-size: 0.72rem;
    letter-spacing: 0.12em;
    color: #d9a74a;
    font-weight: 700;
}

.meta-card {
    background: rgba(255,255,255,0.07);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 10px;
    padding: 12px;
    margin-bottom: 9px;
}

.meta-label {
    color: #94a3b8;
    font-size: 0.7rem;
    text-transform: uppercase;
}

.meta-value {
    color: white;
    font-size: 0.85rem;
    font-weight: 600;
    word-break: break-word;
}

.hero {
    background: linear-gradient(125deg, #071526, #0f2f52, #11647a);
    padding: 35px;
    border-radius: 18px;
    margin-bottom: 25px;
}

.hero-badge {
    color: #f3d28c;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
}

.hero h1 {
    color: white !important;
    font-size: 2.5rem;
    margin: 12px 0;
}

.hero p {
    color: #dbeafe !important;
    font-size: 1rem;
    max-width: 720px;
    line-height: 1.6;
}

.section-heading {
    font-size: 1.4rem;
    font-weight: 700;
    color: #0c223d;
}

.section-sub {
    color: #64748b;
    margin-bottom: 15px;
}

.notice {
    background: white;
    border: 1px solid #dbe5f0;
    border-left: 4px solid #14919b;
    border-radius: 10px;
    padding: 13px;
    color: #334155;
    margin-bottom: 20px;
}

.stMain .stButton button {
    background: white;
    color: #0c223d;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    min-height: 48px;
    font-weight: 600;
}

.stMain .stButton button:hover {
    border-color: #14919b;
    color: #0f766e;
}

div[data-testid="stChatMessage"] {
    background: white;
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 18px;
    margin-bottom: 12px;
}

div[data-testid="stChatMessage"] p,
div[data-testid="stChatMessage"] li {
    color: #172b42;
    line-height: 1.65;
}

.answer-header {
    font-weight: 700;
    font-size: 1.05rem;
    color: #0c223d;
    padding-bottom: 10px;
    border-bottom: 1px solid #e2e8f0;
    margin-bottom: 12px;
}

.verified-badge {
    display: inline-block;
    background: #ecfdf5;
    color: #047857;
    border: 1px solid #a7f3d0;
    border-radius: 30px;
    padding: 4px 10px;
    font-size: 0.76rem;
    font-weight: 600;
}

.notice-badge {
    display: inline-block;
    background: #fffbeb;
    color: #92400e;
    border: 1px solid #fde68a;
    border-radius: 30px;
    padding: 4px 10px;
    font-size: 0.76rem;
    font-weight: 600;
}

div[data-testid="stExpander"] {
    background: white;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
}

[data-testid="stChatInput"] {
    background: white;
    border-radius: 12px;
}

[data-testid="stChatInput"] textarea {
    color: #172b42 !important;
}

.footer {
    text-align: center;
    color: #64748b;
    font-size: 0.8rem;
    padding: 20px;
}

</style>
"""


# =====================================================
# 4. BACKEND INITIALIZATION
# =====================================================

@st.cache_resource
def initialize_backend() -> dict[str, Any]:

    setup_logging()

    config_path = ROOT_DIR / "config.yaml"

    cfg = load_config(str(config_path))

    bm25.configure(cfg)

    # Match the model warm-up performed by the CLI.
    # This initializes retrieval models before the first question.
    retrieve("warm up", cfg)

    return cfg


# =====================================================
# 5. SESSION STATE
# =====================================================

def initialize_session():

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None


# =====================================================
# 6. SOURCE DISPLAY
# =====================================================

def display_sources(sources, message_id):

    if not sources:
        return

    st.markdown("#### 📚 Supporting RBI Sources")

    for index, source in enumerate(sources):

        circular = source.get("circular_no", "RBI document")
        page = source.get("page", "N/A")
        title = source.get("title", "Untitled document")
        snippet = source.get("snippet", "")
        url = source.get("url", "")

        with st.expander(
            f"📄 {circular}  •  Page {page}"
        ):

            st.markdown(f"**Document:** {title}")

            st.markdown("**Relevant passage:**")

            if snippet:
                st.markdown(f"> {snippet}")
            else:
                st.caption("No passage preview available.")

            if url.startswith(("https://", "http://")):

                st.link_button(
                    "Open official RBI source ↗",
                    url,
                    key=f"source_{message_id}_{index}"
                )


# =====================================================
# 7. ANSWER STATUS HANDLING
# =====================================================

def classify_response(message):

    content = (message.get("content") or "").strip()

    sources = message.get("sources") or []

    found = message.get("found")

    # Sources take priority for displaying references.
    if sources:
        return "supported"

    # Explicit NOT_FOUND from the backend.
    if content == NOT_FOUND:
        return "not_found"

    # Backend says it found an answer but has no sources.
    if found is True:
        return "citation_problem"

    # Citations exist in the answer but no validated source list.
    citation_pattern = r"\[[^\[\]]+,\s*p\.\s*\d+\]"

    if re.search(citation_pattern, content):
        return "citation_problem"

    # Genuine backend refusal.
    if found is False:
        return "not_found"

    return "unknown"


# =====================================================
# 8. RENDER ASSISTANT MESSAGE
# =====================================================

def render_assistant_content(message, message_id):

    content = message.get("content") or "No response available."

    sources = message.get("sources") or []

    status = classify_response(message)

    st.markdown(
        '<div class="answer-header">Regulatory Answer</div>',
        unsafe_allow_html=True
    )

    # Always show the backend answer.
    st.markdown(content)

    # Display source references whenever returned.
    if sources:

        st.markdown(
            f'<span class="verified-badge">'
            f'✓ {len(sources)} validated source references'
            f'</span>',
            unsafe_allow_html=True
        )

        display_sources(sources, message_id)

    elif status == "not_found":

        st.info(
            "This question could not be answered from the "
            "currently indexed RBI documents."
        )

    elif status == "citation_problem":

        st.warning(
            "The backend generated an answer, but it did not "
            "return validated source references. Treat the "
            "answer as unverified."
        )

    else:

        st.warning(
            "The backend did not return supporting source "
            "references. Please inspect the diagnostic details."
        )

    latency = message.get("latency_ms")

    if latency is not None:

        mode = html.escape(str(message.get("mode", "N/A")))

        st.caption(
            f"Response time: {latency} ms  |  Retrieval: {mode}"
        )

    # Diagnostic information helps identify backend issues.
    if message.get("diagnostics"):

        with st.expander("Technical response diagnostics"):

            st.json(message["diagnostics"])


# =====================================================
# 9. SIDEBAR
# =====================================================

def render_sidebar(cfg):

    generation = cfg.get("generation", {})
    retrieval = cfg.get("retrieval", {})

    with st.sidebar:

        st.markdown(
            '<div class="sidebar-brand">⚖️ LexRAG</div>'
            '<div class="sidebar-sub">RBI REGULATORY INTELLIGENCE</div>',
            unsafe_allow_html=True
        )

        st.divider()

        st.markdown("### System status")

        st.success("Backend initialized")

        details = [
            ("LLM Provider", generation.get("provider", "N/A")),
            ("LLM Model", generation.get("model", "N/A")),
            ("Retrieval Mode", retrieval.get("mode", "N/A"))
        ]

        for label, value in details:

            st.markdown(
                f'<div class="meta-card">'
                f'<div class="meta-label">{html.escape(str(label))}</div>'
                f'<div class="meta-value">{html.escape(str(value))}</div>'
                f'</div>',
                unsafe_allow_html=True
            )

        st.divider()

        st.markdown("### Knowledge base")

        st.markdown(
            '<div class="meta-card">'
            '<div class="meta-value">📘 RBI KYC Directions, 2025</div>'
            '<div class="meta-label">Indexed documents: 1</div>'
            '</div>',
            unsafe_allow_html=True
        )

        st.divider()

        if st.button(
            "＋ New conversation",
            use_container_width=True
        ):

            st.session_state.messages = []
            st.session_state.pending_question = None
            st.rerun()

        st.divider()

        st.caption("Powered by Groq")
        st.caption("Vector database: Qdrant")
        st.caption("Embeddings: BGE")


# =====================================================
# 10. HEADER
# =====================================================

def render_header():

    st.markdown(
        '<div class="hero">'
        '<div class="hero-badge">'
        'RESERVE BANK OF INDIA • REGULATORY RESEARCH'
        '</div>'
        '<h1>⚖️ LexRAG</h1>'
        '<p>Your AI-powered RBI regulatory research assistant. '
        'Search regulatory documents and get precise answers '
        'backed by source references.</p>'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-heading">'
        'Ask your RBI regulatory question'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-sub">'
        'Enter a question below. LexRAG retrieves relevant passages '
        'from indexed RBI documents and generates a cited answer.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="notice">'
        'ℹ️ Answers are based on indexed documents. '
        'Always refer to official RBI publications for authoritative guidance.'
        '</div>',
        unsafe_allow_html=True
    )


# =====================================================
# 11. SUGGESTED QUESTIONS
# =====================================================

def render_suggested_questions():

    st.markdown("**Suggested questions**")

    col1, col2 = st.columns(2)

    with col1:

        if st.button(
            "📋 What are the KYC requirements?",
            use_container_width=True
        ):

            st.session_state.pending_question = (
                "What are the KYC requirements for customer identification?"
            )

    with col2:

        if st.button(
            "🎥 What is Video KYC?",
            use_container_width=True
        ):

            st.session_state.pending_question = (
                "What are the requirements for Video Customer Identification Process?"
            )


# =====================================================
# 12. CHAT HISTORY
# =====================================================

def render_chat_history():

    for index, message in enumerate(st.session_state.messages):

        if message["role"] == "user":

            with st.chat_message("user"):
                st.markdown(message.get("content", ""))

        elif message["role"] == "assistant":

            with st.chat_message("assistant"):

                render_assistant_content(
                    message,
                    f"history_{index}"
                )


# =====================================================
# 13. PROCESS USER QUESTION
# =====================================================

def handle_question(question, cfg):

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        try:

            with st.spinner(
                "Searching RBI documents and generating your answer..."
            ):

                # Match the exact filter arguments used by the CLI.
                result = answer(
                    question,
                    cfg,
                    {
                        "date_from": None,
                        "date_to": None
                    }
                )

            assistant_message = {
                "role": "assistant",
                "content": result.get("answer") or "No response was returned.",
                "sources": result.get("sources") or [],
                "found": result.get("found"),
                "latency_ms": result.get("latency_ms"),
                "mode": result.get("mode", "N/A"),
                "diagnostics": {
                    "found": result.get("found"),
                    "source_count": len(result.get("sources") or []),
                    "answer_is_not_found": (
                        result.get("answer") == NOT_FOUND
                    ),
                    "result_keys": list(result.keys())
                }
            }

            # Render actual result without hiding it.
            render_assistant_content(
                assistant_message,
                f"current_{len(st.session_state.messages)}"
            )

            st.session_state.messages.append(assistant_message)

        except Exception as error:

            logging.exception("LexRAG generation failed")

            st.error("Unable to generate an answer.")

            st.exception(error)

            st.session_state.messages.append({
                "role": "assistant",
                "content": "An error occurred while generating the answer.",
                "sources": [],
                "found": None
            })


# =====================================================
# 14. FOOTER
# =====================================================

def render_footer():

    st.divider()

    st.markdown(
        '<div class="footer">'
        'LexRAG • RBI Regulatory Intelligence • '
        'Groq + Qdrant + Hybrid Retrieval'
        '</div>',
        unsafe_allow_html=True
    )


# =====================================================
# 15. MAIN APPLICATION
# =====================================================

def main():

    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    try:

        cfg = initialize_backend()

    except Exception as error:

        st.error("LexRAG backend initialization failed.")

        st.exception(error)

        st.stop()

    initialize_session()

    render_sidebar(cfg)

    render_header()

    render_suggested_questions()

    render_chat_history()

    question = st.chat_input(
        "Ask anything about indexed RBI regulations..."
    )

    if question is None:

        question = st.session_state.pending_question

    st.session_state.pending_question = None

    if question and question.strip():

        handle_question(question.strip(), cfg)

    render_footer()


if __name__ == "__main__":
    main()
