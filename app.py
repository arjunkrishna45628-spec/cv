"""Streamlit UI for the Personal AI Chatbot powered by RAG and Groq."""

from __future__ import annotations

import os
from pathlib import Path
import time
import uuid

from dotenv import load_dotenv
from groq import Groq
import streamlit as st

from rag import (
    CVVectorIndex,
    DEFAULT_PDF_PATH,
    DEFAULT_TEXT_PATH,
    LoadedCV,
    build_rag_prompt,
    chunk_cv_text,
    format_retrieval_preview,
    load_local_cv,
    load_uploaded_cv,
)

APP_DIR = Path(__file__).resolve().parent
load_dotenv(APP_DIR / ".env", override=True)

DEFAULT_MODEL_OPTIONS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]
CUSTOM_MODEL_LABEL = "Custom model ID"
_NON_CHAT_KEYWORDS = ("whisper", "orpheus", "guard", "tts", "stt", "embed")
SUGGESTIONS = {
    ":material/person: Who is this?": "Give me a short introduction based on the CV.",
    ":material/school: Education": "What is their current education and expected graduation year?",
    ":material/code: Skills": "What programming, data analysis, and soft skills are listed?",
    ":material/translate: Languages": "Which languages do they speak?",
    ":material/mail: Contact": "How can I contact them?",
}

st.set_page_config(
    page_title="Personal AI Chatbot",
    page_icon=":material/chat:",
    layout="centered",
)


@st.cache_data(ttl=3600, show_spinner=False)
def _list_groq_chat_models(api_key: str) -> list[str]:
    client = Groq(api_key=api_key)
    models = client.models.list()
    chat_ids = sorted(
        m.id
        for m in models.data
        if not any(kw in m.id.lower() for kw in _NON_CHAT_KEYWORDS)
    )
    # Keep preferred flagship models at the top when present.
    preferred = [m for m in DEFAULT_MODEL_OPTIONS if m in chat_ids]
    others = [m for m in chat_ids if m not in preferred]
    return preferred + others


def _get_model_options(api_key: str) -> list[str]:
    if api_key:
        try:
            live = _list_groq_chat_models(api_key)
            if live:
                return [*live, CUSTOM_MODEL_LABEL]
        except Exception:
            pass
    return [*DEFAULT_MODEL_OPTIONS, CUSTOM_MODEL_LABEL]


def _get_default_api_key() -> str:
    env_key = os.getenv("GROQ_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        secret_val = st.secrets.get("GROQ_API_KEY", "")
        return str(secret_val).strip()
    except Exception:
        return ""


@st.cache_resource(show_spinner=False)
def _build_local_index(
    pdf_path_str: str,
    pdf_mtime: float,
    text_path_str: str,
    text_mtime: float,
) -> tuple[LoadedCV, CVVectorIndex]:
    _ = (pdf_mtime, text_mtime)  # Used strictly to invalidate cache on file change.
    loaded = load_local_cv(Path(pdf_path_str), Path(text_path_str))
    chunks = chunk_cv_text(loaded.text, loaded.source_name)
    index = CVVectorIndex(chunks)
    return loaded, index


@st.cache_resource(show_spinner=False)
def _build_uploaded_index(filename: str, file_bytes: bytes) -> tuple[LoadedCV, CVVectorIndex]:
    loaded = load_uploaded_cv(filename, file_bytes)
    chunks = chunk_cv_text(loaded.text, loaded.source_name)
    index = CVVectorIndex(chunks)
    return loaded, index


def _stream_groq_answer(api_key: str, model: str, messages: list[dict[str, str]]):
    client = Groq(api_key=api_key)
    stream = client.chat.completions.create(
        model=model,
        messages=messages,  # type: ignore[arg-type]
        temperature=0.2,
        max_tokens=600,
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if delta:
            yield delta


def _clear_chat() -> None:
    st.session_state.messages = []
    st.session_state.active_chat_id = uuid.uuid4().hex


def _format_retrieval_details(retrieved) -> str:
    if not retrieved:
        return "No relevant CV excerpts matched the query."
    parts = [
        f"**{i}. {item.chunk.section}** (score: `{item.score:.2f}`)\n\n{item.chunk.content}"
        for i, item in enumerate(retrieved, start=1)
    ]
    return "\n\n---\n\n".join(parts)


if "messages" not in st.session_state:
    st.session_state.messages = []
if "active_chat_id" not in st.session_state:
    st.session_state.active_chat_id = uuid.uuid4().hex

# Sidebar controls
with st.sidebar:
    st.header("Settings")

    default_key = _get_default_api_key()
    entered_key = st.text_input(
        "Groq API key",
        type="password",
        placeholder="gsk_...",
        help=(
            "Stored only in this browser session. You can also set GROQ_API_KEY in a local "
            ".env file (never commit it to Git)."
        ),
        key="groq_api_key_input",
    )
    active_api_key = entered_key.strip() or default_key

    if active_api_key:
        st.caption(":green[:material/check_circle:] Groq API key ready")
    else:
        st.caption(
            ":orange[:material/info:] No API key set — running in retrieval preview mode"
        )

    model_options = _get_model_options(active_api_key)
    default_model = os.getenv("GROQ_MODEL", DEFAULT_MODEL_OPTIONS[0]).strip()
    default_index = (
        model_options.index(default_model) if default_model in model_options else 0
    )
    selected_model = st.selectbox(
        "Groq model",
        model_options,
        index=default_index,
        key="groq_model_select",
    )
    if selected_model == CUSTOM_MODEL_LABEL:
        model_name = st.text_input(
            "Custom model name",
            value=default_model if default_model in model_options else model_options[0],
            key="groq_custom_model",
        ).strip()
    else:
        model_name = selected_model

    top_k = st.slider(
        "Retrieved chunks",
        min_value=1,
        max_value=6,
        value=3,
        help="Number of CV sections passed to the model for each question.",
        key="top_k_slider",
    )

    st.divider()
    st.subheader("CV source")
    uploaded_file = st.file_uploader(
        "Upload a different CV (optional)",
        type=["pdf", "txt", "md"],
        help="Leave empty to use cv.pdf (or cv_text.md when the PDF is image-based).",
        key="cv_uploader",
    )

    loaded_cv: LoadedCV | None = None
    vector_index: CVVectorIndex | None = None
    cv_load_error: str | None = None

    try:
        if uploaded_file is not None:
            loaded_cv, vector_index = _build_uploaded_index(
                uploaded_file.name, uploaded_file.getvalue()
            )
        else:
            pdf_path = APP_DIR / DEFAULT_PDF_PATH
            text_path = APP_DIR / DEFAULT_TEXT_PATH
            pdf_mtime = pdf_path.stat().st_mtime if pdf_path.exists() else 0.0
            text_mtime = text_path.stat().st_mtime if text_path.exists() else 0.0
            loaded_cv, vector_index = _build_local_index(
                str(pdf_path), pdf_mtime, str(text_path), text_mtime
            )
    except Exception as exc:
        cv_load_error = str(exc)

    if loaded_cv is not None and vector_index is not None:
        st.caption(f"Source: `{loaded_cv.source_name}`")
        st.caption(f"Chunks indexed: `{len(vector_index.chunks)}`")
        st.caption(f"Vector index: `{vector_index.backend}`")
        if loaded_cv.note:
            st.caption(":material/description: Fallback text active (`cv.pdf` is image-based)")
    elif cv_load_error:
        st.error(cv_load_error, title="Could not load CV")

    st.divider()
    st.button(
        "New chat",
        icon=":material/edit_square:",
        width="stretch",
        on_click=_clear_chat,
        key="new_chat_button",
    )

# Main header
st.title("Personal AI chatbot")
st.caption("Ask questions about skills, education, languages, projects, and contact details.")

if loaded_cv is not None and loaded_cv.used_fallback:
    st.info(
        f"Loaded `{loaded_cv.source_name}` because `cv.pdf` is an image-based PDF with no "
        "embedded text layer. You can edit `cv_text.md` anytime to update details or add "
        "your LinkedIn URL and projects.",
        title="Using companion text CV",
    )

if cv_load_error or vector_index is None:
    st.error(
        cv_load_error or "Upload a text-based PDF, .txt, or .md CV in the sidebar to begin.",
        title="CV unavailable",
    )
    st.stop()

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if steps := msg.get("steps"):
            elapsed = msg.get("seconds", 0.0)
            label = f"Retrieved context in {elapsed:.2f}s"
            with st.status(label, type="compact", state="complete"):
                for step in steps:
                    with st.status(step["label"], type="step", state="complete"):
                        st.markdown(step["detail"])
        st.markdown(msg["content"])

# Chat input
prompt = st.chat_input(
    "Ask a question about the CV",
    submit_mode="disable",
    key="chat_prompt_input",
)

# Empty-state suggestion pills
if not st.session_state.messages:
    suggestions_slot = st.empty()
    selected = suggestions_slot.pills(
        "Try asking",
        list(SUGGESTIONS.keys()),
        label_visibility="collapsed",
        key=f"suggestions_{st.session_state.active_chat_id}",
    )
    if selected:
        prompt = SUGGESTIONS[selected]
    if prompt:
        suggestions_slot.empty()

if prompt:
    user_msg_id = uuid.uuid4().hex
    st.session_state.messages.append(
        {"id": user_msg_id, "role": "user", "content": prompt}
    )
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        start_time = time.perf_counter()
        steps_data: list[dict[str, str]] = []

        with st.status(":shimmer[Searching CV]", type="compact") as outer_status:
            with st.status(
                f"Searching {vector_index.backend}", type="step"
            ) as search_step:
                retrieved = vector_index.search(prompt, top_k=top_k)
                detail = _format_retrieval_details(retrieved)
                st.markdown(detail)
                steps_data.append(
                    {
                        "label": f"Searched {vector_index.backend} ({len(retrieved)} matches)",
                        "detail": detail,
                    }
                )
                search_step.update(
                    label=f"Searched {vector_index.backend} ({len(retrieved)} matches)",
                    state="complete",
                )

            elapsed = time.perf_counter() - start_time
            outer_status.update(
                label=f"Retrieved context in {elapsed:.2f}s", state="complete"
            )

        if active_api_key and model_name:
            rag_messages = build_rag_prompt(prompt, retrieved)
            try:
                response_text = str(
                    st.write_stream(
                        _stream_groq_answer(active_api_key, model_name, rag_messages),
                        cursor=":primary[▍]",
                    )
                )
            except Exception as exc:
                st.error(
                    f"Groq request failed ({model_name}): {exc}",
                    title="Could not generate answer",
                )
                response_text = (
                    "I could not generate an AI reply with the current API key or model. "
                    "Here are the matching CV excerpts instead:\n\n"
                    + format_retrieval_preview(retrieved, show_preview_banner=False)
                )
                st.markdown(response_text)
        else:
            response_text = format_retrieval_preview(retrieved)
            st.markdown(response_text)

    st.session_state.messages.append(
        {
            "id": uuid.uuid4().hex,
            "role": "assistant",
            "content": response_text,
            "steps": steps_data,
            "seconds": elapsed,
        }
    )
    st.rerun()
