import streamlit as st

from assistant.assets import IMG_URI
from assistant.documents import get_folders
from assistant.llm import ask_llm
from assistant.retrieval import build_index, empty_index, load_model, search
from assistant.ui import (
    dedupe_sources,
    html,
    inject_styles,
    render_header,
    render_sources,
    render_welcome,
)

st.set_page_config(
    page_title="Knowledge Assistant",
    page_icon=IMG_URI,
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_styles()
render_header()


@st.cache_resource
def get_model():
    return load_model()


model = get_model()

if "chat" not in st.session_state:
    st.session_state.chat = []
if "active_folder" not in st.session_state:
    st.session_state.active_folder = "All"
if "indexed" not in st.session_state:
    st.session_state.indexed = False
if "faiss_index" not in st.session_state:
    st.session_state.faiss_index = empty_index()
if "doc_store" not in st.session_state:
    st.session_state.doc_store = []

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.title("Knowledge Assistant")

    if st.button("⊕  Index Documents"):
        with st.spinner("Indexing documents…"):
            try:
                index, doc_store = build_index(model)
                st.session_state.faiss_index = index
                st.session_state.doc_store = doc_store
                st.session_state.indexed = True
                st.session_state.chat = []
                st.success("Documents indexed successfully!")
            except ValueError as e:
                st.error(str(e))
            except Exception as e:
                st.error(f"Indexing failed: {e}")

    html("<div style='height:12px'></div>")

    selected = st.radio("Knowledge Base", get_folders(), index=0)

    if selected != st.session_state.active_folder:
        st.session_state.active_folder = selected
        st.session_state.chat = []

    html(
        "<div style='position:absolute;bottom:16px;left:0;right:0;text-align:center;"
        "font-size:0.72rem;color:#1e3a54;'>Knowledge Assistant</div>"
    )

# ─────────────────────────────────────────────
# MAIN CHAT UI
# ─────────────────────────────────────────────
folder = st.session_state.active_folder

if not st.session_state.indexed:
    render_welcome()
else:
    scope_label = f"📁 {folder}" if folder != "All" else "📚 All Knowledge Bases"
    html(f'<div class="scope-label">{scope_label}</div>')

    for msg in st.session_state.chat:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                render_sources(msg["sources"])

    query = st.chat_input("Ask anything about your documents…")

    if query:
        st.session_state.chat.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            with st.spinner("Searching knowledge base…"):
                results = search(
                    model,
                    st.session_state.faiss_index,
                    st.session_state.doc_store,
                    query,
                    folder_filter=folder,
                )
                if results:
                    answer = ask_llm(query, results, folder)
                else:
                    answer = "I couldn't find any relevant information in the selected knowledge base."

            sources = dedupe_sources(results)
            st.markdown(answer)
            render_sources(sources)

        st.session_state.chat.append({
            "role": "assistant",
            "content": answer,
            "sources": sources,
        })
