import streamlit as st

from assistant.assets import CSS, IMG_URI


def html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def inject_styles() -> None:
    html(CSS)


def render_header(title: str = "Knowledge Assistant") -> None:
    html(
        f"""
<div class="ka-header">
    <img class="ka-header-img" src="{IMG_URI}" alt="{title}"/>
    <span class="ka-header-title">{title}</span>
</div>"""
    )


def render_welcome(title: str = "Knowledge Assistant") -> None:
    html(
        f"""
<div class="welcome-wrap">
    <img class="welcome-img" src="{IMG_URI}" alt="{title}"/>
    <div class="welcome-title">{title}</div>
    <div class="welcome-sub">
        Index your documents from the sidebar to start asking questions
        about your knowledge base.
    </div>
</div>"""
    )


def dedupe_sources(results):
    """Collapse search results into unique (source, page) entries for display."""
    seen = set()
    sources = []
    for i, (_, meta) in enumerate(results, start=1):
        key = (meta["source"], meta["page"])
        if key in seen:
            continue
        seen.add(key)
        sources.append(
            {
                "idx": i,
                "source": meta["source"],
                "page": meta["page"],
                "folder": meta.get("folder", ""),
            }
        )
    return sources


def render_sources(sources) -> None:
    if not sources:
        return
    cards_html = ""
    for item in sources:
        folder_tag = f' &nbsp;·&nbsp; 📁 {item["folder"]}' if item.get("folder") else ""
        cards_html += f"""
        <div class="source-card">
            <div class="source-dot"></div>
            <span>📄 <b>{item['source']}</b> &nbsp;·&nbsp; p. <b>{item['page']}</b>{folder_tag}</span>
        </div>"""
    html(
        f'<div class="sources-wrap"><div class="sources-title">Sources</div>{cards_html}</div>'
    )
