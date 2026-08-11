import streamlit as st
from api import get_health


def render_header(title: str, subtitle: str | None = None):
    """Render consistent page header component."""
    st.title(title)
    if subtitle:
        st.caption(subtitle)
    st.divider()


def render_backend_status():
    """Render backend connection health banner in sidebar."""
    with st.sidebar:
        st.subheader("System Status")
        try:
            health = get_health()
            st.success(f"Backend: Online ({health.get('llm_model', 'local')})")
        except Exception:
            st.error("Backend: Offline")
            st.info("Start backend:\n`cd backend`\n`uvicorn app.main:app --reload`")


def render_citations(citations: list[dict]):
    """Render RAG citation source references below tutor responses."""
    if not citations:
        return
    with st.expander("📚 Grounded Knowledge Sources", expanded=False):
        for idx, cite in enumerate(citations, 1):
            fn = cite.get("filename", "Uploaded Material")
            pg = f" (Page {cite.get('page_number')})" if cite.get("page_number") else ""
            st.markdown(f"**{idx}. {fn}**{pg}")


def render_evaluation_result(evaluation: dict):
    """Render evaluation result box after student submits answer."""
    is_correct = evaluation.get("is_correct", False)
    score = evaluation.get("score", 0.0)
    feedback = evaluation.get("feedback", "")
    explanation = evaluation.get("explanation", "")
    err_type = evaluation.get("error_type")

    if is_correct:
        st.success(f"✓ **Correct!** (Score: {score:.1f})")
    else:
        st.error(f"✗ **Incorrect** (Score: {score:.1f})")

    if feedback:
        st.markdown(f"**Feedback:** {feedback}")
    if explanation:
        st.info(f"**Explanation:** {explanation}")
    if err_type and err_type != "none":
        st.caption(f"Identified Error Pattern: `{err_type}`")


def render_progress_bar(label: str, score: float):
    """Render a progress metric bar with label and score percentage."""
    col1, col2 = st.columns([3, 1])
    with col1:
        st.write(f"**{label}**")
        st.progress(min(max(score, 0.0), 1.0))
    with col2:
        st.metric(label="Score", value=f"{int(score * 100)}%")
