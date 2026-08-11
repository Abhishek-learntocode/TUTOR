import streamlit as st
from api import (
    create_mock_exam,
    create_preparation,
    get_exam_readiness,
    get_learner_state,
    get_preparation,
    list_documents,
    list_exams,
    list_preparations,
    send_tutor_message,
    submit_attempt,
    upload_document,
)
from components import (
    render_backend_status,
    render_citations,
    render_evaluation_result,
    render_header,
)
from config import DEV_USER_ID

st.set_page_config(
    page_title="AI Tutor — Preparation Workspace",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Initialize Session State
st.session_state.setdefault("user_id", DEV_USER_ID)
st.session_state.setdefault("preparation_id", None)
st.session_state.setdefault("session_id", None)
st.session_state.setdefault("messages", [])
st.session_state.setdefault("active_mock", None)
st.session_state.setdefault("show_progress_dialog", False)

render_backend_status()

user_id = st.session_state["user_id"]

# --- SIDEBAR: PREPARATION SELECTOR & DOCUMENTS ---
with st.sidebar:
    st.title("🎓 AI Tutor")
    st.caption("Preparation Context Workspace")

    # Fetch User Preparations
    try:
        user_preps = list_preparations(user_id=user_id)
    except Exception as e:
        st.error(f"Error connecting to backend: {e}")
        user_preps = []

    # Auto-initialize default preparation if empty
    if not user_preps:
        try:
            default_prep_res = create_preparation(
                user_id=user_id, name="GATE CSE 2027", preparation_type="exam", exam_key="gate_cse"
            )
            user_preps = [default_prep_res.get("preparation", {})]
        except Exception:
            pass

    prep_map = {p.get("preparation_id"): p for p in user_preps if p.get("preparation_id")}
    options = list(prep_map.keys()) + ["+ Create New Preparation"]

    def format_prep_option(opt):
        if opt == "+ Create New Preparation":
            return opt
        p = prep_map.get(opt, {})
        exam_tag = f" ({p.get('exam_key').upper()})" if p.get("exam_key") else ""
        return f"🎯 {p.get('name', 'Prep')}{exam_tag}"

    current_prep_id = st.session_state.get("preparation_id")
    if not current_prep_id or current_prep_id not in prep_map:
        if options and options[0] != "+ Create New Preparation":
            st.session_state["preparation_id"] = options[0]
            current_prep_id = options[0]

    selected_option = st.selectbox(
        "Active Preparation:",
        options=options,
        index=options.index(current_prep_id) if current_prep_id in options else 0,
        format_func=format_prep_option,
    )

    # Preparation Switch Handling
    if selected_option != "+ Create New Preparation" and selected_option != st.session_state["preparation_id"]:
        st.session_state["preparation_id"] = selected_option
        st.session_state["session_id"] = None
        st.session_state["messages"] = []
        st.session_state["active_mock"] = None
        st.rerun()

    # Form: Create New Preparation
    if selected_option == "+ Create New Preparation":
        with st.expander("➕ Create New Preparation", expanded=True):
            with st.form("create_prep_form"):
                new_name = st.text_input("Name (e.g. JEE Main 2027, ML Prep):")
                new_type = st.radio("Type:", ["exam", "custom"], horizontal=True)

                try:
                    available_exams = [e.get("exam_key") for e in list_exams()]
                except Exception:
                    available_exams = ["gate_cse"]

                new_exam_key = st.selectbox("Target Exam Profile:", available_exams)

                submitted = st.form_submit_button("Create Preparation", type="primary")
                if submitted and new_name:
                    try:
                        res = create_preparation(
                            user_id=user_id,
                            name=new_name,
                            preparation_type=new_type,
                            exam_key=new_exam_key if new_type == "exam" else None,
                        )
                        new_prep = res.get("preparation", {})
                        st.session_state["preparation_id"] = new_prep.get("preparation_id")
                        st.session_state["session_id"] = None
                        st.session_state["messages"] = []
                        st.session_state["active_mock"] = None
                        st.success(f"Created preparation '{new_name}'!")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error creating preparation: {e}")

    st.divider()

    # Preparation Quick Info
    active_prep = prep_map.get(st.session_state["preparation_id"], {})
    if active_prep:
        st.markdown(f"**Target Goal:** `{active_prep.get('name')}`")
        if active_prep.get("exam_key"):
            st.caption(f"Exam Profile: `{active_prep.get('exam_key').upper()}`")
        else:
            st.caption("Custom Learning Context")

    st.divider()

    # Chat Control Buttons
    if st.button("🧹 Clear Chat Session", use_container_width=True):
        st.session_state["session_id"] = None
        st.session_state["messages"] = []
        st.session_state["active_mock"] = None
        st.rerun()

    st.divider()

    # Scoped Ingested Documents List
    with st.expander("📚 Ingested Documents", expanded=False):
        try:
            docs = list_documents()
            if not docs:
                st.info("No PDFs indexed yet. Use the (+) button near the chat input to upload material!")
            else:
                for d in docs:
                    st.write(f"- 📄 `{d.get('filename')}` ({len(d.get('chunk_ids', []))} Chunks)")
        except Exception:
            st.caption("No documents available.")

# --- MAIN WORKSPACE HEADER ---
prep_name = active_prep.get("name", "Preparation Workspace") if active_prep else "AI Tutor"
render_header(f"💬 Conversational Tutor Workspace", f"Active Context: {prep_name}")

# --- COMMAND TOOLBAR / FEATURE CHIPS ---
col_act1, col_act2, col_act3, col_act4 = st.columns(4)

with col_act1:
    if st.button("📊 Progress & Analytics", use_container_width=True):
        st.session_state["show_progress_dialog"] = not st.session_state.get("show_progress_dialog", False)

with col_act2:
    if st.button("📝 Start Mock Exam", use_container_width=True, type="primary"):
        exam_key = active_prep.get("exam_key") or "gate_cse"
        with st.spinner("Generating full mock exam paper..."):
            try:
                mock_paper = create_mock_exam(user_id=user_id, exam_key=exam_key)
                st.session_state["active_mock"] = mock_paper
                st.session_state["messages"].append(
                    {
                        "role": "assistant",
                        "content": f"🚀 **Mock Exam Session Created!**\nPaper ID: `{mock_paper.get('mock_id')}` with {len(mock_paper.get('question_ids', []))} questions following the **{exam_key.upper()}** syllabus format.",
                    }
                )
                st.rerun()
            except Exception as e:
                st.error(f"Error starting mock exam: {e}")

with col_act3:
    if st.button("✍️ Targeted Practice", use_container_width=True):
        # Trigger practice prompt
        prompt_text = "Give me practice questions on my weakest topic."
        st.session_state["messages"].append({"role": "user", "content": prompt_text})
        with st.spinner("Tutor is generating practice question..."):
            try:
                res = send_tutor_message(
                    user_id=user_id,
                    message=prompt_text,
                    session_id=st.session_state.get("session_id"),
                    preparation_id=st.session_state.get("preparation_id"),
                )
                st.session_state["session_id"] = res.get("session_id")
                st.session_state["messages"].append(
                    {
                        "role": "assistant",
                        "content": res.get("response", ""),
                        "citations": res.get("citations"),
                        "question": res.get("question"),
                        "evaluation": res.get("evaluation"),
                    }
                )
                st.rerun()
            except Exception as e:
                st.error(f"Error requesting practice: {e}")

with col_act4:
    if st.button("💡 Explain Weak Concept", use_container_width=True):
        prompt_text = "Explain the key concepts of my priority topics based on study material."
        st.session_state["messages"].append({"role": "user", "content": prompt_text})
        with st.spinner("Tutor is retrieving grounded explanation..."):
            try:
                res = send_tutor_message(
                    user_id=user_id,
                    message=prompt_text,
                    session_id=st.session_state.get("session_id"),
                    preparation_id=st.session_state.get("preparation_id"),
                )
                st.session_state["session_id"] = res.get("session_id")
                st.session_state["messages"].append(
                    {
                        "role": "assistant",
                        "content": res.get("response", ""),
                        "citations": res.get("citations"),
                    }
                )
                st.rerun()
            except Exception as e:
                st.error(f"Error getting explanation: {e}")

# --- EXPANDABLE PROGRESS MODAL / PANEL ---
if st.session_state.get("show_progress_dialog"):
    with st.expander(f"📊 Live Progress & Analytics — {prep_name}", expanded=True):
        col_p1, col_p2 = st.columns(2)
        exam_key = active_prep.get("exam_key")

        with col_p1:
            st.markdown("#### 🎯 Exam Readiness Breakdown")
            if exam_key:
                try:
                    readiness = get_exam_readiness(user_id=user_id, exam_key=exam_key)
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Readiness Score", f"{int(readiness['readiness_score'] * 100)}%")
                    m2.metric("Syllabus Coverage", f"{int(readiness['coverage'] * 100)}%")
                    m3.metric("Average Mastery", f"{int(readiness['average_mastery'] * 100)}%")

                    st.markdown("**Priority Topics:** " + ", ".join([f"`{t.title()}`" for t in readiness.get("priority_topics", [])]))
                except Exception as e:
                    st.info("Complete practice questions to compute readiness metrics.")
            else:
                st.info("Custom preparation context active.")

        with col_p2:
            st.markdown("#### 📚 Topic Mastery Profile")
            try:
                learner_states = get_learner_state(user_id=user_id, preparation_id=st.session_state["preparation_id"])
                if not learner_states:
                    st.info("No topic attempts recorded under this preparation yet.")
                else:
                    for s in learner_states:
                        topic_name = s.get("topic_key", "General").title()
                        mastery = s.get("mastery_score", 0.0)
                        st.write(f"**{topic_name}** ({s.get('attempt_count', 0)} attempts)")
                        st.progress(min(max(mastery, 0.0), 1.0))
            except Exception as e:
                st.error(f"Error loading topic progress: {e}")

st.divider()

# --- ACTIVE MOCK EXAM PAPER VIEW ---
active_mock = st.session_state.get("active_mock")
if active_mock:
    with st.expander(f"📝 Timed Mock Paper (`{active_mock.get('mock_id')}`)", expanded=True):
        st.info(f"Format: {len(active_mock.get('question_ids', []))} Questions | Duration: {active_mock.get('duration_minutes', 180)} Minutes")
        st.write("Submit answers below to complete evaluation.")
        if st.button("❌ Close Mock Paper"):
            st.session_state["active_mock"] = None
            st.rerun()
    st.divider()

# --- CHAT FEED ---
messages = st.session_state.get("messages", [])
for msg in messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "citations" in msg and msg["citations"]:
            render_citations(msg["citations"])
        if "question" in msg and msg["question"]:
            q = msg["question"]
            st.info(f"**Question:** {q.get('question_text')}")

            # Render Form to Submit Answer
            q_id = q.get("id")
            form_key = f"chat_form_{q_id}"
            with st.form(key=form_key):
                if q.get("options"):
                    choice = st.radio("Select Answer:", q["options"])
                else:
                    choice = st.text_input("Enter Answer:")
                sub = st.form_submit_button("Submit Answer", type="primary")
                if sub and choice:
                    with st.spinner("Evaluating answer..."):
                        try:
                            att_res = submit_attempt(user_id=user_id, question_id=q_id, answer=choice)
                            eval_data = att_res.get("attempt", {}).get("evaluation", {})
                            msg["evaluation"] = eval_data
                            st.rerun()
                        except Exception as e:
                            st.error(f"Failed to submit attempt: {e}")

        if "evaluation" in msg and msg["evaluation"]:
            render_evaluation_result(msg["evaluation"])

# --- INLINE ATTACHMENT (+) TOOLBAR & CHAT INPUT ---
st.divider()
with st.expander("➕ Attach Study Document (PDF) to RAG Context", expanded=False):
    uploaded_file = st.file_uploader(
        "Upload PDF textbook chapter or notes:",
        type=["pdf"],
        key="inline_doc_uploader",
    )
    if uploaded_file is not None:
        if st.button("🚀 Upload & Index for this Preparation", type="primary"):
            with st.spinner(f"Ingesting '{uploaded_file.name}' into PyMuPDF, Chunker, Embeddings & FAISS..."):
                try:
                    res = upload_document(file_name=uploaded_file.name, file_bytes=uploaded_file.getvalue())
                    doc_id = res.get("id", "doc")
                    chunk_count = len(res.get("chunks", []))
                    st.success(f"✓ Indexed '{uploaded_file.name}' (Chunks: `{chunk_count}`)!")
                    st.session_state["messages"].append(
                        {
                            "role": "assistant",
                            "content": f"📄 **Document Ingested!** Successfully indexed study material `{uploaded_file.name}` into vector storage for grounded RAG explanations.",
                        }
                    )
                    st.rerun()
                except Exception as e:
                    st.error(f"Error indexing document: {e}")

# Main Chat Input
user_input = st.chat_input(
    f"Ask your AI tutor (e.g. 'Explain self attention', 'Give me 5 practice questions', 'What are my weak topics')..."
)

if user_input:
    messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Tutor is processing..."):
            try:
                res = send_tutor_message(
                    user_id=user_id,
                    message=user_input,
                    session_id=st.session_state.get("session_id"),
                    preparation_id=st.session_state.get("preparation_id"),
                )

                response_text = res.get("response", "Tutor responded.")
                new_sess_id = res.get("session_id")
                if new_sess_id:
                    st.session_state["session_id"] = new_sess_id

                st.markdown(response_text)

                citations = res.get("citations", [])
                render_citations(citations)

                q = res.get("question")
                if q:
                    st.info(f"**Question:** {q.get('question_text')}")
                    if q.get("options"):
                        for opt in q["options"]:
                            st.write(f"- {opt}")

                eval_res = res.get("evaluation")
                if eval_res:
                    render_evaluation_result(eval_res)

                messages.append(
                    {
                        "role": "assistant",
                        "content": response_text,
                        "citations": citations,
                        "question": q,
                        "evaluation": eval_res,
                    }
                )
                st.session_state["messages"] = messages
            except Exception as e:
                st.error(f"Error communicating with tutor agent: {e}")
