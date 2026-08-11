# AI Tutor — Streamlit Frontend Client

A minimal, thin-client Streamlit browser interface for the AI Competitive Exam Tutor system.

---

## 🚀 Quick Start

### 1. Start the FastAPI Backend (Terminal 1)
```bash
cd backend
venv\Scripts\activate
python -m uvicorn app.main:app --reload --port 8000
```

### 2. Start the Streamlit Frontend (Terminal 2)
```bash
cd frontend
..\backend\venv\Scripts\streamlit run app.py
```

The Streamlit UI will open automatically in your browser at `http://localhost:8501`.

---

## ⚙️ Configuration

Set environment variables or copy `.env.example` to `.env`:

```text
BACKEND_URL=http://localhost:8000
DEV_USER_ID=user-1
API_TIMEOUT=30
LLM_API_TIMEOUT=120
```

---

## 📑 Streamlit Pages Overview

- **Dashboard** (`pages/1_Dashboard.py`): Exam readiness score, syllabus coverage, topic mastery breakdown.
- **Tutor Chat** (`pages/2_Tutor.py`): Interactive grounded Q&A with LangGraph tutor agent.
- **Practice** (`pages/3_Practice.py`): Adaptive & exam-aware question practice with automatic answer evaluation.
- **Exams** (`pages/4_Exams.py`): Competitive exam profile browser and full mock paper generator.
- **Documents** (`pages/5_Documents.py`): PDF study material uploader for RAG indexing.
