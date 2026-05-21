# 🤖 Autonomous AI Technical Assessment System

> An intelligent, adaptive backend system that conducts personalized technical interviews — parsing a candidate's resume, generating a tailored exam plan, and evaluating answers in real-time using Google Gemini and pgvector semantic search.

[![Python](https://img.shields.io/badge/Python-3.12+-blue?logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green?logo=fastapi)](https://fastapi.tiangolo.com)
[![LangGraph](https://img.shields.io/badge/LangGraph-Orchestration-orange)](https://langchain-ai.github.io/langgraph/)
[![Gemini](https://img.shields.io/badge/Google_Gemini-2.5_Flash-purple?logo=google)](https://ai.google.dev)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector-blue?logo=postgresql)](https://github.com/pgvector/pgvector)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📌 Problem Statement

Traditional technical interviews are:
- **Generic** — same questions for every candidate regardless of their background.
- **Manual** — require human interviewers to be available at all times.
- **Inconsistent** — evaluation quality depends on the interviewer's expertise.

This system solves all three by building a **fully autonomous AI interviewer** that:
1. Reads the candidate's resume and identifies their unique skill profile.
2. Generates a personalized exam plan tailored to their experience level.
3. Retrieves the most semantically relevant questions from a knowledge base using vector search.
4. Evaluates answers against a structured rubric and gives detailed written feedback.
5. Produces a comprehensive hiring report at the end.

---

## ✨ Features

| Feature | Description |
|---|---|
| 📄 Resume Parsing | Accepts PDF, DOCX, or plain text resumes |
| 🧠 Skill Extraction | Gemini extracts skills and estimates seniority tier |
| 🗺️ Adaptive Exam Planning | 3-5 module plan tailored per candidate |
| 🔍 Semantic Question Matching | pgvector cosine similarity to match best questions |
| ⚡ Dynamic Question Generation | Gemini generates questions on-the-fly when no match exists |
| 📊 AI-Graded Evaluation | Score (0-100) + detailed feedback per answer |
| 📋 Final Report | Executive summary, strengths, weaknesses, hiring recommendation |
| 🔄 REST API | Fully testable via FastAPI Swagger UI (no frontend needed) |
| 🏗️ Retry Resilience | Exponential backoff with jitter on all Gemini API calls |

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                     CLIENT (Swagger UI)                       │
└───────────────────────────┬──────────────────────────────────┘
                            │ HTTP REST
┌───────────────────────────▼──────────────────────────────────┐
│                     FastAPI Application                        │
│                                                               │
│  POST /upload_resume                                          │
│  ┌─────────────────────────────────────────────────────────┐ │
│  │           LangGraph Pipeline (2-node DAG)                │ │
│  │                                                          │ │
│  │  [process_resume] ──► [plan_exam] ──► END               │ │
│  │       │                    │                             │ │
│  │  Gemini: Extract      Gemini: Build                      │ │
│  │  skills & level       3-5 exam modules                   │ │
│  └─────────────────────────────────────────────────────────┘ │
│       │                                                       │
│  pgvector similarity search ──► question_bank                 │
│  (fallback: Gemini dynamic generation)                        │
│                                                               │
│  GET /interview/{id}/next   ──► returns next question         │
│  POST /interview/{id}/answer ──► Gemini eval ──► score+feedback│
│  GET /interview/{id}/next (after last Q) ──► final report     │
└────────────────────────────────────┬─────────────────────────┘
                                     │
                     ┌───────────────▼──────────────┐
                     │   PostgreSQL + pgvector        │
                     │                               │
                     │  users                        │
                     │  assessment_sessions          │
                     │  question_bank (embeddings)   │
                     │  candidate_responses          │
                     └───────────────────────────────┘
```

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| **API Framework** | FastAPI | REST endpoints, auto-docs via Swagger UI |
| **AI / LLM** | Google Gemini 2.5 Flash | Resume parsing, exam planning, evaluation, reports |
| **Orchestration** | LangGraph | 2-node AI pipeline (extract → plan) |
| **Embeddings** | `all-MiniLM-L6-v2` (Sentence Transformers) | Local text embedding for vector search |
| **Vector Search** | pgvector (PostgreSQL extension) | Cosine similarity question matching |
| **Database ORM** | SQLAlchemy (async) + asyncpg | Async DB operations |
| **Validation** | Pydantic v2 | Request/response schemas + Gemini structured output |
| **Resume Parsing** | pypdf + docx2txt | Extract text from PDF and DOCX files |

---

## 📁 Project Structure

```
agent/
├── app/
│   ├── main.py                    # FastAPI entrypoint — all API routes
│   ├── utils.py                   # Gemini retry helper with exponential backoff
│   │
│   ├── agents/                    # AI agent modules (each wraps a Gemini call)
│   │   ├── resume_agent.py        #   Extract skills + experience level from resume
│   │   ├── planning_agent.py      #   Generate tailored 3-5 module exam plan
│   │   └── evaluation_agent.py    #   Grade candidate answer with rubric (0-100 + feedback)
│   │
│   ├── workflows/                 # LangGraph orchestration
│   │   ├── assessment_graph.py    #   Compile and build the 2-node DAG pipeline
│   │   └── state.py               #   Typed state definition (AssessmentState TypedDict)
│   │
│   ├── database/                  # Database layer
│   │   ├── connection.py          #   Async SQLAlchemy engine + session factory
│   │   ├── models.py              #   ORM table definitions (User, Session, Questions, etc.)
│   │   ├── schema.sql             #   Raw DDL — creates tables + enables pgvector extension
│   │   └── seed.py                #   Seeds the question_bank with embeddings
│   │
│   └── schemas/
│       └── responses.py           #   Pydantic response models for API endpoints
│
├── requirements.txt               # Pinned Python dependencies
├── .env.example                   # Template for required environment variables
├── .gitignore
└── LICENSE
```

---

## 🚀 Local Setup

### Prerequisites

- Python 3.12+
- PostgreSQL 14+ with the [pgvector](https://github.com/pgvector/pgvector) extension installed
- A [Google Gemini API key](https://aistudio.google.com/app/apikey) (free tier available)

> **Tip for Windows users**: Run the project inside WSL (Ubuntu) for the easiest pgvector setup.  
> Install pgvector via: `sudo apt install postgresql-18-pgvector`

---

### Step 1 — Clone & Configure

```bash
git clone https://github.com/your-username/ai-assessment-system.git
cd ai-assessment-system

# Copy the environment template
cp .env.example .env
```

Edit `.env` and fill in your values:

```ini
DATABASE_URL="postgresql+asyncpg://postgres:your_password@localhost:5432/assessment_db"
GEMINI_API_KEY="your_gemini_api_key_here"
```

---

### Step 2 — Create the Database

Connect to your PostgreSQL instance and run:

```bash
# Create the database
psql -U postgres -c "CREATE DATABASE assessment_db;"

# Apply schema (creates tables + enables pgvector)
cat app/database/schema.sql | psql -U postgres -d assessment_db
```

---

### Step 3 — Install Dependencies & Seed

```bash
# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Seed the question bank with embeddings (one-time setup)
python -m app.database.seed
```

---

### Step 4 — Start the Server

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

The API is now live at **http://localhost:8000**.  
Open **http://localhost:8000/docs** for the interactive Swagger UI.

---

## 📡 API Reference

### Assessment Flow

| Step | Method | Endpoint | Description |
|------|--------|----------|-------------|
| 1 | `POST` | `/upload_resume` | Upload resume → get `session_id` |
| 2 | `GET` | `/interview/{session_id}/next` | Get the next question |
| 3 | `POST` | `/interview/{session_id}/answer` | Submit answer → get score + feedback |
| ↩ Repeat steps 2 & 3 until | | | |
| 4 | `GET` | `/interview/{session_id}/next` | Returns `final_report` when complete |

### Other Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Health check |
| `GET` | `/docs` | Interactive Swagger UI |

---

### Example Workflow

**1. Upload resume:**
```bash
curl -X POST http://localhost:8000/upload_resume \
  -F "name=Jane Doe" \
  -F "email=jane@example.com" \
  -F "resume=@resume.pdf"
```

Response:
```json
{
  "session_id": "c9ac3542-62b4-4485-81d2-2702dd773a19",
  "extracted_skills": ["Python", "System Design", "SQL", "Docker"],
  "exam_plan": [
    {"skill_tag": "Python", "difficulty": "Advanced", "topic_focus": "Async programming"},
    {"skill_tag": "System Design", "difficulty": "Intermediate", "topic_focus": "Scalability"}
  ]
}
```

**2. Get next question:**
```bash
curl http://localhost:8000/interview/c9ac3542-.../next
```

Response:
```json
{
  "status": "in_progress",
  "question_index": 1,
  "total_questions": 3,
  "question_id": "uuid-here",
  "skill_tag": "Python",
  "difficulty": "Advanced",
  "question_text": "Explain the asyncio event loop and how coroutines differ from threads..."
}
```

**3. Submit answer:**
```bash
curl -X POST http://localhost:8000/interview/c9ac3542-.../answer \
  -H "Content-Type: application/json" \
  -d '{"question_id": "uuid-here", "answer": "The event loop is..."}'
```

Response:
```json
{
  "score": 87,
  "feedback": "Strong answer! You correctly explained the event loop mechanism and contrasted coroutines with OS threads. To improve, mention the GIL's role..."
}
```

---

## 💡 Skills Demonstrated

This project showcases a wide range of modern backend and AI engineering skills:

- **Agentic AI Design** — Multi-agent system where each agent has a single, well-defined responsibility (extract, plan, evaluate)
- **LangGraph Orchestration** — Directed acyclic graph (DAG) pipeline for chaining AI agents
- **RAG Pattern** — pgvector cosine similarity search retrieves the most semantically relevant questions from the knowledge base
- **Structured LLM Outputs** — Pydantic schemas compiled into JSON Schema for reliable, typed Gemini responses
- **Async Python** — Full async/await stack (FastAPI + SQLAlchemy + asyncpg) for high concurrency
- **Vector Embeddings** — Local sentence-transformer model generates 384-dimensional embeddings for semantic search
- **Resilient API Design** — Exponential backoff with jitter on all external AI calls
- **REST API Design** — Clean, stateless REST endpoints with proper HTTP semantics and Swagger documentation
- **PostgreSQL + pgvector** — Hybrid relational + vector database for structured data and similarity search

---

## 🗺️ Future Roadmap

- [ ] **Authentication** — JWT-based auth for multi-tenant use
- [ ] **Async Gemini Calls** — Parallelize question generation using `asyncio.gather()` to reduce latency
- [ ] **Feedback Loop** — Admin endpoint to rate generated questions and improve the question bank over time
- [ ] **Multi-model Support** — Plug-in different LLM providers (OpenAI, Anthropic, Groq) via a unified adapter
- [ ] **Dashboard Frontend** — React/Next.js UI for candidates and hiring managers
- [ ] **Export Reports** — Generate PDF reports of completed assessments
- [ ] **Skill Graph** — Visualize candidate skill coverage as a radar/spider chart

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
