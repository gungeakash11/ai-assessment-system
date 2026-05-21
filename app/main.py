"""
Autonomous AI Technical Assessment API
=======================================
Main FastAPI application entrypoint.

This module defines all API routes for the technical assessment system:
  - POST /upload_resume      : Parse resume, extract skills, plan exam, build question pool
  - GET  /interview/{id}/next: Fetch next unanswered interview question
  - POST /interview/{id}/answer: Submit an answer; returns AI-graded score and feedback

The assessment flow is stateless between requests — all state is persisted in PostgreSQL.
LangGraph orchestrates the two-node AI pipeline (resume extraction → exam planning).
pgvector enables semantic similarity search for matching questions from the question bank.
"""

import os
import uuid
import tempfile
import logging

from fastapi import FastAPI, UploadFile, File, Depends, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from sentence_transformers import SentenceTransformer
from google import genai
from pydantic import BaseModel, Field
from typing import List, Dict, Any

from app.database.connection import get_db
from app.database.models import User, AssessmentSession, QuestionBank, CandidateResponse
from app.schemas.responses import AssessmentSessionResponse
from app.workflows.assessment_graph import build_assessment_graph
from app.agents.evaluation_agent import evaluate_answer
from app.utils import call_gemini_with_retry

# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Autonomous AI Technical Assessment API",
    description=(
        "An adaptive AI-powered technical interview system. Upload a resume to receive "
        "a tailored exam plan, then step through the interview using the REST endpoints below. "
        "Interact with all endpoints via the built-in **Swagger UI** at `/docs`."
    ),
    version="1.0.0",
    contact={"name": "Akash Gunge"},
    license_info={"name": "MIT"},
)

# ---------------------------------------------------------------------------
# CORS — allow all origins (safe for a local dev / demo project)
# ---------------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Singleton model/graph instances (loaded once at startup, not per-request)
# ---------------------------------------------------------------------------
graph = build_assessment_graph()
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# ---------------------------------------------------------------------------
# Pydantic schemas used exclusively for Gemini structured-output parsing
# ---------------------------------------------------------------------------

class Rubric(BaseModel):
    """Grading rubric returned by the dynamic question generator."""
    ideal_points: List[str] = Field(
        description="A list of 3-4 key points that a strong answer should cover"
    )

class GeneratedQuestion(BaseModel):
    """Schema for Gemini-generated interview questions."""
    question_text: str = Field(description="The interview question to ask the candidate")
    rubric: Rubric = Field(description="Rubric with ideal points for evaluating the answer")

class AnswerRequest(BaseModel):
    """Request body for submitting an answer to an interview question."""
    question_id: str = Field(description="UUID of the question being answered")
    answer: str = Field(description="The candidate's answer text")

# ---------------------------------------------------------------------------
# Helper: Resume parser
# ---------------------------------------------------------------------------

async def parse_resume_content(file: UploadFile) -> str:
    """
    Extract plain text from a resume file.

    Supports PDF, DOCX, and plain text formats.
    Raises ValueError for unrecognizable or empty content.
    """
    filename = file.filename.lower() if file.filename else ""

    if filename.endswith(".pdf"):
        import pypdf
        pdf_reader = pypdf.PdfReader(file.file)
        text = "".join(page.extract_text() or "" for page in pdf_reader.pages)
    elif filename.endswith(".docx"):
        import docx2txt
        # docx2txt requires a filesystem path, so write to a temp file first
        with tempfile.NamedTemporaryFile(delete=False, suffix=".docx") as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name
        try:
            text = docx2txt.process(tmp_path)
        finally:
            os.unlink(tmp_path)
    else:
        # Plain text fallback
        content = await file.read()
        text = content.decode("utf-8", errors="ignore")

    if not text.strip():
        raise ValueError("Resume file appears to be empty or could not be parsed.")
    return text

# ---------------------------------------------------------------------------
# Helper: Dynamic question generator (Gemini)
# ---------------------------------------------------------------------------

def generate_dynamic_question(skill: str, difficulty: str, topic: str) -> dict:
    """
    Generate a tailored interview question via Gemini when no matching question
    exists in the local question bank.

    Returns a dict with keys 'question_text' and 'rubric' (dict with 'ideal_points').
    """
    prompt = (
        f"Generate a technical interview question for the skill '{skill}' "
        f"at a '{difficulty}' difficulty level.\n"
        f"The question should specifically focus on: '{topic}'.\n"
        f"Also provide a grading rubric with 3-4 ideal points a good answer should cover."
    )
    response = call_gemini_with_retry(
        gemini_client.models.generate_content,
        model="gemini-2.5-flash",
        contents=prompt,
        config=genai.types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=GeneratedQuestion,
        ),
    )
    parsed = GeneratedQuestion.model_validate_json(response.text)
    return {
        "question_text": parsed.question_text,
        "rubric": {"ideal_points": parsed.rubric.ideal_points},
    }

# ---------------------------------------------------------------------------
# Helper: Final report generator (Gemini)
# ---------------------------------------------------------------------------

def generate_final_report(
    candidate_name: str,
    skills: List[str],
    responses: List[Dict[str, Any]],
) -> str:
    """
    Generate a comprehensive assessment report using Gemini after all questions
    have been answered.

    Returns a plain-text / markdown report with executive summary, strengths,
    weaknesses, and a hiring recommendation.
    """
    prompt = (
        f"Generate a detailed technical assessment report for candidate '{candidate_name}'.\n"
        f"Skills extracted from resume: {skills}\n\n"
        f"Interview responses:\n"
    )
    for i, resp in enumerate(responses, start=1):
        prompt += (
            f"Q{i} ({resp['skill_tag']}): {resp['question']}\n"
            f"Answer: {resp['answer']}\n"
            f"Score: {resp['score']}/100\n"
            f"Feedback: {resp['feedback']}\n\n"
        )
    prompt += (
        "Provide: (1) Executive summary, (2) Key strengths, "
        "(3) Areas for improvement, (4) Final hiring recommendation."
    )

    response = call_gemini_with_retry(
        gemini_client.models.generate_content,
        model="gemini-2.5-flash",
        contents=prompt,
    )
    return response.text

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", tags=["Health"])
async def health_check():
    """Simple liveness check — returns OK if the server is running."""
    return {"status": "ok", "version": "1.0.0"}


@app.post("/upload_resume", response_model=AssessmentSessionResponse, tags=["Assessment"])
async def upload_resume(
    name: str = Form(..., description="Candidate's full name"),
    email: str = Form(..., description="Candidate's email address"),
    resume: UploadFile = File(..., description="Resume file (PDF, DOCX, or TXT)"),
    db: AsyncSession = Depends(get_db),
):
    """
    **Step 1 of the assessment flow.**

    Upload a candidate resume to:
    1. Extract technical skills and experience level via Gemini.
    2. Generate a tailored 3-5 module exam plan via Gemini.
    3. Build a session-specific question pool from the database (with AI fallback).
    4. Persist the session and return the `session_id` for subsequent calls.
    """
    # --- Parse resume ---
    try:
        resume_text = await parse_resume_content(resume)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse resume: {e}")

    # --- Upsert user (normalize email to lowercase) ---
    normalized_email = email.strip().lower()
    user_stmt = select(User).where(User.email == normalized_email)
    result = await db.execute(user_stmt)
    user = result.scalars().first()

    if not user:
        user = User(name=name.strip(), email=normalized_email)
        db.add(user)
        await db.commit()
        await db.refresh(user)

    # --- Run LangGraph pipeline: extract skills → plan exam ---
    state = {
        "session_id": str(uuid.uuid4()),
        "user_id": str(user.id),
        "resume_text": resume_text,
        "extracted_skills": [],
        "experience_level": "",
        "exam_plan": [],
        "current_question_index": 0,
        "questions_pool": [],
        "responses": [],
        "final_report": None,
    }
    result_state = graph.invoke(state)
    logger.info(
        "LangGraph pipeline completed. Skills: %s | Plan modules: %d",
        result_state["extracted_skills"],
        len(result_state["exam_plan"]),
    )

    # --- Build question pool via pgvector similarity search ---
    questions_list: List[str] = []
    for module in result_state["exam_plan"]:
        skill = module.get("skill_tag", "")
        difficulty = module.get("difficulty", "")
        topic = module.get("topic_focus", "")

        # Embed the module description for cosine similarity search
        query_str = f"Skill: {skill} | Difficulty: {difficulty} | Question: {topic}"
        query_embedding = embedding_model.encode(query_str).tolist()

        # Search the question bank for the closest matching question
        stmt = (
            select(QuestionBank)
            .filter(QuestionBank.skill_tag.ilike(f"%{skill}%"))
            .order_by(QuestionBank.embedding.cosine_distance(query_embedding))
            .limit(1)
        )
        q_res = await db.execute(stmt)
        q_match = q_res.scalars().first()

        if q_match:
            questions_list.append(str(q_match.id))
            logger.info("Matched existing question for skill '%s'", skill)
        else:
            # Fallback: dynamically generate a question with Gemini
            try:
                q_data = generate_dynamic_question(skill, difficulty, topic)
                embed_text = f"Skill: {skill} | Difficulty: {difficulty} | Question: {q_data['question_text']}"
                q_embedding = embedding_model.encode(embed_text).tolist()

                new_q = QuestionBank(
                    skill_tag=skill,
                    difficulty=difficulty,
                    question_text=q_data["question_text"],
                    rubric=q_data["rubric"],
                    embedding=q_embedding,
                )
                db.add(new_q)
                await db.commit()
                await db.refresh(new_q)
                questions_list.append(str(new_q.id))
                logger.info("Dynamically generated question for skill '%s'", skill)
            except Exception as e:
                # Hard fallback: generic open-ended question
                logger.warning("Dynamic question generation failed for '%s': %s", skill, e)
                fallback_q = QuestionBank(
                    skill_tag=skill,
                    difficulty=difficulty,
                    question_text=(
                        f"Describe your experience and best practices working with {skill} "
                        f"at a {difficulty} level, focusing on: {topic}."
                    ),
                    rubric={
                        "ideal_points": [
                            f"Demonstrates knowledge of {skill} at {difficulty} level",
                            f"Covers concepts related to: {topic}",
                            "Provides concrete examples from past experience",
                        ]
                    },
                )
                db.add(fallback_q)
                await db.commit()
                await db.refresh(fallback_q)
                questions_list.append(str(fallback_q.id))

    # --- Persist the assessment session ---
    session = AssessmentSession(
        id=uuid.UUID(result_state["session_id"]),
        user_id=user.id,
        extracted_skills=result_state["extracted_skills"],
        exam_plan=result_state["exam_plan"],
        questions_list=questions_list,
        current_step="PLAN_FORMULATED",
    )
    db.add(session)
    await db.commit()
    logger.info("Session %s created with %d questions.", session.id, len(questions_list))

    return AssessmentSessionResponse(
        session_id=str(session.id),
        extracted_skills=result_state["extracted_skills"],
        exam_plan=result_state["exam_plan"],
    )


@app.get("/interview/{session_id}/next", tags=["Interview"])
async def get_next_question(session_id: str, db: AsyncSession = Depends(get_db)):
    """
    **Step 2 of the assessment flow (repeated).**

    Retrieve the next unanswered question for the given session.

    - Returns `status: in_progress` with the question details when there are questions remaining.
    - Returns `status: completed` with the `final_report` when all questions have been answered.
    - Call `/answer` after each question before calling `/next` again.
    """
    try:
        session_uuid = uuid.UUID(session_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid session_id format. Must be a UUID.")

    session_stmt = select(AssessmentSession).where(AssessmentSession.id == session_uuid)
    res = await db.execute(session_stmt)
    session = res.scalars().first()

    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    if session.current_step == "COMPLETED":
        return {"status": "completed", "message": "This assessment session has already been completed."}

    questions_list = session.questions_list or []

    # Count already-submitted answers
    resp_stmt = select(func.count(CandidateResponse.id)).where(
        CandidateResponse.session_id == session_uuid
    )
    ans_count = await db.execute(resp_stmt)
    current_idx = ans_count.scalar()

    if current_idx >= len(questions_list):
        # All questions answered — mark complete and generate report
        session.current_step = "COMPLETED"
        await db.commit()

        # Fetch all responses with their question text for the report
        all_resp_stmt = (
            select(CandidateResponse, QuestionBank)
            .join(QuestionBank)
            .where(CandidateResponse.session_id == session_uuid)
            .order_by(CandidateResponse.created_at)
        )
        all_resps = await db.execute(all_resp_stmt)
        responses_collected = [
            {
                "question": qb.question_text,
                "skill_tag": qb.skill_tag,
                "answer": cr.candidate_answer,
                "score": cr.score,
                "feedback": cr.feedback,
            }
            for cr, qb in all_resps
        ]

        user_res = await db.execute(select(User).where(User.id == session.user_id))
        user = user_res.scalars().first()

        try:
            report_text = generate_final_report(
                user.name, session.extracted_skills, responses_collected
            )
        except Exception as e:
            logger.error("Final report generation failed: %s", e)
            report_text = "Interview completed. Report generation failed — please try again."

        logger.info("Session %s completed. Report generated.", session_uuid)
        return {"status": "completed", "final_report": report_text}

    # Return the next question
    next_q_id = uuid.UUID(questions_list[current_idx])
    q_res = await db.execute(select(QuestionBank).where(QuestionBank.id == next_q_id))
    q_match = q_res.scalars().first()

    if not q_match:
        raise HTTPException(status_code=500, detail="Question data not found. Please contact support.")

    return {
        "status": "in_progress",
        "question_index": current_idx + 1,
        "total_questions": len(questions_list),
        "question_id": str(q_match.id),
        "skill_tag": q_match.skill_tag,
        "difficulty": q_match.difficulty,
        "question_text": q_match.question_text,
    }


@app.post("/interview/{session_id}/answer", tags=["Interview"])
async def submit_answer(
    session_id: str,
    payload: AnswerRequest,
    db: AsyncSession = Depends(get_db),
):
    """
    **Step 3 of the assessment flow (repeated).**

    Submit a candidate's answer for evaluation.

    - Evaluates the answer against the question's rubric using Gemini.
    - Returns a score (0–100) and detailed written feedback.
    - Call `/next` again to receive the subsequent question.
    """
    try:
        session_uuid = uuid.UUID(session_id)
        question_uuid = uuid.UUID(payload.question_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid UUID format in session_id or question_id.")

    # Validate session exists and is active
    session_res = await db.execute(
        select(AssessmentSession).where(AssessmentSession.id == session_uuid)
    )
    session = session_res.scalars().first()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    if session.current_step == "COMPLETED":
        raise HTTPException(status_code=400, detail="This session is already completed.")

    # Fetch the question
    q_res = await db.execute(select(QuestionBank).where(QuestionBank.id == question_uuid))
    q_match = q_res.scalars().first()
    if not q_match:
        raise HTTPException(status_code=404, detail="Question not found.")

    # Evaluate the answer via Gemini
    try:
        eval_result = evaluate_answer(q_match.question_text, q_match.rubric, payload.answer)
        score = eval_result.score
        feedback = eval_result.feedback
        logger.info("Answer evaluated for session %s, question %s — score: %d", session_uuid, question_uuid, score)
    except Exception as e:
        logger.error("Answer evaluation failed: %s", e)
        score = 50
        feedback = "Evaluation service was unavailable. A default score has been assigned."

    # Persist the candidate response
    resp = CandidateResponse(
        session_id=session_uuid,
        question_id=question_uuid,
        candidate_answer=payload.answer,
        score=score,
        feedback=feedback,
    )
    db.add(resp)
    session.current_step = "INTERVIEW_ACTIVE"
    await db.commit()

    return {"score": score, "feedback": feedback}
