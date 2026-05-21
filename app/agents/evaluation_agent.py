"""
evaluation_agent.py
-------------------
Gemini-powered agent for evaluating candidate answers against a rubric.

Takes a question, its grading rubric (list of ideal points), and the candidate's
answer — then uses Gemini's structured output to produce a score (0-100) and
detailed written feedback in a single API call.
"""

import os
from google import genai
from pydantic import BaseModel, Field

from app.utils import call_gemini_with_retry


class EvaluationResult(BaseModel):
    """Structured evaluation response from the Gemini grading agent."""
    score: int = Field(
        description="Score from 0 to 100 based on how well the answer addresses the rubric",
        ge=0,
        le=100,
    )
    feedback: str = Field(
        description=(
            "Constructive, detailed feedback explaining the score, "
            "what the candidate did well, and areas for improvement"
        )
    )


def evaluate_answer(
    question_text: str,
    rubric: dict,
    candidate_answer: str,
) -> EvaluationResult:
    """
    Evaluate a candidate's answer using Gemini.

    The evaluator compares the answer against the ideal rubric points and
    returns a numerical score and qualitative feedback.

    Args:
        question_text:    The interview question that was asked.
        rubric:           Dict with key 'ideal_points' (list of strings).
        candidate_answer: The candidate's verbatim answer text.

    Returns:
        EvaluationResult with `score` (int, 0-100) and `feedback` (str).

    Raises:
        Exception: Propagates any Gemini API errors after retry exhaustion.
    """
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    ideal_points = rubric.get("ideal_points", [])
    rubric_text = "\n".join(f"  - {point}" for point in ideal_points)

    prompt = (
        f"You are a senior technical interviewer. Evaluate the following candidate answer.\n\n"
        f"**Question:** {question_text}\n\n"
        f"**Grading Rubric (ideal points a strong answer should cover):**\n{rubric_text}\n\n"
        f"**Candidate Answer:**\n{candidate_answer}\n\n"
        f"Provide a score out of 100 and detailed, constructive feedback."
    )

    response = call_gemini_with_retry(
        client.models.generate_content,
        model="gemini-2.5-flash",
        contents=prompt,
        config=genai.types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=EvaluationResult,
        ),
    )

    return EvaluationResult.model_validate_json(response.text)
